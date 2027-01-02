CC ?= cc
UNAME_S := $(shell uname -s)
GEMMA4_NATIVE_INCS := ds4_gemma4.h ds4_gemma4_hvq.h ds4_gemma4_knobs.h ds4_gemma4_vq.h ds4_gemma4_plan.h ds4_gemma4_bind.inc ds4_gemma4_stream.inc ds4_gemma4_graph.inc ds4_gemma4_session.inc ds4_gemma4_mtp.inc ds4_gemma4_payload.inc ds4_gemma4_batch.inc ds4_gemma4_bank_payload.inc
IQUEST_NATIVE_INCS := ds4_iquest_ref.h ds4_iquest_bind.inc ds4_iquest_graph.inc ds4_iquest_session.inc ds4_iquest_payload.inc ds4_iquest_batch.inc ds4_iquest_bank_payload.inc
NAIVE_NATIVE_INCS := ds4_naive_plan.h ds4_naive_bind.inc ds4_naive_draft.inc ds4_naive_graph.inc ds4_naive_session.inc ds4_naive_mtp.inc ds4_naive_payload.inc ds4_naive_batch.inc ds4_naive_bank_payload.inc

ifeq ($(UNAME_S),Darwin)
NATIVE_CPU_FLAG ?= -mcpu=native
else
NATIVE_CPU_FLAG ?= -march=native
endif

DEBUG_FLAGS ?= -g
CFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -Wall -Wextra -std=c99
OBJCFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -Wall -Wextra -fobjc-arc

LDLIBS ?= -lm -pthread
DEPFLAGS = -MMD -MP -MF $@.d
METAL_SRCS := $(wildcard metal/*.metal)
DS4_MOTIF3_MODEL ?=
DS4_MOTIF3_FIXTURES ?= ../motif-3-mixed-ds4/fixtures/official-final
DS4_EXAONE_MODEL ?=
DS4_DOTS3_MODEL ?=
DS4_QWEN4EXP_MODEL ?=
DS4_QWEN4EXP_ROOT ?=
DS4_QWEN4EXP_SOURCE ?=
DS4_QWEN_VISION_TOKENS ?=
DS4_QWEN_VISION_IMAGES ?= tests/fixtures/qwen-images/screen.png
DS4_GLM53_MODEL ?=
DS4_GLM53_VISION_MODEL ?=
CUDA_EXTRA_BINS :=

ifeq ($(UNAME_S),Darwin)
METAL_LDLIBS := $(LDLIBS) -framework Foundation -framework Metal
CORE_OBJS = ds4.o ds4_ple.o ds4_distributed.o ds4_metal.o
CPU_CORE_OBJS = ds4_cpu.o ds4_ple.o ds4_distributed.o
else
CFLAGS += -D_GNU_SOURCE -fno-finite-math-only
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?=
# Persisted CUDA build configuration: the cuda-spark / cuda-generic / cuda
# targets record their flags here and every invocation includes the record,
# so a stale CUDA object (e.g. after a sync touches ds4_cuda.cu) can only be
# recompiled with the configuration the rest of the tree was built with --
# never silently with the bare nvcc defaults (compute_75 PTX, JIT'd onto the
# device with older codepaths: slower, and a different numeric profile than
# the arch-native SASS the tree's other objects carry). Command-line
# variables still override; switch configurations by running a cuda-*
# target; survives make clean deliberately.
-include .ds4-cuda-config.mk
ifneq ($(strip $(CUDA_ARCH)),)
ifeq ($(strip $(CUDA_ARCH)),sm_121)
# GB10: the v0.5 mxf4 block-scale MMA (indexer rr-selector) needs the
# arch-SPECIFIC target.  -arch=sm_121a alone silently emits .target sm_121
# and ptxas rejects the MMA, so the gencode pair is mandatory; sm_121a
# SASS runs on every sm_121 device.  DS4_CUDA_HAVE_MXF4 gates the kernels
# AND the host engage path so non-121a builds stay coherent.
NVCC_ARCH_FLAGS := -gencode arch=compute_121a,code=sm_121a -DDS4_CUDA_HAVE_MXF4=1
else
NVCC_ARCH_FLAGS := -arch=$(CUDA_ARCH)
endif
endif
NVCC_EXTRA_FLAGS ?=
NVCCFLAGS ?= -O3 -g -lineinfo --use_fast_math -std=c++17 $(NVCC_ARCH_FLAGS) -Xcompiler $(NATIVE_CPU_FLAG) -Xcompiler -pthread $(NVCC_EXTRA_FLAGS)
# deepmem lite-2 (plumbing deleted in D3-3): DS4_CUDA_SPARK_HBM_CACHE is
# retired.  Startup weight promotion is compiled unconditionally and gated
# at runtime (integrated devices only; policy knob DS4_WEIGHT_RESIDENCY,
# legacy opt-out DS4_CUDA_NO_HBM_CACHE), so cuda-spark is purely an
# arch-selection alias for CUDA_ARCH=sm_121 and the 08-05 installer
# plan-overcommit class (forum 378855/65) cannot be built.
# Include path so cuda/mmq/*.cu can find its sibling vendored headers and
# the ds4_ggml_stubs shim. The redirected ggml.h / ggml-impl.h / ggml-cuda.h
# live alongside the vendored common.cuh.
MMQ_INCLUDES := -Icuda/mmq
# -lcuda is required for the in-process VMM weight arena (CUDA driver API).
CUDA_LDLIBS ?= -lm -Xcompiler -pthread -L$(CUDA_HOME)/targets/sbsa-linux/lib -L$(CUDA_HOME)/lib64 -lcudart -lcublas -lcublasLt -lcuda
MMQ_OBJS := cuda/mmq/ds4_ggml_stubs.o cuda/mmq/ds4_mmq.o cuda/mmq/ds4_mmq_d2r.o cuda/mmq/quantize.o cuda/mmq/mmid.o cuda/mmq/mmvq.o cuda/mmq/ds4_repack.o cuda/mmq/ds4_fattn.o
QWEN38_PLE_CUDA_OBJ := cuda/qwen38_ple.o
DS4_CUDA_SUPPORT_OBJS := ds4_ple.o ds4_distributed.o ds4_cuda.o $(MMQ_OBJS) $(QWEN38_PLE_CUDA_OBJ)
DS4_CUDA_CORE_OBJS := ds4.o $(DS4_CUDA_SUPPORT_OBJS)
CORE_OBJS = $(DS4_CUDA_CORE_OBJS)
CPU_CORE_OBJS = ds4_cpu.o ds4_ple.o ds4_distributed.o
METAL_LDLIBS := $(LDLIBS)
CUDA_EXTRA_BINS := ds4_weight_server
endif

.PHONY: all help clean test cpu cuda cuda-spark cuda-generic cuda-regression \
        test-cuda-tokentile-ldmatrix \
        proof-cuda-smoke proof-cuda-long proof-cuda-opp-c \
        proof-rust-cuda-opp-c proof-inkling-adopted print-version \
        test-motif3-loader test-motif3-reference test-motif3-tokenizer \
        test-motif3-cuda test-motif3-resident test-motif3-batch \
        test-dots3-loader test-dots3-tokenizer \
        test-dots3-resident \
        test-qwen4exp-loader test-qwen4exp-tokenizer \
        test-qwen4exp-ple test-qwen4exp-ple-reference \
        test-qwen4exp-ple-cuda test-qwen4exp-primitives \
        test-qwen4exp-hc-forward \
        test-qwen4exp-ple-compute test-qwen4exp-ple-forward \
        test-qwen4exp-moe test-qwen4exp-moe-forward test-qwen4exp-gdn \
        test-qwen4exp-gdn-forward test-qwen4exp-qsa \
        test-qwen4exp-qsa-forward test-qwen4exp-batch \
        test-qwen4exp-verify \
        test-qwen-vision-attention test-qwen-vision-model test-qwen-vision-host \
        test-qwen-vision-norm test-qwen-vision-rope \
        test-mmid-fast \
        test-mmq-parity test-qwen35-cuda test-model-family-kernels test-inkling-kernels test-inkling-moe \
        test-inkling-attn-prep test-inkling-attention test-inkling-norm test-inkling-linear test-inkling-batch test-inkling-q8-batch test-inkling-media \
        test-solar-loader test-solar-kda test-solar-kda-prefill \
        test-solar-kda-chunk \
        test-glm53-loader test-glm53-vision-loader test-glm53-image \
        test-glm53-vision test-glm53-dsa test-glm53-session \
        test-glm53-multimodal-session \
        test-solar-gates test-solar-kv test-solar-tokenizer \
        test-solar-forward test-solar-session \
        test-exaone-ref test-exaone-kernels test-exaone-batch \
        pq2-0-test test-qwen35-rows test-ds41-vq test-ds41-moe test-ds41-fp8 test-ds41-indexer test-ds41-q4p test-ds41-engram test-ds41-forward \
        rust-bridge ds4-rs ds4-bench-rs ds4-server-rs test-kv-parity test-dist-parity test-route-parity test-server-parity test-catalog-parity test-tokenizer-parity test-session-parity

# The C host executables are deprecated: Rust owns host behavior
# (CONTRIBUTING.md); they build only on request and get no features.
C_HOST_DEPRECATED = @echo "warning: $@ is a deprecated C host; use the Rust host" >&2

ifeq ($(UNAME_S),Darwin)
all: ds4-eval ds4 ds4-server ds4-bench

help:
	@echo "DS4 build targets:"
	@echo "  make              Build the Rust hosts + ./ds4-eval (Metal)"
	@echo "  make cpu          Build the deprecated CPU-only C oracles (ds4-*-c) + ./ds4-eval"
	@echo "  make test         Build and run tests"
	@echo "  make rust-bridge  Compile native/bridge/ds4_bridge.o (Rust FFI skeleton)"
	@echo "  make test-kv-parity  C↔Rust KVC 4-way matrix (Phase 4)"
	@echo "  make test-dist-parity C↔Rust DS4D codecs + blocking runtime (Phase 6)"
	@echo "  make test-route-parity C↔Rust route_decide reason table (Phase 7)"
	@echo "  make test-server-parity C↔Rust HTTP door + parsers + tools + live tool stream + corrective retry + continuation + memgov /metrics (Phase 7)"
	@echo "  make test-catalog-parity C↔Rust shape catalog + mmap GGUF identify + tensor inventory + bind plan + host bind lookup + host load apply + host validate + host vocab apply + host layout + MTP/DSpark sibling catalogs (Phase 8)"
	@echo "  make test-tokenizer-parity C↔Rust tokenizer encode/decode/stop (Phase 8)"
	@echo "  make test-session-parity C↔Rust session ledger / DSV4 prefix (Phase 8)"
	@echo "  make ds4-c        Build the deprecated C oracle ./ds4-c"
	@echo "  make ds4-rs       Deprecated alias for ./ds4 (Rust default)"
	@echo "  make clean        Remove build outputs"

ds4-c: ds4_cli.o linenoise.o $(CORE_OBJS)
	$(C_HOST_DEPRECATED)
	$(CC) $(CFLAGS) -o $@ ds4_cli.o linenoise.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-server-c: ds4_server.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(C_HOST_DEPRECATED)
	$(CC) $(CFLAGS) -o $@ ds4_server.o ds4_kvstore.o rax.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-bench-c: ds4_bench.o $(CORE_OBJS)
	$(C_HOST_DEPRECATED)
	$(CC) $(CFLAGS) -o $@ ds4_bench.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-eval: ds4_eval.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_eval.o $(CORE_OBJS) $(METAL_LDLIBS)

cpu: ds4_cli_cpu.o ds4_server_cpu.o ds4_bench_cpu.o ds4_eval_cpu.o ds4_kvstore.o linenoise.o rax.o $(CPU_CORE_OBJS)
	$(C_HOST_DEPRECATED)
	$(CC) $(CFLAGS) -o ds4-c ds4_cli_cpu.o linenoise.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-server-c ds4_server_cpu.o ds4_kvstore.o rax.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-bench-c ds4_bench_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-eval ds4_eval_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)

cuda-regression:
	@echo "cuda-regression requires a CUDA build"

proof-cuda-smoke proof-cuda-long proof-cuda-opp-c proof-rust-cuda-opp-c proof-inkling-adopted:
	@echo "$@ requires a CUDA build"
else
all: help

help:
	@echo "DS4 build targets:"
	@echo "  make cuda-spark          Build CUDA for DGX Spark / GB10 (sm_121a arch alias)"
	@echo "  make ds4-bench-perf        Build ./ds4-bench-perf with Rust NVTX (after CUDA build)"
	@echo "  make ds4-perf              Build standalone profiling orchestration"
	@echo "  make ds4-perf-gpu          Build optional CUDA 13.3 calibration/CUPTI helper"
	@echo "  make cuda-generic        Build CUDA for a generic local CUDA GPU"
	@echo "  make cuda CUDA_ARCH=sm_N Build CUDA with an explicit nvcc -arch value"
	@echo "  make cpu                 Build CPU-only C oracles (ds4-*-c) + ./ds4-eval"
	@echo "  make test                Build and run tests (reuses the last cuda-* configuration)"
	@echo "  make rust-bridge         Compile native/bridge/ds4_bridge.o (Rust FFI skeleton)"
	@echo "  make ds4 / ds4-server    Build Rust defaults (Cargo bin names stay *-rs)"
	@echo "  make ds4-c / ds4-server-c Build the deprecated C oracles"
	@echo "  make ds4-rs              Deprecated alias that copies ./ds4"
	@echo "  make test-kv-parity      C↔Rust KVC 4-way matrix (Phase 4)"
	@echo "  make test-dist-parity    C↔Rust DS4D codecs + blocking runtime (Phase 6)"
	@echo "  make test-route-parity   C↔Rust route_decide reason table (Phase 7)"
	@echo "  make test-server-parity  C↔Rust HTTP door + parsers + tools + live tool stream + corrective retry + continuation + memgov /metrics (Phase 7)"
	@echo "  make test-catalog-parity C↔Rust shape catalog + mmap GGUF identify + tensor inventory + bind plan + host bind lookup + host load apply + host validate + host vocab apply + host layout + MTP/DSpark sibling catalogs (Phase 8)"
	@echo "  make test-tokenizer-parity C↔Rust tokenizer encode/decode/stop (Phase 8)"
	@echo "  make test-session-parity C↔Rust session ledger / DSV4 prefix (Phase 8)"
	@echo "  make proof-rust-cuda-opp-c C→Rust OPP-C host parity (oracle ./ds4-c, candidate ./ds4)"
	@echo "  make ds4-server-rs       Deprecated alias that copies ./ds4-server"
	@echo "  make clean               Remove build outputs (keeps the recorded cuda configuration)"

# GB10 / DGX Spark is compute capability 12.1. Without an explicit -arch,
# nvcc 13.0 emits compute_75 PTX that the driver JITs onto sm_121 with
# Turing-era codepaths (no cp.async, no Blackwell MMA) — measurably slower
# MMQ prefill. The arch must reach the sub-make as CUDA_ARCH (not inside a
# pre-expanded NVCCFLAGS, where the parent's empty NVCC_ARCH_FLAGS would
# erase it), so spark defines travel via NVCC_EXTRA_FLAGS instead.
cuda-spark:
	@printf '%s\n' '# written by make cuda-spark (see the config include note in Makefile)' 'CUDA_ARCH := sm_121' 'NVCC_EXTRA_FLAGS :=' > .ds4-cuda-config.mk
	$(MAKE) -B ds4-eval ds4 ds4-server ds4-bench $(CUDA_EXTRA_BINS) CUDA_ARCH=sm_121 NVCC_EXTRA_FLAGS=""

cuda-generic:
	@printf '%s\n' '# written by make cuda-generic (see the config include note in Makefile)' 'CUDA_ARCH := native' > .ds4-cuda-config.mk
	$(MAKE) ds4-eval ds4 ds4-server ds4-bench $(CUDA_EXTRA_BINS) CUDA_ARCH=native

cuda:
	@if [ -z "$(strip $(CUDA_ARCH))" ]; then \
		echo "error: specify CUDA_ARCH, for example: make cuda CUDA_ARCH=sm_120"; \
		echo "       or use make cuda-spark / make cuda-generic"; \
		exit 2; \
	fi
	@printf '%s\n' '# written by make cuda (see the config include note in Makefile)' 'CUDA_ARCH := $(strip $(CUDA_ARCH))' > .ds4-cuda-config.mk
	$(MAKE) ds4-eval ds4 ds4-server ds4-bench $(CUDA_EXTRA_BINS) CUDA_ARCH="$(CUDA_ARCH)"

ds4-c: ds4_cli.o linenoise.o $(CORE_OBJS)
	$(C_HOST_DEPRECATED)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

ds4-server-c: ds4_server.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(C_HOST_DEPRECATED)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

ds4-bench-c: ds4_bench.o $(CORE_OBJS)
	$(C_HOST_DEPRECATED)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

ds4-eval: ds4_eval.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

cpu: ds4_cli_cpu.o ds4_server_cpu.o ds4_bench_cpu.o ds4_eval_cpu.o ds4_kvstore.o linenoise.o rax.o $(CPU_CORE_OBJS)
	$(C_HOST_DEPRECATED)
	$(CC) $(CFLAGS) -o ds4-c ds4_cli_cpu.o linenoise.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-server-c ds4_server_cpu.o ds4_kvstore.o rax.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-bench-c ds4_bench_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-eval ds4_eval_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)

cuda-regression: tests/cuda_long_context_smoke
	./tests/cuda_long_context_smoke

# Proof-harness scenarios. Each is a thin wrapper around tests/ds4_proof.py
# --scenario <name>. They expect DS4_PROOF_BASE (and, for MTP scenarios,
# DS4_PROOF_MTP) in the environment; ds4 must already be built. The harness
# materializes the (canonical x overlay) matrix, writes work_dir/expanded-plan.json,
# runs every cell, and reports per-cell selected-token-id MD5s with vs-canonical-
# counterpart parity contracts.
# The V4.1 (ds41) family has no prompt entry: set DS4_PROOF_ENGRAM to its
# engram dir (the artifact records the converting host's shard paths) and the
# harness tokenizes the fixture to ids and runs --gen-ids --engram-dir, with
# --no-graph on the cuda-eager arm (that route takes its graph switch as a
# flag, not from DS4_CUDA_LAYER_GRAPHS). DS4_PROOF_ZCHAIN is optional.
#   - smoke / long: capture-vs-eager PARITY (two paths in one build must match).
#   - opp-c: FP8 KV DRIFT gate. Single canonical, no parity contract; each cell
#     is checked against the configured architecture's committed golden so
#     lossy-FP8 numeric drift between builds is caught. Never replace a golden
#     with candidate output; validate it against the frozen C tag first.
#     Generate a newly approved architecture golden with:
#       tests/ds4_proof.py --scenario cuda-opp-c-full \
#         --write-expected <architecture-golden.json> [weight-server flags]
#   - rust opp-c: HOST PARITY gate. The C oracle (./ds4-c) writes an ephemeral
#     snapshot and the Rust binary checks it through the same stable runner
#     path. This complements, and never replaces, the committed native golden.
DS4_PROOF_REQUIRE_BASE = @if [ -z "$$DS4_PROOF_BASE" ]; then echo "$@: set DS4_PROOF_BASE to a base model gguf path" >&2; exit 2; fi
ifeq ($(strip $(CUDA_ARCH)),sm_121)
DS4_PROOF_OPPC_EXPECTED := tests/proof/expected/cuda-opp-c-full-sm121a-v0.6.5-dfm-4d40d97.json
else
DS4_PROOF_OPPC_EXPECTED := tests/proof/expected/cuda-opp-c-full.json
endif
DS4_PROOF_OPPC_RUNNER := /tmp/ds4_proof/proof-cuda-opp-c-bin

proof-cuda-smoke: ds4
	$(DS4_PROOF_REQUIRE_BASE)
	tests/ds4_proof.py --scenario cuda-capture-smoke --work-dir /tmp/ds4_proof/$@

proof-inkling-adopted: ds4
	$(DS4_PROOF_REQUIRE_BASE)
	tests/ds4_proof.py --scenario inkling-adopted-rollback --work-dir /tmp/ds4_proof/$@

proof-cuda-long: ds4
	$(DS4_PROOF_REQUIRE_BASE)
	tests/ds4_proof.py --scenario cuda-long-context-full --work-dir /tmp/ds4_proof/$@

proof-cuda-opp-c: ds4-c
	$(DS4_PROOF_REQUIRE_BASE)
	@set -eu; \
		mkdir -p /tmp/ds4_proof; \
		ln -sfn "$(CURDIR)/ds4-c" "$(DS4_PROOF_OPPC_RUNNER)"; \
		echo "proof_expected=$(DS4_PROOF_OPPC_EXPECTED)"; \
		tests/ds4_proof.py --bin "$(DS4_PROOF_OPPC_RUNNER)" \
			--scenario cuda-opp-c-full --work-dir /tmp/ds4_proof/$@ \
			--check-expected $(DS4_PROOF_OPPC_EXPECTED)

# Candidate ./ds4 (Rust) vs oracle ./ds4-c (C). Same inode or same hash is a
# false-green (Rust-vs-Rust) and must die.
proof-rust-cuda-opp-c: ds4 ds4-c
	$(DS4_PROOF_REQUIRE_BASE)
	@set -eu; \
		if [ "$(CURDIR)/ds4" -ef "$(CURDIR)/ds4-c" ] || \
		   [ "$$(sha256sum ds4 | awk '{print $$1}')" = "$$(sha256sum ds4-c | awk '{print $$1}')" ]; then \
			echo "proof guard: ./ds4 and ./ds4-c are the same binary" >&2; \
			exit 2; \
		fi; \
		mkdir -p /tmp/ds4_proof; \
		root=$$(mktemp -d /tmp/ds4_proof/$@.XXXXXX); \
		runner=$$root/bin; \
		expected=$$root/c-expected.json; \
		mkdir -p "$$root/c" "$$root/rust"; \
		ln -s "$(CURDIR)/ds4-c" "$$runner"; \
		echo "proof_artifacts=$$root"; \
		tests/ds4_proof.py --bin "$$runner" --scenario cuda-opp-c-full \
			--work-dir "$$root/c" --write-expected "$$expected"; \
		ln -sfn "$(CURDIR)/ds4" "$$runner"; \
		tests/ds4_proof.py --bin "$$runner" --scenario cuda-opp-c-full \
			--work-dir "$$root/rust" --check-expected "$$expected"
endif

ds4.o: ds4.c $(GEMMA4_NATIVE_INCS) $(NAIVE_NATIVE_INCS) $(IQUEST_NATIVE_INCS) ds4_mimo2_bind.inc ds4_mimo2_plan.h ds4_mimo2_graph.inc ds4_mimo2_batch.inc ds4_mimo2_session.inc ds4_mimo2_mtp.inc ds4_mimo2_media.inc ds4_mimo2_payload.inc ds4_mimo2_dflash.inc cuda/mimo2_dflash_host.h ds4_dots3_batch.inc ds4_dots3_mtp.inc ds4_step37_graph.inc ds4_step37_vision.inc ds4_ling3vl_graph.inc ds4_ling3vl_vision.inc ds4_ling3vl_rope.h ds4_ling3vl_batch.inc ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h ds4_distributed.h ds4_gpu.h ds41_forward.h ds41_kvfmt.h ds4_ds41_forward.inc vendor/stb_image.h ds4_ds41_sample.inc ds4_ds41_graph.inc ds4_ds41_draft.inc ds4_ds41_vision.inc
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ ds4.c

# Rust FFI seam: wraps ds4.h so crates/ds4-sys never bindgens the engine header.
# Not linked into the C oracles. Phase 3 shadows link this object plus CORE_OBJS.
rust-bridge: native/bridge/ds4_bridge.o

native/bridge/ds4_bridge.o: native/bridge/ds4_bridge.c native/bridge/ds4_bridge.h native/bridge/ds4_host_load.h native/bridge/ds4_payload_file.h ds4.h ds4_distributed.h ds41_forward.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ native/bridge/ds4_bridge.c

# Phase 9: Rust host is the default name. Cargo [[bin]] stays *-rs;
# Makefile copies onto ./ds4 ./ds4-server ./ds4-bench.
# C oracles are ./ds4-c ./ds4-server-c ./ds4-bench-c.
# ./ds4-eval stays C.
DS4_RS_ROOT := $(abspath .)
DS4_RS_LINK_OBJS := native/bridge/ds4_bridge.o $(CORE_OBJS)
DS4_RS_SOURCES := Cargo.toml Cargo.lock $(shell find crates -type f -print) \
	vendor/hf-chat-template/Cargo.toml $(shell find vendor/hf-chat-template/src -type f -print)
# Cargo does not fingerprint external link-object contents; include them in rustc metadata.
DS4_RS_LINK_FINGERPRINT = $(shell cksum $(DS4_RS_LINK_OBJS) 2>/dev/null | cksum | awk '{print $$1}')
# Cargo honors an externally supplied CARGO_TARGET_DIR. Copy the binary from
# that same directory so sandboxed/CI builds cannot silently publish a stale
# workspace-local target/release artifact.
DS4_RS_TARGET_DIR := $(if $(CARGO_TARGET_DIR),$(CARGO_TARGET_DIR),target)
ifeq ($(UNAME_S),Darwin)
DS4_RS_LIBS := -C link-arg=-framework -C link-arg=Foundation \
	-C link-arg=-framework -C link-arg=Metal -C link-arg=-lm
else
DS4_RS_GCCLIB := $(dir $(shell gcc -print-libgcc-file-name))
DS4_RS_LIBS := -C link-arg=-L$(CUDA_HOME)/targets/sbsa-linux/lib \
	-C link-arg=-L$(CUDA_HOME)/lib64 \
	-C link-arg=-L$(DS4_RS_GCCLIB) \
	-C link-arg=-lcudart -C link-arg=-lcublas -C link-arg=-lcublasLt -C link-arg=-lcuda \
	-C link-arg=-lstdc++ -C link-arg=-latomic -C link-arg=-lgcc \
	-C link-arg=-ldl -C link-arg=-lm -C link-arg=-lpthread -C link-arg=-lc
endif

ds4: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --bin ds4-rs --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/ds4-rs" $@

.PHONY: ds4-perf ds4-perf-gpu
ds4-perf:
	cargo build --release --locked -p ds4-perf
	cp -f "$(DS4_RS_TARGET_DIR)/release/ds4-perf" $@

# Profiling-only CUDA bindings; inference packages do not depend on this helper.
ds4-perf-gpu:
	cargo build --release --locked -p ds4-perf-gpu --features cuda
	cp -f "$(DS4_RS_TARGET_DIR)/release/ds4-perf-gpu" $@
	cp -f "$(DS4_RS_TARGET_DIR)/release/libds4_perf_gpu.so" libds4_perf_gpu.so

# NVTX is an optional Rust-host dependency; native linking stays identical.
# The official SDK build requires libclang for bindgen.
ds4-bench: DS4_RS_BENCH_FEATURES = native
ds4-bench-perf: DS4_RS_BENCH_FEATURES = native,perf-nvtx
.PHONY: ds4-bench ds4-bench-perf
ds4-bench ds4-bench-perf: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --bin ds4-bench-rs --release --features $(DS4_RS_BENCH_FEATURES) -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/ds4-bench-rs" $@

tests/naive_gate: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example naive_gate --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/naive_gate" $@

# Match h3.c arithmetic: --use_fast_math changes BF16 attention values.
H3_NVCCFLAGS := -O3 -std=c++17 $(NVCC_ARCH_FLAGS) -Xcompiler $(NATIVE_CPU_FLAG) -Xcompiler -pthread
H3_OBJS := $(addprefix native/h3/h3_,$(addsuffix _gpu.o,text dit vision device))
H3_LIBS = $(DS4_RS_LIBS) -C link-arg=-lcublasLt
# Cargo must relink whenever any linked object changes.
H3_LINK_ARGS = -C metadata=$(shell cksum $(filter %.o,$^) </dev/null 2>/dev/null | cksum | awk '{print $$1}') \
	$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(filter %.o,$^))

$(H3_OBJS): %.o: %.cu %.h
	$(NVCC) $(H3_NVCCFLAGS) $(DEPFLAGS) -c -o $@ $<

H3_GATES := $(addprefix tests/h3_,$(addsuffix _gate,text dit vision multimodal video_encoder audio_encoder device partition canvas reference))
tests/h3_text_gate: native/h3/h3_text_gpu.o
tests/h3_dit_gate: native/h3/h3_text_gpu.o native/h3/h3_dit_gpu.o
tests/h3_vision_gate: native/h3/h3_vision_gpu.o
tests/h3_multimodal_gate: native/h3/h3_text_gpu.o native/h3/h3_vision_gpu.o
tests/h3_video_encoder_gate tests/h3_audio_encoder_gate tests/h3_reference_gate: native/h3/h3_dit_gpu.o
tests/h3_device_gate: native/h3/h3_device_gpu.o
tests/h3_device_gate: H3_LIBS = $(DS4_RS_LIBS)
# Header/canvas readers do not need a GPU object or CUDA libraries.
tests/h3_partition_gate tests/h3_canvas_gate: H3_LIBS =

$(H3_GATES): tests/%: $(DS4_RS_SOURCES)
	cargo rustc -p ds4-core --example $* --release --features h3-gates -- \
		$(H3_LINK_ARGS) $(H3_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/$*" $@

tests/h3/native_test: tests/h3/test_native.cu native/h3/h3_dit_gpu.cu native/h3/h3_dit_gpu.h native/h3/h3_text_gpu.o native/h3/h3_vision_gpu.o
	$(NVCC) $(H3_NVCCFLAGS) -o $@ $< native/h3/h3_text_gpu.o native/h3/h3_vision_gpu.o -lcublasLt

# Portable reference tests: host-only, without model weights.
H3_REFERENCE_TESTS := test_host_portable test_av_mux test_tokenizer_portable
H3_REFERENCE_SUITE := $(addprefix tests/h3-,$(H3_REFERENCE_TESTS))

$(H3_REFERENCE_SUITE): tests/h3-%: $(DS4_RS_SOURCES)
	cargo build -p ds4-core --example $* --release --features h3-gates --locked
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/$*" $@

.PHONY: tests/h3-suite
# Report every result; exit 3 identifies missing optional test artifacts.
tests/h3-suite: $(H3_REFERENCE_SUITE)
	@status=0; \
	for test in $(H3_REFERENCE_SUITE); do \
		printf '== %s\n' "$$test"; \
		./$$test; \
		case $$? in \
		0) ;; \
		3) printf 'skip: %s reported a missing artifact\n' "$$test" ;; \
		*) status=1 ;; \
		esac; \
	done; \
	exit $$status

tools/minimax_h3/ppm_diff: tools/minimax_h3/ppm_diff.c
	$(CC) $(CFLAGS) -o $@ $< -lm

# H3 hosts link only H3 objects; the LLM engine remains independent.
h3-rs: $(H3_OBJS)
h3-rs: H3_PACKAGE = ds4-cli
h3-server-rs: $(filter-out native/h3/h3_device_gpu.o,$(H3_OBJS))
h3-server-rs: H3_PACKAGE = ds4-server
h3-rs h3-server-rs: $(DS4_RS_SOURCES)
	cargo rustc -p $(H3_PACKAGE) --bin $@ --release --features native -- \
		$(H3_LINK_ARGS) $(H3_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/$@" $@

# Common residency probes use at most one MiB of actual model-file mapping.
tests/weight_mapping_probe: tests/test_weight_mapping.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $< -lcudart

tests/weight_mapping_policy: tests/test_weight_mapping_policy.cu $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -DDS4_USE_CUDA -o $@ $^ $(CUDA_LDLIBS)

tests/test_gemma4_primitives: tests/test_gemma4_primitives.cu cuda/gemma4_primitives.cuh cuda/gemma4_attn.cuh cuda/gemma4_attn_mma.cuh cuda/gemma4_attn_split.cuh cuda/gemma4_attn_split_mma.cuh ds4_gemma4_ref.h ds4_gemma4_plan.h
	$(NVCC) $(NVCCFLAGS) --fmad=false -o $@ $<

.PHONY: test-gemma4-primitives
test-gemma4-primitives: tests/test_gemma4_primitives
	./tests/test_gemma4_primitives

# The fused verify head against the one-row head, byte for byte. Production
# flags on purpose: the claim is about the production arithmetic, so no
# --fmad=false here.
tests/gemma4_head_rows: tests/gemma4_head_rows.cu cuda/gemma4_head.cuh cuda/gemma4_primitives.cuh ds4_gemma4_ref.h ds4_gemma4_plan.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-gemma4-head-rows
test-gemma4-head-rows: tests/gemma4_head_rows
	./tests/gemma4_head_rows

# The persistent layer-book MoE decode against the per-expert kernels it
# replaces, on one synthetic R13+8 layer at the artifact's geometry. The
# gate/up pass is expected near-exact (the row sum's FP32 order changes);
# the down pass is expected bit-identical.
tests/gemma4_moe_persist: tests/gemma4_moe_persist.cu cuda/gemma4_moe_persist.cuh cuda/gemma_vq_decode.cuh cuda/gemma4_moe_fused.cuh cuda/gemma4_primitives.cuh cuda/glm_vq.cuh ds4_gemma4_ref.h ds4_gemma4_plan.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-gemma4-moe-persist
test-gemma4-moe-persist: tests/gemma4_moe_persist
	./tests/gemma4_moe_persist

# The Gemma Q4_K decode against the shared dispatcher it replaces, at the
# artifact's matrix shapes. The row sum's FP32 order differs (the scalar
# fallback's lane sets); the gate measures the distance.
tests/gemma4_q4_decode: tests/gemma4_q4_decode.cu cuda/gemma4_q4_decode.cuh cuda/gemma4_primitives.cuh cuda/glm_vq.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh ds4_gemma4_ref.h ds4_gemma4_plan.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-gemma4-q4-decode
test-gemma4-q4-decode: tests/gemma4_q4_decode
	./tests/gemma4_q4_decode

# The sliding-ring resume rule the serial and bank lanes share, model-free.
tests/gemma4_ring: tests/gemma4_ring.c ds4_gemma4_plan.h
	$(CC) $(CFLAGS) -o $@ tests/gemma4_ring.c

.PHONY: test-gemma4-ring
test-gemma4-ring: tests/gemma4_ring
	./tests/gemma4_ring

tests/test_iquest_primitives: tests/test_iquest_primitives.cu cuda/iquest_primitives.cuh ds4_iquest_ref.h
	$(NVCC) $(NVCCFLAGS) --fmad=false -o $@ $<

tests/iquest_attention_profile: tests/iquest_attention_profile.cu cuda/iquest_primitives.cuh cuda/iquest_prefill.cuh cuda/iquest_decode.cuh ds4_iquest_ref.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

tests/iquest_attn_precision: tests/iquest_attn_precision.cu cuda/iquest_prefill.cuh cuda/iquest_primitives.cuh ds4_iquest_ref.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

tests/iquest_reduce_verify: tests/iquest_reduce_verify.cu cuda/iquest_primitives.cuh ds4_iquest_ref.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

tests/iquest_router_profile: tests/iquest_router_profile.cu cuda/iquest_primitives.cuh cuda/iquest_router.cuh ds4_iquest_ref.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

tests/iquest_router_verify: tests/iquest_router_verify.cu cuda/iquest_router.cuh cuda/iquest_primitives.cuh ds4_iquest_ref.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

tests/test_iquest_dispatch: tests/test_iquest_dispatch.c ds4.c $(IQUEST_NATIVE_INCS)
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -o $@ $< -Wl,--gc-sections $(LDLIBS)

.PHONY: test-iquest-primitives test-iquest-dispatch
test-iquest-primitives: tests/test_iquest_primitives
	./tests/test_iquest_primitives

test-iquest-dispatch: tests/test_iquest_dispatch
	./tests/test_iquest_dispatch

tests/xing41_mtp_logits: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example xing41_mtp_logits --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/xing41_mtp_logits" $@

tests/iquest_verify: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example iquest_verify --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/iquest_verify" $@

tests/iquest_bank_verify: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example iquest_bank_verify --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/iquest_bank_verify" $@

tests/iquest_perf_verify: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example iquest_perf_verify --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/iquest_perf_verify" $@

tests/ds41_boundary_verify: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example ds41_boundary_verify --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/ds41_boundary_verify" $@

tests/test_ds41_kv_import: tests/test_ds41_kv_import.c ds4_ds41_kvreuse.inc
	$(CC) $(CFLAGS) -o $@ tests/test_ds41_kv_import.c

.PHONY: test-ds41-kv-import test-ds41-vision-gate
test-ds41-kv-import: tests/test_ds41_kv_import
	./tests/test_ds41_kv_import
	python3 tests/test_ds41_model_lifetime.py

test-ds41-vision-gate:
	python3 tests/test_ds41_images.py
	python3 tests/test_ds41_vision_stage.py
	python3 tests/test_ds41_vision_gate.py

tests/test_ds41_bridge_lifetime: tests/test_ds41_bridge_lifetime.c native/bridge/ds4_bridge.c native/bridge/ds4_bridge.h native/bridge/ds4_payload_file.h
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -I. -o $@ $< -Wl,--gc-sections

.PHONY: test-ds41-bridge-lifetime test-ds41-moe-fork test-ds41-gr-forward \
        test-ds41-boundary test-ds41-history test-ds41-trace test-ds41-kv-rows \
        test-ds41-rollback
test-ds41-bridge-lifetime: tests/test_ds41_bridge_lifetime
	./tests/test_ds41_bridge_lifetime

test-ds41-moe-fork:
	python3 tests/ds41_moe_fork_gate.py

test-ds41-gr-forward:
	python3 tests/ds41_gr_forward_gate.py

test-ds41-boundary:
	python3 tests/ds41_generate_boundary_gate.py

test-ds41-history:
	python3 tests/ds41_generate_history_gate.py

test-ds41-trace:
	python3 tests/ds41_trace_frontier_gate.py

test-ds41-kv-rows:
	python3 tests/ds41_kv_rows_gate.py

test-ds41-rollback:
	python3 tests/ds41_rollback_gate.py

tests/test_iquest_prefix.o: tests/test_iquest_prefix.c ds4.c $(IQUEST_NATIVE_INCS)
	$(CC) $(CFLAGS) -DDS4_USE_CUDA -ffunction-sections -fdata-sections $(DEPFLAGS) -c -o $@ $<

tests/test_iquest_prefix: tests/test_iquest_prefix.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ -Xlinker --gc-sections $(CUDA_LDLIBS)

tests/naive_serve_gate: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example naive_serve_gate --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/naive_serve_gate" $@

# Phase 4: C KVC oracle linked against ds4_kvstore.o (no CUDA engine).
tests/parity/kv_c_oracle: tests/parity/kv_c_oracle.c tests/parity/kv_c_stubs.c ds4_kvstore.o
	$(CC) $(CFLAGS) -I. -o $@ tests/parity/kv_c_oracle.c tests/parity/kv_c_stubs.c ds4_kvstore.o -lm

test-kv-parity: tests/parity/kv_c_oracle
	DS4_KV_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/kv_c_oracle cargo test -p ds4-kv

# Phase 6: explicit DS4D integer codecs vs C htonl records.
tests/parity/dist_c_oracle: tests/parity/dist_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/dist_c_oracle.c -lm

test-dist-parity: tests/parity/dist_c_oracle
	DS4_DIST_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/dist_c_oracle cargo test -p ds4-dist

tests/parity/route_c_oracle: tests/parity/route_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/route_c_oracle.c

tests/parity/server_c_oracle: tests/parity/server_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/server_c_oracle.c

tests/parity/parse_c_oracle: tests/parity/parse_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/parse_c_oracle.c

tests/parity/stream_c_oracle: tests/parity/stream_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/stream_c_oracle.c

tests/parity/tool_stream_c_oracle: tests/parity/tool_stream_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/tool_stream_c_oracle.c

tests/parity/dsml_c_oracle: tests/parity/dsml_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/dsml_c_oracle.c

tests/parity/retry_c_oracle: tests/parity/retry_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/retry_c_oracle.c

tests/parity/admit_c_oracle: tests/parity/admit_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/admit_c_oracle.c

tests/parity/render_c_oracle: tests/parity/render_c_oracle.c tests/parity/render_tools_inc.c
	$(CC) $(CFLAGS) -o $@ tests/parity/render_c_oracle.c

tests/parity/bridge_null_oracle: tests/parity/bridge_null_oracle.c tests/parity/bridge_null_stubs.c native/bridge/ds4_bridge.c native/bridge/ds4_bridge.h native/bridge/ds4_payload_file.h ds4_distributed.h
	$(CC) $(CFLAGS) -I. -o $@ tests/parity/bridge_null_oracle.c tests/parity/bridge_null_stubs.c native/bridge/ds4_bridge.c $(LDLIBS)

tests/parity/cont_c_oracle: tests/parity/cont_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/cont_c_oracle.c

tests/parity/memgov_c_oracle: tests/parity/memgov_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/memgov_c_oracle.c

test-route-parity: tests/parity/route_c_oracle tests/parity/server_c_oracle tests/parity/parse_c_oracle tests/parity/stream_c_oracle tests/parity/tool_stream_c_oracle tests/parity/dsml_c_oracle tests/parity/retry_c_oracle tests/parity/admit_c_oracle tests/parity/render_c_oracle tests/parity/bridge_null_oracle tests/parity/cont_c_oracle tests/parity/memgov_c_oracle tests/parity/kv_c_oracle
	DS4_ROUTE_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/route_c_oracle \
	DS4_SERVER_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/server_c_oracle \
	DS4_PARSE_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/parse_c_oracle \
	DS4_STREAM_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/stream_c_oracle \
	DS4_TOOL_STREAM_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/tool_stream_c_oracle \
	DS4_DSML_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/dsml_c_oracle \
	DS4_RETRY_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/retry_c_oracle \
	DS4_ADMIT_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/admit_c_oracle \
	DS4_RENDER_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/render_c_oracle \
	DS4_BRIDGE_NULL_ORACLE=$(DS4_RS_ROOT)/tests/parity/bridge_null_oracle \
	DS4_CONT_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/cont_c_oracle \
	DS4_MEMGOV_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/memgov_c_oracle \
	DS4_KV_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/kv_c_oracle \
		cargo test -p ds4-server

test-server-parity: test-route-parity
	python3 tests/test_prefill_cancel.py

tests/parity/shape_c_oracle: tests/parity/shape_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/shape_c_oracle.c

tests/parity/catalog_c_oracle: tests/parity/catalog_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/catalog_c_oracle.c

tests/parity/tensor_c_oracle: tests/parity/tensor_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/tensor_c_oracle.c

tests/parity/bind_c_oracle: tests/parity/bind_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/bind_c_oracle.c

tests/parity/bind_lookup_c_oracle: tests/parity/bind_lookup_c_oracle.c native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) -I. -o $@ tests/parity/bind_lookup_c_oracle.c

tests/parity/load_c_oracle: tests/parity/load_c_oracle.c native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) -I. -o $@ tests/parity/load_c_oracle.c

tests/parity/validate_c_oracle: tests/parity/validate_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/validate_c_oracle.c -lm

tests/parity/layout_c_oracle: tests/parity/layout_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/layout_c_oracle.c

tests/parity/vocab_c_oracle: tests/parity/vocab_c_oracle.c native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) -I. -o $@ tests/parity/vocab_c_oracle.c

tests/parity/tokenizer_c_oracle: tests/parity/tokenizer_c_oracle.c ds4.c ds4.h native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

test-catalog-parity: tests/parity/shape_c_oracle tests/parity/catalog_c_oracle tests/parity/tensor_c_oracle tests/parity/bind_c_oracle tests/parity/bind_lookup_c_oracle tests/parity/load_c_oracle tests/parity/validate_c_oracle tests/parity/layout_c_oracle tests/parity/vocab_c_oracle tests/parity/tokenizer_c_oracle tests/parity/session_c_oracle tests/parity/payload_c_oracle
	DS4_SHAPE_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/shape_c_oracle \
	DS4_CATALOG_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/catalog_c_oracle \
	DS4_TENSOR_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/tensor_c_oracle \
	DS4_BIND_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/bind_c_oracle \
	DS4_BIND_LOOKUP_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/bind_lookup_c_oracle \
	DS4_LOAD_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/load_c_oracle \
	DS4_VALIDATE_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/validate_c_oracle \
	DS4_LAYOUT_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/layout_c_oracle \
	DS4_VOCAB_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/vocab_c_oracle \
	DS4_TOKENIZER_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/tokenizer_c_oracle \
	DS4_SESSION_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/session_c_oracle \
	DS4_PAYLOAD_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/payload_c_oracle \
		cargo test -p ds4-core

test-tokenizer-parity: tests/parity/tokenizer_c_oracle tests/parity/vocab_c_oracle
	DS4_TOKENIZER_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/tokenizer_c_oracle \
	DS4_VOCAB_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/vocab_c_oracle \
		cargo test -p ds4-core --test tokenizer

tests/parity/session_c_oracle: tests/parity/session_c_oracle.c ds4.c ds4.h native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

tests/parity/payload_c_oracle: tests/parity/payload_c_oracle.c
	$(CC) $(CFLAGS) -o $@ tests/parity/payload_c_oracle.c

test-session-parity: tests/parity/session_c_oracle tests/parity/payload_c_oracle
	DS4_SESSION_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/session_c_oracle \
	DS4_PAYLOAD_C_ORACLE=$(DS4_RS_ROOT)/tests/parity/payload_c_oracle \
		cargo test -p ds4-core --test session --test payload

ds4-server: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-server --bin ds4-server-rs --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/ds4-server-rs" $@

# Transition aliases. Prefer the default names.
ds4-rs: ds4
	cp -f ds4 $@

ds4-bench-rs: ds4-bench
	cp -f ds4-bench $@

ds4-server-rs: ds4-server
	cp -f ds4-server $@

ds4_ple.o: ds4_ple.c ds4_ple.h ds4_ple_ring.h native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ ds4_ple.c

ds4_cli.o: ds4_cli.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h ds4_distributed.h linenoise.h
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ ds4_cli.c

ds4_distributed.o: ds4_distributed.c ds4_distributed.h ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ ds4_distributed.c

# Version stamp: git describe in a checkout; the committed VERSION file
# (bumped at each release cut) covers gitless trees and tag-less clones.
# No --always in the describe tier: on an installer clone without tags it
# "succeeds" with a bare hash, VERSION is never read, and the update check
# treats the unparseable local as older -> daily self-nag on release builds.
DS4_BUILD_VERSION := $(shell git describe --tags --dirty 2>/dev/null || cat VERSION 2>/dev/null || echo unknown)

print-version:
	@echo $(DS4_BUILD_VERSION)

ds4_server.o: ds4_server.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h ds4_distributed.h ds4_kvstore.h rax.h Makefile VERSION
	$(CC) $(CFLAGS) -DDS4_BUILD_VERSION='"$(DS4_BUILD_VERSION)"' $(DEPFLAGS) -c -o $@ ds4_server.c

ds4_bench.o: ds4_bench.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ ds4_bench.c

ds4_eval.o: ds4_eval.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ ds4_eval.c

ds4_kvstore.o: ds4_kvstore.c ds4_kvstore.h ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ ds4_kvstore.c

ds4_test.o: tests/ds4_test.c ds4_server.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h ds4_distributed.h ds4_kvstore.h rax.h
	$(CC) $(CFLAGS) -Wno-unused-function $(DEPFLAGS) -c -o $@ tests/ds4_test.c

tests/cuda_long_context_smoke.o: tests/cuda_long_context_smoke.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ tests/cuda_long_context_smoke.c

tests/cuda_tokentile_ldmatrix.o: tests/cuda_tokentile_ldmatrix.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ tests/cuda_tokentile_ldmatrix.c

tests/test_solar_kda.o tests/test_solar_kda_prefill.o tests/test_solar_gates.o \
    tests/test_solar_kv.o tests/test_model_family_kernels.o tests/test_qwen4exp_primitives.o \
    tests/test_qwen4exp_ple_compute.o tests/test_qwen4exp_moe.o tests/test_qwen4exp_gdn.o \
    tests/test_solar_kda_chunk.o tests/test_glm53_dsa.o: %.o: %.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_solar_fattn.o: tests/test_solar_fattn.c ds4_gpu.h cuda/mmq/ds4_mmq.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_inkling_kernels.o tests/test_qwen_vision_attention.o tests/test_qwen_vision_norm.o \
    tests/test_qwen_vision_rope.o: %.o: %.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. $(DEPFLAGS) -c -o $@ $<

tests/test_inkling_moe.o: tests/test_inkling_moe.c tests/fixtures/inkling/moe-vectors.h ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. $(DEPFLAGS) -c -o $@ $<

tests/test_inkling_attn_prep.o tests/test_inkling_attention.o tests/test_inkling_norm.o \
    tests/test_inkling_linear.o tests/test_inkling_q8_batch.o tests/test_inkling_media.o: %.o: %.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -I. $(DEPFLAGS) -c -o $@ $<

tests/test_inkling_forward.o tests/test_inkling_mtp.o tests/test_inkling_mtp_shared.o: %.o: %.c ds4.c ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -fno-fast-math -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. $(DEPFLAGS) -c -o $@ $<

tests/test_inkling_session.o: tests/test_inkling_session.c ds4.c ds4.h ds4_gpu.h native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) -O0 -fno-fast-math -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. $(DEPFLAGS) -c -o $@ $<

tests/test_inkling_encoders.o: tests/test_inkling_encoders.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -fno-fast-math -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. $(DEPFLAGS) -c -o $@ $<

tests/test_qwen4exp_hc_forward.o tests/test_qwen4exp_moe_forward.o \
    tests/test_qwen4exp_gdn_forward.o tests/test_qwen_vision_model.o tests/test_qwen4exp_verify.o \
    tests/test_qwen4exp_draft.o: %.o: %.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -Wno-unused-function -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_qwen4exp_ple_forward.o: tests/test_qwen4exp_ple_forward.c ds4.c ds4.h ds4_gpu.h ds4_ple.h cuda/qwen38_ple.h
	$(CC) $(CFLAGS) -Wno-unused-function -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_qwen4exp_qsa.o: tests/test_qwen4exp_qsa.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_qwen4exp_qsa_forward.o: tests/test_qwen4exp_qsa_forward.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -Wno-unused-function -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_solar_forward.o: tests/test_solar_forward.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_solar_session.o tests/test_qwen4exp_batch.o tests/test_glm53_session.o: %.o: %.c ds4.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

rax.o: rax.c rax.h rax_malloc.h
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ rax.c

linenoise.o: linenoise.c linenoise.h
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ linenoise.c

ds4_cpu.o: ds4.c $(IQUEST_NATIVE_INCS) $(GEMMA4_NATIVE_INCS) ds4_naive_bind.inc ds4_naive_plan.h ds4_mimo2_bind.inc ds4_mimo2_plan.h ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h ds4_distributed.h ds4_gpu.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU $(DEPFLAGS) -c -o $@ ds4.c

# Native checkpoint changes must reach incremental production/test builds.
ds4.o ds4_cuda_test_hooks.o: ds4_ds41_kvreuse.inc

ds4.o ds4_cpu.o ds4_cuda_test_hooks.o: native/bridge/ds4_host_load.h native/bridge/ds4_named_map.inc
ds4.o ds4_cpu.o ds4_cuda_test_hooks.o: ds4_snapshot.inc

tests/test_snapshot_backing: tests/test_snapshot_backing.c ds4_snapshot.inc ds4.h
	$(CC) $(CFLAGS) -Werror -o $@ $<

.PHONY: test-snapshot-backing
test-snapshot-backing: tests/test_snapshot_backing
	./tests/test_snapshot_backing

ds4_cli_cpu.o: ds4_cli.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h ds4_distributed.h linenoise.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU $(DEPFLAGS) -c -o $@ ds4_cli.c

ds4_server_cpu.o: ds4_server.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h ds4_distributed.h ds4_kvstore.h rax.h Makefile VERSION
	$(CC) $(CFLAGS) -DDS4_NO_GPU -DDS4_BUILD_VERSION='"$(DS4_BUILD_VERSION)"' $(DEPFLAGS) -c -o $@ ds4_server.c

ds4_bench_cpu.o: ds4_bench.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU $(DEPFLAGS) -c -o $@ ds4_bench.c

ds4_eval_cpu.o: ds4_eval.c ds4.h ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU $(DEPFLAGS) -c -o $@ ds4_eval.c

ds4_metal.o: ds4_metal.m ds4_gpu.h ds4_naive_stub.inc ds4_iquest_stub.inc $(METAL_SRCS)
	$(CC) $(OBJCFLAGS) $(DEPFLAGS) -c -o $@ ds4_metal.m

# -lineinfo adds 41 MB of PTX text and line tables to this TU's cubin (61
# MB, 20 MB without; identical SASS); loading it costs 143 MiB of host
# memory against 62. CUDA_LINEINFO=-lineinfo restores it for profiling.
CUDA_LINEINFO ?=
ds4_cuda.o ds4_cuda_range_test.o: ds4_cuda.cu ds4_gemma4_gpu.cuh ds4_gemma4_hvq.cuh ds4_gemma4_map.inc ds4_gemma4.h ds4_gemma4_knobs.h ds4_gemma4_vq.h ds4_gemma4_plan.h cuda/gemma4_primitives.cuh cuda/gemma4_head.cuh cuda/gemma4_router.cuh cuda/gemma4_attn.cuh cuda/gemma4_attn_fp8.cuh cuda/gemma4_attn_fast.cuh cuda/gemma4_attn_tile.cuh cuda/gemma4_attn_mma.cuh cuda/gemma4_attn_split.cuh cuda/gemma4_attn_split_mma.cuh cuda/gemma_vq_decode.cuh cuda/gemma_vq_prefill.cuh cuda/gemma4_moe_fused.cuh cuda/gemma4_moe_persist.cuh cuda/gemma4_q4_decode.cuh cuda/gemma4_q8_down.cuh cuda/gemma4_q8_down_kernel.cuh cuda/gemma4_cpu_moe.cuh ds4_gemma4_ref.h ds4_iquest_gpu.cuh ds4_iquest_ref.h cuda/iquest_primitives.cuh cuda/iquest_prefill.cuh cuda/iquest_decode.cuh cuda/iquest_router.cuh ds4_gpu.h ds4_qwen35_gpu.cuh cuda/qwen35_primitives.cuh cuda/qwen35_attn_gdn.cuh ds4_mimo2_gpu.cuh cuda/mimo2_primitives.cuh cuda/mimo2_prefill.cuh cuda/mimo2_media.cuh cuda/mimo2_dflash_attn.cuh cuda/mimo2_dflash_host.h ds4_glm53_vision_gpu.cuh ds4_inkling_gpu.cuh ds4_step37_gpu.cuh cuda/step37_primitives.cuh ds4_step37_vision_gpu.cuh cuda/step37_vision.cuh ds4_ling3vl_gpu.cuh cuda/ling3vl_primitives.cuh ds4_mem_census.h ds4_model_catalog.h ds4_mem_gov.h ds4_iq2_tables_cuda.inc cuda/mmq/ds4_repack.h cuda/mmq/ds4_mmq.h ds4_naive_gpu.cuh cuda/naive_primitives.cuh cuda/naive_sparse_tile.cuh cuda/naive_draft.cuh ds4_naive_plan.h ds4_ds41_gpu.cuh ds41_vq_fmt.h cuda/ds41_primitives.cuh cuda/ds41_vq_row.cuh cuda/ds41_vq_probe.cuh cuda/ds41_vq_decode.cuh cuda/ds41_vq_group.cuh cuda/ds41_vq_persist.cuh cuda/ds41_vq_launch.cuh cuda/ds41_vq_prefill.cuh cuda/ds41_vq_prefill_fused.cuh cuda/ds41_vq_prefill_mma.cuh cuda/ds41_vq_prefill_fp8.cuh cuda/ds41_fp8blk.cuh cuda/ds41_engram.cuh cuda/ds41_q4k.cuh cuda/ds41_dense.cuh cuda/ds41_hc.cuh cuda/ds41_attn.cuh cuda/ds41_attn_mma.cuh cuda/ds41_indexer.cuh cuda/ds41_indexer_mma.cuh cuda/ds41_router.cuh cuda/ds41_draft.cuh cuda/ds41_graph.cuh cuda/ds41_sample.cuh cuda/ds41_vision.cuh ds41_kvfmt.h
	$(NVCC) $(filter-out -lineinfo,$(NVCCFLAGS)) $(CUDA_LINEINFO) $(if $(filter ds4_cuda_range_test.o,$@),-DDS4_TEST_HOOKS) $(DEPFLAGS) -c -o $@ ds4_cuda.cu

# Vendored mmq pieces. ds4_mmq.cu transitively pulls in mmq.cuh which has
# heavy template instantiation - compile in its own TU and link in.
cuda/mmq/ds4_ggml_stubs.o: cuda/mmq/ds4_ggml_stubs.cu cuda/mmq/ds4_ggml_stubs.h cuda/mmq/common.cuh
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

# -lineinfo adds 118 MB of PTX text and line tables to this TU's cubin
# (159 MB, 41 MB without; identical SASS). The driver keeps about four
# copies in host memory once the first MMQ kernel loads: 0.6 GiB of the
# first request. MMQ_LINEINFO=-lineinfo restores it for profiling.
MMQ_LINEINFO ?=
cuda/mmq/ds4_mmq.o: cuda/mmq/ds4_mmq.cu cuda/mmq/ds4_mmq.h cuda/mmq/ds4_mmq_d2r.cuh cuda/mmq/ds4_mmq_pipe.cuh cuda/mmq/mmq.cuh cuda/mmq/common.cuh cuda/mmq/quantize.cuh cuda/mmq/mmid.cuh cuda/mmq/mmvq.cuh cuda/mmq/vecdotq.cuh cuda/mmq/mma.cuh cuda/mmq/ds4_mimo2_swiglu.cuh cuda/mmq/ds4_glm_q2.h cuda/mmq/ds4_glm_shared.cuh
	$(NVCC) $(filter-out -lineinfo,$(NVCCFLAGS)) $(MMQ_LINEINFO) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

cuda/mmq/ds4_mmq_d2r.o: cuda/mmq/ds4_mmq_d2r.cu cuda/mmq/ds4_mmq_d2r.cuh cuda/mmq/mmq.cuh cuda/mmq/common.cuh cuda/mmq/vecdotq.cuh cuda/mmq/mma.cuh
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

cuda/mmq/quantize.o: cuda/mmq/quantize.cu cuda/mmq/quantize.cuh cuda/mmq/common.cuh cuda/mmq/mmq.cuh
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

cuda/mmq/mmid.o: cuda/mmq/mmid.cu cuda/mmq/mmid.cuh cuda/mmq/common.cuh
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

cuda/mmq/mmvq.o: cuda/mmq/mmvq.cu cuda/mmq/mmvq.cuh cuda/mmq/inkling_mmvq.cuh cuda/mmq/inkling_shared_tile.cuh cuda/mmq/inkling_q4.cuh cuda/mmq/inkling_q3.cuh cuda/mmq/common.cuh cuda/mmq/quantize.cuh cuda/mmq/vecdotq.cuh cuda/mmq/unary.cuh
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

# Shared aligned-artifact layout library: compiled into the engine (via
# MMQ_OBJS) and linked into ds4_weight_server so both producers build
# bit-identical repack artifacts.
cuda/mmq/ds4_repack.o: cuda/mmq/ds4_repack.cu cuda/mmq/ds4_repack.h cuda/flash_dense.cuh
	$(NVCC) $(NVCCFLAGS) $(DEPFLAGS) -c -o $@ $<

cuda/mmq/ds4_fattn.o: cuda/mmq/ds4_fattn.cu cuda/mmq/common.cuh cuda/mmq/mma.cuh cuda/mmq/ds4_mmq.h cuda/mmq/inkling_attention.cuh
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

tests/test_repack_premapped: tests/test_repack_premapped.cu cuda/mmq/ds4_repack.o
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-repack-premapped: tests/test_repack_premapped
	./tests/test_repack_premapped

tests/cuda_long_context_smoke tests/cuda_tokentile_ldmatrix tests/test_solar_kda \
    tests/test_solar_kda_prefill tests/test_solar_kda_chunk tests/test_solar_gates tests/test_solar_kv \
    tests/test_solar_fattn tests/test_mmid_fast tests/test_model_family_kernels \
    tests/test_ling3vl_matmul tests/test_ling3vl_q5pair tests/test_ling3vl_moefuse \
    tests/test_inkling_kernels tests/test_inkling_moe tests/test_inkling_attn_prep \
    tests/test_inkling_attention tests/test_inkling_norm tests/test_inkling_linear \
    tests/test_inkling_q8_batch tests/test_inkling_media tests/test_qwen4exp_primitives \
    tests/test_qwen_vision_rope tests/test_qwen_vision_norm tests/test_qwen_vision_attention \
    tests/test_qwen4exp_ple_compute tests/test_qwen4exp_moe tests/test_qwen4exp_gdn \
    tests/test_qwen4exp_qsa tests/test_glm53_mixed tests/test_glm_vq_cache tests/test_glm_vq_q4 \
    tests/test_glm_vq_kv tests/test_glm_vq_sparse tests/test_glm_vq_owner tests/test_glm53_compact \
    tests/test_glm53_weight tests/test_glm53_dsa tests/test_k2_lifecycle tests/test_glm53_session \
    tests/test_glm53_long tests/test_glm53_mtp_actual tests/test_glm53_mtp_long \
    tests/bench_glm53_stream: %: %.o $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-cuda-tokentile-ldmatrix: tests/cuda_tokentile_ldmatrix
	./tests/cuda_tokentile_ldmatrix 0
	./tests/cuda_tokentile_ldmatrix 1
	./tests/cuda_tokentile_ldmatrix 2

test-solar-kda: tests/test_solar_kda
	./tests/test_solar_kda

test-solar-kda-prefill: tests/test_solar_kda_prefill
	./tests/test_solar_kda_prefill

test-solar-kda-chunk: tests/test_solar_kda_chunk
	./tests/test_solar_kda_chunk

test-solar-gates: tests/test_solar_gates
	./tests/test_solar_gates

test-solar-kv: tests/test_solar_kv
	./tests/test_solar_kv

.PHONY: test-solar-fattn

test-solar-fattn: tests/test_solar_fattn
	./tests/test_solar_fattn

cuda/mmq/test/test_mmq_parity.o: cuda/mmq/test/test_mmq_parity.cu cuda/mmq/ds4_mmq.h
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

tests/test_mmq_parity: cuda/mmq/test/test_mmq_parity.o $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-mmq-parity: tests/test_mmq_parity
	./tests/test_mmq_parity

# Model-free registry coverage uses the native helper through test-only hooks.
tests/test_model_range: tests/test_model_range.cu ds4_cuda_range_test.o $(filter-out ds4_cuda.o,$(DS4_CUDA_CORE_OBJS))
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $^ $(CUDA_LDLIBS)

.PHONY: test-model-range test-model-registration test-vq-source-release test-family-cont-spec-finish \
	test-mimo2-sync-keep test-inkling2-sync-keep test-inkling2-banks test-inkling2-vit-attn test-inkling2-res test-inkling2-attn test-inkling2-projections
test-model-range: tests/test_model_range
	./tests/test_model_range

test-model-registration:
	python3 tests/model_registration_gate.py

test-vq-source-release:
	python3 tests/vq_source_release_gate.py

test-family-cont-spec-finish:
	python3 tests/test_family_cont_spec_finish.py

test-mimo2-sync-keep:
	python3 tests/test_mimo2_sync_keep.py

test-inkling2-sync-keep:
	python3 tests/test_inkling2_sync_keep.py

test-inkling2-banks:
	python3 tests/test_inkling2_banks.py

test-inkling2-projections:
	python3 tests/test_inkling2_projections.py

# The ViT flash attention against an F64 softmax (needs a GPU).
tests/test_inkling2_vit_attn: tests/test_inkling2_vit_attn.cu cuda/inkling2_vit_attn.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< -lcudart

test-inkling2-vit-attn: tests/test_inkling2_vit_attn
	./tests/test_inkling2_vit_attn

tests/test_inkling2_res: tests/test_inkling2_res.cu cuda/inkling2_res.cuh ds4_inkling2.h ds4_glmvq.h cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< -lcudart

test-inkling2-res: tests/test_inkling2_res
	./tests/test_inkling2_res

tests/test_inkling2_attn: tests/test_inkling2_attn.cu cuda/inkling2_attn.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< -lcudart

test-inkling2-attn: tests/test_inkling2_attn
	./tests/test_inkling2_attn

# CI. The workflow runs exactly the four ci-* targets, one parallel job each.
# CI holds only checks that cover every family; a new check joins a group
# here, never a workflow step:
#   ci-lint        formatting, Clippy and type checks (native host included)
#   ci-rust        serialized Rust workspace tests
#   ci-parity      C oracle <-> Rust host parity, one make run (no repeats)
#   ci-model-free  shared native gates that need no model
# A check of one family's own code is that family's gate-<family> target,
# run when the family changes; no family has a CI job of its own.
CI_PARITY := test-kv-parity test-dist-parity test-server-parity \
	test-catalog-parity test-tokenizer-parity test-session-parity
CI_MODEL_FREE := test-model-registration test-vq-source-release \
	test-family-cont-spec-finish test-ling33-kv test-payload-file

.PHONY: ci ci-lint ci-rust ci-parity ci-model-free test-iquest-model-free \
	gate-ds41 gate-iquest gate-qwen gate-glm53 gate-mimo2 gate-gemma4 gate-inkling2
ci: ci-lint ci-rust ci-parity ci-model-free

gate-ds41: test-ds41-bridge-lifetime test-ds41-kv-import test-ds41-moe-fork \
	test-ds41-gr-forward test-ds41-boundary test-ds41-history test-ds41-trace \
	test-ds41-kv-rows test-ds41-rollback test-ds41-vision-gate
gate-iquest: test-iquest-model-free
gate-qwen: test-ple-formats pq2-0-test test-qwen35-ref test-vit-image
gate-glm53: test-glm53-fit test-vit-image
gate-mimo2: test-mimo2-sync-keep
gate-inkling2: test-inkling2-sync-keep test-inkling2-banks test-inkling2-res test-inkling2-attn test-inkling2-projections
gate-gemma4: test-gemma4-ring test-gemma4-memory test-gemma4-mtp-control test-gemma4-recipe test-gemma4-drafter-knob test-gemma4-q8-down test-gemma4-head-rows test-gemma4-moe-persist test-gemma4-q4-decode test-gemma4-primitives
	python3 tests/test_gemma4_mix.py

.PHONY: gate-xing41
gate-xing41: tests/test_xing41_cuda tests/test_xing41_payload
	./tests/test_xing41_payload
	./tests/test_xing41_cuda .
	cargo test -p ds4-core --lib xing41_vq::
	cargo test -p ds4-server --test grouped_output xing41

.PHONY: gate-nemochonk
gate-nemochonk: tests/test_nemochonk_cuda tests/test_glm_vq_q4f8
	./tests/test_glm_vq_q4f8
	./tests/test_nemochonk_cuda
	cargo test -p ds4-core --lib nemo -- --test-threads=1
	cargo test -p ds4-server --lib nemo -- --test-threads=1
	cargo test -p ds4-server --test nemochonk_output

# GLM-5.4: expert tiles, decode attention and rope axes against plain
# evaluations, then the host's binding, prompt and image rows.
.PHONY: gate-glm54
gate-glm54: tests/test_glm54_cuda test-flash-hvq
	./tests/test_glm54_cuda
	cargo test -p ds4-core --lib glm54

.PHONY: gate-ernie55
gate-ernie55: tests/test_ernie55_routes tests/test_ernie55_group tests/test_ernie55_attention
	./tests/test_ernie55_routes
	./tests/test_ernie55_group
	./tests/test_ernie55_attention
	cargo test -p ds4-core --lib ernie
	cargo test -p ds4-server --lib ernie
	cargo test -p ds4-server --test parse ernie
	cargo test -p ds4-server --test grouped_output ernie

# Ling-3.3: sparse attention, drafter, tower and residual passes against plain
# evaluations, then the host's release, media, prompt and draft policy.
.PHONY: gate-ling33
gate-ling33: test-ling33-kv test-ling33-csa test-ling33-draft test-ling32-vit tests/test_ling31_residual tests/test_glm_vq_q4f8 tests/test_glm_vq_verify
	./tests/test_ling31_residual
	./tests/test_glm_vq_q4f8
	./tests/test_glm_vq_verify
	cargo test -p ds4-core --lib ling3

# INTELLECT-4: expert kernels against F32, then the host's vocabulary,
# prompt, tensor type and output protocol.
.PHONY: gate-intellect4
gate-intellect4: test-flash-hvq test-flash-attn test-flash-index test-flash-out test-flash-dense test-flash-hc test-v4-rewind
	cargo test -p ds4-core --lib intellect4
	cargo test -p ds4-core --lib gve8
	cargo test -p ds4-server --lib intellect4
	cargo test -p ds4-server --test intellect4_output

# Agnes-3.1-Pro: the HSS4 version 3 experts against FP64, the release reader
# and the host's prompt bytes and ids.
.PHONY: gate-agnes
gate-agnes: tests/test_agnes_cuda
	./tests/test_agnes_cuda
	cargo test -p ds4-core --lib agnes

.PHONY: gate-hy4
gate-hy4: tests/test_hy4_cuda
	./tests/test_hy4_cuda
	cargo test -p ds4-core --lib hy4
	cargo test -p ds4-server --test grouped_output

# K2-Horizon hVQ: attention kernels against FP64, the warp-specialized
# experts at K2's shape, and the host's release, layout and quote checks.
.PHONY: gate-k2h
gate-k2h: test-k2h-attn test-minimax-mma8w
	cargo test -p ds4-core --lib k2h
	cargo test -p ds4-core --test k2h_vq

.PHONY: test-gemma4-recipe
test-gemma4-recipe:
	cargo test -p ds4-core --lib gemma4_vq

tests/gemma4_drafter_knob: tests/gemma4_drafter_knob.c ds4_gemma4_knobs.h
	$(CC) $(CFLAGS) -I. -o $@ $<

.PHONY: test-gemma4-drafter-knob
test-gemma4-drafter-knob: tests/gemma4_drafter_knob
	./tests/gemma4_drafter_knob

tests/gemma4_q8_down_gate: tests/gemma4_q8_down_gate.cu cuda/gemma4_q8_down_kernel.cuh
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-gemma4-q8-down
test-gemma4-q8-down: tests/gemma4_q8_down_gate
	./tests/gemma4_q8_down_gate

.PHONY: test-gemma4-memory
test-gemma4-memory:
	python3 tests/test_gemma4_memory.py

.PHONY: test-gemma4-mtp-control
test-gemma4-mtp-control:
	python3 tests/test_gemma4_mtp_control.py

ci-lint:
	cargo fmt --all -- --check
	cargo clippy --workspace --all-targets --locked
	cargo check --workspace --all-targets --locked
	cargo check -p ds4-server --lib --bin ds4-server-rs --features native --locked

# Workspace tests compare against the oracles; built ones only, no parity run.
CI_ORACLES := tests/parity/admit_c_oracle \
	tests/parity/bind_c_oracle tests/parity/bind_lookup_c_oracle \
	tests/parity/bridge_null_oracle tests/parity/catalog_c_oracle \
	tests/parity/cont_c_oracle tests/parity/dist_c_oracle \
	tests/parity/dsml_c_oracle tests/parity/kv_c_oracle \
	tests/parity/layout_c_oracle tests/parity/load_c_oracle \
	tests/parity/memgov_c_oracle tests/parity/parse_c_oracle \
	tests/parity/payload_c_oracle tests/parity/render_c_oracle \
	tests/parity/retry_c_oracle tests/parity/route_c_oracle \
	tests/parity/server_c_oracle tests/parity/session_c_oracle \
	tests/parity/shape_c_oracle tests/parity/stream_c_oracle \
	tests/parity/tensor_c_oracle tests/parity/tokenizer_c_oracle \
	tests/parity/tool_stream_c_oracle tests/parity/validate_c_oracle \
	tests/parity/vocab_c_oracle

ci-rust: $(CI_ORACLES)
	cargo test --workspace --locked -- --test-threads=1

ci-parity: $(CI_PARITY)

ci-model-free: $(CI_MODEL_FREE)

test-iquest-model-free:
	cargo test -p ds4-cli --example iquest_perf_verify --features native --locked
	python3 tests/test_iquest_weight_policy.py
	python3 tests/test_iquest_prefix_compare.py
	python3 tests/test_iquest_http_live.py

# Prism Bonsai (qwen35) PQ2_0 and fold parity on CUDA.  The oracle is ds4.c's
# own reference code, reached through the DS4_TEST_HOOKS entry points, so the
# test links ds4.c built with that switch instead of the normal object.
ds4_cuda_test_hooks.o: ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_TEST_HOOKS -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ ds4.c

tests/test_qwen35_cuda: tests/test_qwen35_cuda.cu ds4_cuda_test_hooks.o $(filter-out ds4.o,$(DS4_CUDA_CORE_OBJS))
	$(NVCC) $(NVCCFLAGS) -std=c++17 -DDS4_TEST_HOOKS -I. $(MMQ_INCLUDES) -o $@ $^ $(CUDA_LDLIBS)

.PHONY: test-qwen35-cuda
test-qwen35-cuda: tests/test_qwen35_cuda
	./tests/test_qwen35_cuda

# DeepSeek V4.1 (ds41) VQ expert decode gate: the device row probe against an
# independent host oracle, bit-exact (v3 fixtures carry their own ref.f32; v2
# is checked against ds4vq_dequant_f32 inside the test). Fixtures and the
# generator live in tests/fixtures/ds41/vq.
tests/test_ds41_vq: tests/test_ds41_vq.cu ds4_gpu.h ds41_vq_fmt.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_vq.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-vq
test-ds41-vq: tests/test_ds41_vq
	./tests/test_ds41_vq tests/fixtures/ds41/vq/v3_13b.blob tests/fixtures/ds41/vq/v3_13b.probes.txt tests/fixtures/ds41/vq/v3_13b.ref.f32
	./tests/test_ds41_vq tests/fixtures/ds41/vq/v3_12b.blob tests/fixtures/ds41/vq/v3_12b.probes.txt tests/fixtures/ds41/vq/v3_12b.ref.f32
	./tests/test_ds41_vq tests/fixtures/ds41/vq/v2_12b.blob tests/fixtures/ds41/vq/v2_12b.probes.txt
	./tests/test_ds41_vq tests/fixtures/ds41/vq/v2_11b.blob tests/fixtures/ds41/vq/v2_11b.probes.txt

# V4.1 device sampling gate (the engine's tests/cuda_sample_selftest.c): the
# kernel's marginal distributions (full / point-mass / distribution draft),
# the accept rates and one launch's determinism.  Device only, no fixtures.
tests/test_ds41_sample: tests/test_ds41_sample.cu ds4_gpu.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_sample.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-sample
test-ds41-sample: tests/test_ds41_sample
	./tests/test_ds41_sample

# V4.1 tool-syntax greedy pick gate (the engine's t_units.c
# units_test_sample_pick_greedy_hook): model-free CPU vectors driven through
# the DS4_TEST_HOOKS entry in ds4.c (the port's v41 state is private to that
# TU), so this links ds4.c built with that switch.
tests/test_ds41_pick: tests/test_ds41_pick.cu ds41_forward.h ds4_cuda_test_hooks.o $(filter-out ds4.o,$(DS4_CUDA_CORE_OBJS))
	$(NVCC) $(NVCCFLAGS) -std=c++17 -DDS4_TEST_HOOKS -I. $(MMQ_INCLUDES) -o $@ tests/test_ds41_pick.cu ds4_cuda_test_hooks.o $(filter-out ds4.o,$(DS4_CUDA_CORE_OBJS)) $(CUDA_LDLIBS)

.PHONY: test-ds41-pick
test-ds41-pick: tests/test_ds41_pick
	./tests/test_ds41_pick

# DeepSeek V4.1 (ds41) routed-MoE gate: the tensor-level entry (host blob
# header read, range-resolved device pointer, the fused VQ worker) against the
# Rust emulation (crates/ds4-core/examples/ds41_moe_ref.rs). onehot cases
# bit-exact, random cases within the recorded tolerance. The reference is
# checked in; regenerate with:
#   python3 tests/fixtures/ds41/vq/gen_moe.py
#   cargo run -p ds4-core --release --example ds41_moe_ref -- \
#     tests/fixtures/ds41/vq/moe.blob tests/fixtures/ds41/vq/moe.cases.txt \
#     tests/fixtures/ds41/vq/moe.ref.f32
tests/test_ds41_moe: tests/test_ds41_moe.cu ds4_gpu.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_moe.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-moe
test-ds41-moe: tests/test_ds41_moe
	./tests/test_ds41_moe tests/fixtures/ds41/vq/moe.blob tests/fixtures/ds41/vq/moe.cases.txt tests/fixtures/ds41/vq/moe.ref.f32

# DeepSeek V4.1 (ds41) indexer score gate (model-free): the tensor-core kernel
# a prefill block takes against the scalar kernel, row by row.
tests/test_ds41_indexer: tests/test_ds41_indexer.cu ds4_gpu.h ds41_kvfmt.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_indexer.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-indexer
test-ds41-indexer: tests/test_ds41_indexer
	./tests/test_ds41_indexer

# The q4_K prefill projections: glmvq_q4p by default, cuBLAS under the switch.
tests/test_ds41_q4p: tests/test_ds41_q4p.cu ds4_gpu.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_q4p.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-q4p
test-ds41-q4p: tests/test_ds41_q4p
	./tests/test_ds41_q4p
	DS4_DS41_Q4P=0 ./tests/test_ds41_q4p

# DeepSeek V4.1 (ds41) fp8_32x32 gate: the tower/engram-wkv entries
# (plain, round-out, grouped) against the Rust emulation
# (crates/ds4-core/examples/ds41_fp8_ref.rs). onehot cases bit-exact, dense
# cases within the recorded tolerance. The reference is checked in; regenerate
# with:
#   python3 tests/fixtures/ds41/fp8/gen_fp8.py
#   cargo run -p ds4-core --release --example ds41_fp8_ref -- \
#     tests/fixtures/ds41/fp8/fp8.img tests/fixtures/ds41/fp8/fp8.cases.txt \
#     tests/fixtures/ds41/fp8/fp8.ref.f32
tests/test_ds41_fp8: tests/test_ds41_fp8.cu ds4_gpu.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_fp8.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-fp8
test-ds41-fp8: tests/test_ds41_fp8
	./tests/test_ds41_fp8 tests/fixtures/ds41/fp8/fp8.img tests/fixtures/ds41/fp8/fp8.cases.txt tests/fixtures/ds41/fp8/fp8.ref.f32

# DeepSeek V4.1 (ds41) engram gate: the gate kernel and the row dequant
# against the Rust emulation (crates/ds4-core/examples/ds41_engram_ref.rs),
# plus the read path's device primitives (pinned alloc, zero-copy upload,
# spin-flag wait). The reference is checked in; regenerate with:
#   python3 tests/fixtures/ds41/engram/gen_engram.py
#   cargo run -p ds4-core --release --example ds41_engram_ref -- \
#     tests/fixtures/ds41/engram/engram.img tests/fixtures/ds41/engram/engram.cases.txt \
#     tests/fixtures/ds41/engram/engram.ref.f32 tests/fixtures/ds41/engram/rows.bin \
#     tests/fixtures/ds41/engram/rows.ref.f32
tests/test_ds41_engram: tests/test_ds41_engram.cu ds4_gpu.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_engram.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-engram
test-ds41-engram: tests/test_ds41_engram
	./tests/test_ds41_engram tests/fixtures/ds41/engram/engram.img tests/fixtures/ds41/engram/engram.cases.txt tests/fixtures/ds41/engram/engram.ref.f32 tests/fixtures/ds41/engram/rows.bin tests/fixtures/ds41/engram/rows.ref.f32

# DeepSeek V4.1 (ds41) forward trace gate (P4-4): the port's score entry
# against a golden set captured by tests/capture_ds41_golden.sh on the Spark.
# Match the golden's bare or --zchain variant in the harness. Artifact- and
# Spark-only, so the runner takes the paths from the environment:
#   make test-ds41-forward MODEL=<gguf> GOLDEN=<golden dir> \
#        [ENGRAM_DIR=<shard dir>] [NAMES="p1 p2 p3 p5"]
tests/test_ds41_forward: tests/test_ds41_forward.cu ds4_gpu.h ds41_forward.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_forward.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-forward
test-ds41-forward: tests/test_ds41_forward
	@if [ -z "$(MODEL)" ] || [ -z "$(GOLDEN)" ]; then \
	  echo "usage: make test-ds41-forward MODEL=<gguf> GOLDEN=<golden dir> [ENGRAM_DIR=<dir>] [ZCHAIN=<dir>] [NAMES=\"p1 p2 p3 p5\"] [OUT=/tmp/p44]"; \
	else \
	  ./tests/test_ds41_forward "$(MODEL)" "$(GOLDEN)" "$${OUT:-/tmp/p44}" \
	    $${ENGRAM_DIR:+--engram-dir "$(ENGRAM_DIR)"} $${ZCHAIN:+--zchain "$(ZCHAIN)"} $(NAMES); \
	fi

# DeepSeek V4.1 (ds41) greedy-generate gate (unit E): the port's generate
# entry against the engine's own --emit-trace captures, in both modes
# (non-spec and spec with the [dspark] trace diff), with the independent row
# reference over the full prompt+emitted sequence (--rows-ref, the score dump
# over those exact ids; the pin is NPRED=56 with the 8-token prompt so every
# emitted position has a reference).  The runner also runs the two required
# failing negative controls (see tests/ds41_generate_gate.sh).
# Artifact- and Spark-only, so the runner takes the paths from the environment:
#   make test-ds41-generate MODEL=<gguf> IDS=<ids file> ENGLOG=<engine log> \
#        ENGRAM_DIR=<shard dir> ROWS_REF=<score dump prefix> \
#        [ENGLOG_SPEC=<engine --dspark-verify log>] [VK=5] [NPRED=56]
tests/test_ds41_generate: tests/test_ds41_generate.cu ds4_gpu.h ds41_forward.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ds41_generate.cu $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-ds41-generate
test-ds41-generate: tests/test_ds41_generate
	@if [ -z "$(MODEL)" ] || [ -z "$(IDS)" ] || [ -z "$(ENGLOG)" ] || [ -z "$(ENGRAM_DIR)" ] || [ -z "$(ROWS_REF)" ]; then \
	  echo "usage: make test-ds41-generate MODEL=<gguf> IDS=<ids file> ENGLOG=<engine --emit-trace log> ENGRAM_DIR=<shard dir> ROWS_REF=<score dump prefix> [ENGLOG_SPEC=<engine --dspark-verify log>] [VK=5] [NPRED=56]"; \
	else \
	  sh tests/ds41_generate_gate.sh ./tests/test_ds41_generate "$(MODEL)" "$(IDS)" "$(ENGLOG)" "$${NPRED:-56}" "$(ENGRAM_DIR)" "$(ROWS_REF)" "$(ENGLOG_SPEC)" "$${VK:-5}"; \
	fi

# Long-run decode-graph gate (E3 phase 2): a run long enough to cross the
# 1024-position bucket (the n=1 and verify-batch graphs must re-capture and
# replay on both sides) and to open the draft graphs (pos0 >= the 128 window).
# Needs the two engine goldens; the capture commands are in the script header:
#   make test-ds41-graph MODEL=<gguf> IDS=<ids file> \
#        ENGLOG=<engine --no-dspark log> ENGLOG_SPEC=<engine --dspark-verify log> \
#        ENGRAM_DIR=<shard dir> [VK=5] [NPRED=1100]
.PHONY: test-ds41-graph
test-ds41-graph: tests/test_ds41_generate
	@if [ -z "$(MODEL)" ] || [ -z "$(IDS)" ] || [ -z "$(ENGLOG)" ] || [ -z "$(ENGLOG_SPEC)" ] || [ -z "$(ENGRAM_DIR)" ]; then \
	  echo "usage: make test-ds41-graph MODEL=<gguf> IDS=<ids file> ENGLOG=<engine --no-dspark log> ENGLOG_SPEC=<engine --dspark-verify log> ENGRAM_DIR=<shard dir> [VK=5] [NPRED=1100]"; \
	else \
	  sh tests/ds41_graph_gate.sh ./tests/test_ds41_generate "$(MODEL)" "$(IDS)" "$(ENGLOG)" "$(ENGLOG_SPEC)" "$${NPRED:-1100}" "$(ENGRAM_DIR)" "$${VK:-5}"; \
	fi

# DeepSeek V4.1 (ds41) Rust serving gate (unit F, P5.4): the Rust host
# (./ds4, the --gen-ids route) against the engine's own --emit-trace captures,
# in four modes (default, --no-graph, --no-dspark, --dspark-verify <k>) with
# the [emit] position+id instrument as the comparison, plus the two required
# failing negative controls (see tests/ds41_serving_gate.sh).
# Artifact- and Spark-only, so the runner takes the paths from the environment:
#   make test-ds41-serving MODEL=<gguf> IDS=<ids file> ENGLOG=<engine log> \
#        ENGRAM_DIR=<shard dir> [ENGLOG_SPEC=<engine --dspark-verify log>] \
#        [VK=5] [NPRED=56]
.PHONY: test-ds41-serving
test-ds41-serving: ds4
	@if [ -z "$(MODEL)" ] || [ -z "$(IDS)" ] || [ -z "$(ENGLOG)" ] || [ -z "$(ENGRAM_DIR)" ]; then \
	  echo "usage: make test-ds41-serving MODEL=<gguf> IDS=<ids file> ENGLOG=<engine --emit-trace log> ENGRAM_DIR=<shard dir> [ENGLOG_SPEC=<engine --dspark-verify log>] [VK=5] [NPRED=56]"; \
	else \
	  sh tests/ds41_serving_gate.sh ./ds4 "$(MODEL)" "$(IDS)" "$(ENGLOG)" "$${NPRED:-56}" "$(ENGRAM_DIR)" "$(ENGLOG_SPEC)" "$${VK:-5}"; \
	fi

# DeepSeek V4.1 (ds41) HTTP serving gate (unit F, P5.5): boots ds4-server on
# the artifact and drives the push route over HTTP (non-stream + stream),
# proving the served ids equal the CLI's on the same prompt text; plus the
# boot refusals (--ctx, --mtp-draft).  Artifact- and Spark-only:
#   make test-ds41-serving-http MODEL=<gguf> ENGRAM_DIR=<shard dir> \
#        [PORT=8477] [PROMPT="The capital of France is"] [NPRED=16]
.PHONY: test-ds41-serving-http
test-ds41-serving-http: ds4 ds4-server
	@if [ -z "$(MODEL)" ] || [ -z "$(ENGRAM_DIR)" ]; then \
	  echo "usage: make test-ds41-serving-http MODEL=<gguf> ENGRAM_DIR=<shard dir> [PORT=8477] [PROMPT=\"The capital of France is\"] [NPRED=16]"; \
	else \
	  sh tests/ds41_serving_http_gate.sh ./ds4-server ./ds4 "$(MODEL)" "$(ENGRAM_DIR)" "$${PORT:-8477}" "$${PROMPT:-The capital of France is}" "$${NPRED:-16}"; \
	fi

# DeepSeek V4.1 (ds41) chat gate (unit G): the served chat prompt and its ids
# must equal the ENGINE's on the same chat+tools request.  The engine server
# --trace dumps the rendered prompt text and both id lists (server_trace.c:222);
# the port server --emit-trace prints the same ids ([ptok] + [emit]).
#   make test-ds41-chat ENG_SERVER=<engine ds4-server> MODEL=<gguf> \
#        ENGRAM_DIR=<shard dir> [ZCHAIN=<sidecar dir>] [PORT=8478]
.PHONY: test-ds41-chat
test-ds41-chat: ds4-server
	@if [ -z "$(ENG_SERVER)" ] || [ -z "$(MODEL)" ] || [ -z "$(ENGRAM_DIR)" ]; then \
	  echo "usage: make test-ds41-chat ENG_SERVER=<engine server> MODEL=<gguf> ENGRAM_DIR=<shard dir> [ZCHAIN=<sidecar dir>] [PORT=8478]"; \
	else \
	  sh tests/ds41_chat_gate.sh "$(ENG_SERVER)" ./ds4-server "$(MODEL)" "$(ENGRAM_DIR)" "$${PORT:-8478}" "$(ZCHAIN)"; \
	fi

# DeepSeek V4.1 (ds41) P2 long-prompt gate: the 835-token fixture as the
# big-block case (each engram layer's round is 835 rows, over the ring depth
# 512, so the fetch worker carries it) -- engine vs the port on P2 vs
# DS41_FEED_SYNC=1, plus the DS41_FEED_WAIT_WITHHOLD=1 refusal control.
#   make test-ds41-long ENG_SERVER=<engine ds4-server> MODEL=<gguf> \
#        ENGRAM_DIR=<shard dir> [ZCHAIN=<sidecar dir>] [PORT=8479]
.PHONY: test-ds41-long
test-ds41-long: ds4-server
	@if [ -z "$(ENG_SERVER)" ] || [ -z "$(MODEL)" ] || [ -z "$(ENGRAM_DIR)" ]; then \
	  echo "usage: make test-ds41-long ENG_SERVER=<engine server> MODEL=<gguf> ENGRAM_DIR=<shard dir> [ZCHAIN=<sidecar dir>] [PORT=8479]"; \
	else \
	  sh tests/ds41_long_gate.sh "$(ENG_SERVER)" ./ds4-server "$(MODEL)" "$(ENGRAM_DIR)" "$${PORT:-8479}" "$(ZCHAIN)"; \
	fi

# The Rust host (./ds4) is the default binary, and the one the server shares.
# It pins the shape and the tensor directory instead of parsing the GGUF, so its
# load-time configuration is not the C validator's: this gate pins the two
# pieces that do not come from the shape (the rotary table and the
# prism.hadamard fold) against the ids make bonsai-cuda-parity pins on the C
# host.  Both backends, because the fold feeds the reference too.
.PHONY: test-qwen35-rust-host
test-qwen35-rust-host: ds4 ds4-c
	@expect='11751 13 198 760 6511 314 9564 369'; \
	for backend in cuda cpu; do \
	  extra=""; [ $$backend = cuda ] && extra="DS4_CUDA_COPY_MODEL=1"; \
	  got=$$(env $$extra ./ds4 -m "$(DS4_BONSAI_MODEL)" --backend $$backend \
	         --token-ids 760,6511,314,9338,369 --predict 8 --temp 0 2>/dev/null | tail -1); \
	  case "$$got" in "$$expect"*) echo "qwen35 rust host parity ($$backend): PASS";; \
	    *) echo "qwen35 rust host parity ($$backend): FAIL"; \
	       echo "  expected: $$expect"; echo "  got:      $$got"; exit 1;; esac; \
	done

# The Bonsai session path, diffed against the in-process CPU reference on both
# backends.  The CUDA run needs the card (and DS4_CUDA_COPY_MODEL, see
# docs/models/BONSAI.md); the CPU run needs no card but pays the reference's ~3 s per
# forward, so it runs fewer steps and skips the long-prompt pass.
tests/test_qwen35_session.o: tests/test_qwen35_session.c ds4.h
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_TEST_HOOKS -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_qwen35_session: tests/test_qwen35_session.o ds4_cuda_test_hooks.o $(filter-out ds4.o,$(DS4_CUDA_CORE_OBJS))
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

.PHONY: test-qwen35-session test-qwen35-session-multichunk
test-qwen35-session: tests/test_qwen35_session
	DS4_CUDA_COPY_MODEL=1 DS4_TEST_MODEL="$(DS4_BONSAI_MODEL)" DS4_TEST_BACKEND=cuda DS4_TEST_STEPS="$${DS4_TEST_STEPS:-$(DS4_BONSAI_STEPS)}" ./tests/test_qwen35_session
	DS4_TEST_MODEL="$(DS4_BONSAI_MODEL)" DS4_TEST_BACKEND=cpu ./tests/test_qwen35_session

# The same scenarios with a two-token chunk, so the prefill crosses many chunk
# boundaries instead of handing the trunk one wide chunk.
test-qwen35-session-multichunk: tests/test_qwen35_session
	DS4_CUDA_COPY_MODEL=1 DS4_QWEN35_PREFILL_CHUNK=2 DS4_TEST_MODEL="$(DS4_BONSAI_MODEL)" DS4_TEST_BACKEND=cuda DS4_TEST_STEPS="$${DS4_TEST_STEPS:-$(DS4_BONSAI_STEPS)}" ./tests/test_qwen35_session

tests/test_mmid_fast.o: tests/test_mmid_fast.cu cuda/mmq/mmid.cuh
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

test-mmid-fast: tests/test_mmid_fast
	./tests/test_mmid_fast

test-model-family-kernels: tests/test_model_family_kernels
	./tests/test_model_family_kernels

tests/test_step37_vision_ops: tests/test_step37_vision_ops.cu cuda/step37_vision.cuh
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-step37-vision-ops
test-step37-vision-ops: tests/test_step37_vision_ops
	./tests/test_step37_vision_ops

tests/naive_state: tests/naive_state.c ds4.c $(NAIVE_NATIVE_INCS) $(IQUEST_NATIVE_INCS)
	$(CC) $(CFLAGS) -O0 -Wno-unused-function -ffunction-sections -fdata-sections -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

.PHONY: test-naive-state
test-naive-state: tests/naive_state
	./tests/naive_state

tests/naive_dense.o tests/naive_trial_live.o tests/naive_draft_graph.o: %.o: %.c ds4.c $(NAIVE_NATIVE_INCS) $(IQUEST_NATIVE_INCS)
	$(CC) $(CFLAGS) -O0 -Wno-unused-function -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/naive_dense tests/naive_graph tests/naive_banks tests/naive_trial tests/naive_trial_live \
    tests/test_inkling_forward tests/test_inkling_session tests/test_inkling_payload \
    tests/test_inkling_encoders tests/test_inkling_mtp tests/test_inkling_mtp_shared \
    tests/test_glm53_bounds: %: %.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -Xlinker --gc-sections -o $@ $^ $(CUDA_LDLIBS)

.PHONY: test-naive-dense
test-naive-dense: tests/naive_dense
	./tests/naive_dense

tests/naive_graph.o tests/naive_banks.o tests/naive_trial.o: %.o: %.c tests/naive_state_fixture.h ds4.c $(NAIVE_NATIVE_INCS) $(IQUEST_NATIVE_INCS)
	$(CC) $(CFLAGS) -O0 -Wno-unused-function -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

.PHONY: test-naive-trial
test-naive-trial: tests/naive_trial
	./tests/naive_trial

.PHONY: test-naive-banks
test-naive-banks: tests/naive_banks
	./tests/naive_banks

.PHONY: test-naive-graph
test-naive-graph: tests/naive_graph
	./tests/naive_graph

tests/naive_bind: tests/naive_bind.c ds4.c ds4_naive_bind.inc ds4_naive_plan.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

.PHONY: test-naive-bind
test-naive-bind: tests/naive_bind
	NAIVE_NATIVE_BIND=$(DS4_RS_ROOT)/tests/naive_bind \
		cargo test -p ds4-core --test naive --locked native_bind_matches_directory

tests/naive_draft_bind: tests/naive_draft_bind.c ds4.c ds4_naive_bind.inc ds4_naive_plan.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

.PHONY: test-naive-draft-bind
test-naive-draft-bind: tests/naive_draft_bind
	NAIVE_DRAFT_BIND=$(DS4_RS_ROOT)/tests/naive_draft_bind \
		cargo test -p ds4-core --test naive_draft --locked draft_bind_matches_directory

tests/naive_draft_ops: tests/naive_draft_ops.cu cuda/naive_primitives.cuh cuda/naive_draft.cuh ds4_naive_plan.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-naive-draft-ops
test-naive-draft-ops: tests/naive_draft_ops
	./tests/naive_draft_ops

tests/naive_draft_graph: tests/naive_draft_graph.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ -Xlinker --gc-sections $(CUDA_LDLIBS)

tests/naive_memory: tests/naive_memory.c ds4_naive_plan.h
	$(CC) $(CFLAGS) -o $@ $<

.PHONY: test-naive-memory
test-naive-memory: tests/naive_memory
	./tests/naive_memory

tests/naive_primitives: tests/naive_primitives.cu cuda/naive_primitives.cuh cuda/naive_sparse_tile.cuh ds4_naive_plan.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-naive-primitives
test-naive-primitives: tests/naive_primitives
	./tests/naive_primitives

tests/naive_attention_profile: tests/naive_attention_profile.cu cuda/naive_primitives.cuh cuda/naive_sparse_tile.cuh ds4_naive_plan.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

tests/naive_softmax tests/naive_index_profile tests/naive_index_u2_profile \
    tests/naive_router_profile tests/naive_sum_profile: %: %.cu cuda/naive_primitives.cuh ds4_naive_plan.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-naive-index-u2
test-naive-index-u2: tests/naive_index_u2_profile
	@set -e; \
	for args in \
	    "2112 32 1 0 1" \
	    "8192 32 1 0 1" \
	    "2049 32 1 0 1" \
	    "2051 32 1 0 1" \
	    "2111 32 1 0 1" \
	    "2113 32 1 0 1" \
	    "8191 32 1 0 1" \
	    "8193 32 1 0 1" \
	    "2113 8 1 0 1" \
	    "8193 9 1 0 1" \
	    "8191 31 1 0 1" \
	    "2112 32 1 1 1" \
	    "8193 32 1 1 1" \
	    "2112 32 1 2 1" \
	    "8193 32 1 2 1" \
	    "2112 32 1 3 1" \
	    "8193 32 1 3 1" \
	    "2112 32 1 2 1 31" \
	    "2112 32 1 2 1 126" \
	    "2112 32 1 2 1 127" \
	    "2112 32 1 2 1 128" \
	    "2112 32 1 2 1 2047" \
	    "2112 1 1 2 1 0" \
	    "8192 1 2 0 1" \
	    "8193 7 2 0 1" \
	    "2113 8 2 0 1" \
	    "8191 31 2 0 1"; do \
	    ./tests/naive_index_u2_profile $$args; \
	done

.PHONY: test-naive-sum
test-naive-sum: tests/naive_sum_profile
	@set -e; \
	for rows in 1 5 7 8 31 43 127 133 2048 2053 2181; do \
	    for fixture in 0 1 2; do \
	        ./tests/naive_sum_profile $$rows 1 $$fixture; \
	    done; \
	done

tests/naive_swiglu_profile: tests/naive_swiglu_profile.cu cuda/naive_primitives.cuh cuda/mmq/ds4_mimo2_swiglu.cuh ds4_naive_plan.h cuda/mmq/quantize.o cuda/mmq/ds4_ggml_stubs.o
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) -o $@ $< cuda/mmq/quantize.o cuda/mmq/ds4_ggml_stubs.o $(CUDA_LDLIBS)

tests/test_step37_primitives: tests/test_step37_primitives.cu cuda/step37_primitives.cuh tests/fixtures/step37/primitives.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-step37-primitives
test-step37-primitives: tests/test_step37_primitives
	./tests/test_step37_primitives

tests/test_ling3vl_primitives: tests/test_ling3vl_primitives.cu cuda/ling3vl_primitives.cuh ds4_ling3vl_rope.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

.PHONY: test-ling3vl-primitives
test-ling3vl-primitives: tests/test_ling3vl_primitives
	./tests/test_ling3vl_primitives

tests/test_ling3vl_matmul.o: tests/test_ling3vl_matmul.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ tests/test_ling3vl_matmul.c

.PHONY: test-ling3vl-matmul
test-ling3vl-matmul: tests/test_ling3vl_matmul
	./tests/test_ling3vl_matmul

tests/test_ling3vl_q5pair.o: tests/test_ling3vl_q5pair.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ tests/test_ling3vl_q5pair.c

.PHONY: test-ling3vl-q5pair
test-ling3vl-q5pair: tests/test_ling3vl_q5pair
	./tests/test_ling3vl_q5pair

tests/test_ling3vl_moefuse.o: tests/test_ling3vl_moefuse.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ tests/test_ling3vl_moefuse.c

.PHONY: test-ling3vl-moefuse
test-ling3vl-moefuse: tests/test_ling3vl_moefuse
	./tests/test_ling3vl_moefuse

tests/test_ling3vl_mla tests/test_ling3vl_mla_expand tests/test_glm53_pair \
    tests/test_glm53_upload_async: %: %.cu $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $^ $(CUDA_LDLIBS)

.PHONY: test-ling3vl-mla
test-ling3vl-mla: tests/test_ling3vl_mla
	./tests/test_ling3vl_mla

.PHONY: test-ling3vl-mla-expand
test-ling3vl-mla-expand: tests/test_ling3vl_mla_expand
	./tests/test_ling3vl_mla_expand

test-inkling-kernels: tests/test_inkling_kernels
	./tests/test_inkling_kernels

test-inkling-moe: tests/test_inkling_moe
	./tests/test_inkling_moe

test-inkling-attn-prep: tests/test_inkling_attn_prep
	./tests/test_inkling_attn_prep

test-inkling-attention: tests/test_inkling_attention
	./tests/test_inkling_attention

test-inkling-norm: tests/test_inkling_norm
	./tests/test_inkling_norm

test-inkling-linear: tests/test_inkling_linear
	./tests/test_inkling_linear

cuda/mmq/test/test_inkling_batch.o: cuda/mmq/test/test_inkling_batch.cu cuda/mmq/ds4_mmq.h cuda/mmq/mmvq.cuh ds4_gpu.h
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) $(DEPFLAGS) -c -o $@ $<

tests/test_inkling_batch: cuda/mmq/test/test_inkling_batch.o $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-inkling-batch: tests/test_inkling_batch
	./tests/test_inkling_batch

test-inkling-q8-batch: tests/test_inkling_q8_batch
	./tests/test_inkling_q8_batch

test-inkling-media: tests/test_inkling_media
	./tests/test_inkling_media

tests/test_inkling_payload.o: tests/test_inkling_payload.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -fno-fast-math -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. $(DEPFLAGS) -c -o $@ $<

test-qwen-vision-rope: tests/test_qwen_vision_rope
	./tests/test_qwen_vision_rope

test-qwen-vision-norm: tests/test_qwen_vision_norm
	./tests/test_qwen_vision_norm

test-qwen-vision-attention: tests/test_qwen_vision_attention
	./tests/test_qwen_vision_attention

# Full numeric gate. A resident owner may supply weights through the IPC env.

tests/test_qwen_vision_model tests/test_qwen_vision_host tests/test_qwen4exp_hc_forward \
    tests/test_qwen4exp_ple_forward tests/test_qwen4exp_moe_forward tests/test_qwen4exp_draft \
    tests/test_qwen4exp_verify tests/test_qwen4exp_gdn_forward tests/test_qwen4exp_qsa_forward \
    tests/test_solar_forward tests/test_glm53_vision: %: %.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-qwen-vision-model: tests/test_qwen_vision_model
	@test -n "$(DS4_QWEN4EXP_MODEL)" || (echo "Set DS4_QWEN4EXP_MODEL to the Qwen GGUF"; exit 1)
	./tests/test_qwen_vision_model "$(DS4_QWEN4EXP_MODEL)" tests/fixtures/qwen-images/screen.png

# Rust-tokenized full-model gate; no retained C tokenizer is invoked.
tests/test_qwen_vision_host.o: tests/test_qwen_vision_host.c ds4.c ds4.h ds4_gpu.h native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) -Wno-unused-function -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

test-qwen-vision-host: tests/test_qwen_vision_host
	@test -n "$(DS4_QWEN4EXP_MODEL)" || (echo "Set DS4_QWEN4EXP_MODEL to the Qwen/Darwin GGUF"; exit 1)
	@test -n "$(DS4_QWEN_VISION_TOKENS)" || (echo "Set DS4_QWEN_VISION_TOKENS to Rust --dump-tokens output"; exit 1)
	./tests/test_qwen_vision_host "$(DS4_QWEN4EXP_MODEL)" "$(DS4_QWEN_VISION_TOKENS)" $(DS4_QWEN_VISION_IMAGES)

test-qwen4exp-primitives: tests/test_qwen4exp_primitives
	./tests/test_qwen4exp_primitives

test-qwen4exp-hc-forward: tests/test_qwen4exp_hc_forward
	./tests/test_qwen4exp_hc_forward

test-qwen4exp-ple-compute: tests/test_qwen4exp_ple_compute
	./tests/test_qwen4exp_ple_compute

test-qwen4exp-ple-forward: tests/test_qwen4exp_ple_forward
	@test -n "$(DS4_QWEN4EXP_MODEL)" || \
		{ echo "set DS4_QWEN4EXP_MODEL to the first SSD-PLE GGUF shard" >&2; exit 2; }
	@test -n "$(DS4_QWEN4EXP_ROOT)" || \
		{ echo "set DS4_QWEN4EXP_ROOT to the SSD-PLE artifact root" >&2; exit 2; }
	@test -n "$(DS4_QWEN4EXP_BF16_MODEL)" || \
		{ echo "set DS4_QWEN4EXP_BF16_MODEL to the first resident BF16 GGUF shard" >&2; exit 2; }
	./tests/test_qwen4exp_ple_forward "$(DS4_QWEN4EXP_MODEL)" \
		"$(DS4_QWEN4EXP_ROOT)" "$(DS4_QWEN4EXP_BF16_MODEL)"

test-qwen4exp-moe: tests/test_qwen4exp_moe
	./tests/test_qwen4exp_moe

.PHONY: test-qwen4exp-draft
test-qwen4exp-draft: tests/test_qwen4exp_draft
	./tests/test_qwen4exp_draft
	DS4_QWEN_MTP_CPU_ARGMAX=1 ./tests/test_qwen4exp_draft

test-qwen4exp-verify: tests/test_qwen4exp_verify
	./tests/test_qwen4exp_verify "$(DS4_QWEN4EXP_MODEL)"

test-qwen4exp-moe-forward: tests/test_qwen4exp_moe_forward
	@test -n "$(DS4_QWEN4EXP_MODEL)" || \
		{ echo "set DS4_QWEN4EXP_MODEL to the first SSD-PLE GGUF shard" >&2; exit 2; }
	./tests/test_qwen4exp_moe_forward "$(DS4_QWEN4EXP_MODEL)"

test-qwen4exp-gdn: tests/test_qwen4exp_gdn
	./tests/test_qwen4exp_gdn

test-qwen4exp-gdn-forward: tests/test_qwen4exp_gdn_forward
	@test -n "$(DS4_QWEN4EXP_MODEL)" || \
		{ echo "set DS4_QWEN4EXP_MODEL to the first SSD-PLE GGUF shard" >&2; exit 2; }
	./tests/test_qwen4exp_gdn_forward "$(DS4_QWEN4EXP_MODEL)"

test-qwen4exp-qsa: tests/test_qwen4exp_qsa
	./tests/test_qwen4exp_qsa

test-qwen4exp-qsa-forward: tests/test_qwen4exp_qsa_forward
	@test -n "$(DS4_QWEN4EXP_MODEL)" || \
		{ echo "set DS4_QWEN4EXP_MODEL to the first SSD-PLE GGUF shard" >&2; exit 2; }
	./tests/test_qwen4exp_qsa_forward "$(DS4_QWEN4EXP_MODEL)"

tests/test_qwen4exp_batch: tests/test_qwen4exp_batch.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-qwen4exp-batch: tests/test_qwen4exp_batch
	@test -n "$(DS4_QWEN4EXP_MODEL)" || \
		{ echo "set DS4_QWEN4EXP_MODEL to the first SSD-PLE GGUF shard" >&2; exit 2; }
	./tests/test_qwen4exp_batch "$(DS4_QWEN4EXP_MODEL)"

# The test includes ds4.c directly for its static graph seams, so it must
# not also link ds4.o (duplicate externs); ds4_cuda.o resolves against the
# test object's own copy.

test-solar-forward: tests/test_solar_forward
	@test -n "$(DS4_SOLAR_MODEL)" || \
		{ echo "set DS4_SOLAR_MODEL to the first Solar GGUF shard" >&2; exit 2; }
	./tests/test_solar_forward "$(DS4_SOLAR_MODEL)" 128 29497 132 4767

tests/test_solar_session: tests/test_solar_session.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-solar-session: tests/test_solar_session
	@test -n "$(DS4_SOLAR_MODEL)" || \
		{ echo "set DS4_SOLAR_MODEL to the first Solar GGUF shard" >&2; exit 2; }
	./tests/test_solar_session "$(DS4_SOLAR_MODEL)"

.PHONY: test-solar-session-partial test-solar-disk-kv
test-solar-session-partial: tests/test_solar_session
	@test -n "$(DS4_SOLAR_MODEL)" || \
		{ echo "set DS4_SOLAR_MODEL to the first Solar GGUF shard" >&2; exit 2; }
	./tests/test_solar_session "$(DS4_SOLAR_MODEL)" --partial-only

test-solar-disk-kv: tests/test_solar_session
	@test -n "$(DS4_SOLAR_MODEL)" || \
		{ echo "set DS4_SOLAR_MODEL to the first Solar GGUF shard" >&2; exit 2; }
	./tests/test_solar_session "$(DS4_SOLAR_MODEL)" --disk-kv-only

ds4_weight_server: tools/ds4_weight_server.cu cuda/mmq/ds4_repack.o
	$(NVCC) $(NVCCFLAGS) -o $@ tools/ds4_weight_server.cu cuda/mmq/ds4_repack.o $(CUDA_LDLIBS)

ds4_test: ds4_test.o ds4_kvstore.o rax.o $(CORE_OBJS)
ifeq ($(UNAME_S),Darwin)
	$(CC) $(CFLAGS) -o $@ ds4_test.o ds4_kvstore.o rax.o $(CORE_OBJS) $(METAL_LDLIBS)
else
	$(NVCC) $(NVCCFLAGS) -o $@ ds4_test.o ds4_kvstore.o rax.o $(CORE_OBJS) $(CUDA_LDLIBS)
endif

ifneq ($(UNAME_S),Darwin)
# EXAONE harnesses include ds4.c to reach the reference and graph builders, so
# link the external distributed/CUDA implementation without a second ds4.o.
tests/test_exaone_ref.o tests/test_exaone_kernels.o tests/test_exaone_forward.o: %.o: %.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -Wno-unused-function -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_exaone_ref tests/test_exaone_kernels tests/test_exaone_forward: %: %.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-exaone-ref: tests/test_exaone_ref
	@test -n "$(DS4_EXAONE_MODEL)" || \
		{ echo "set DS4_EXAONE_MODEL to the EXAONE GGUF" >&2; exit 2; }
	./tests/test_exaone_ref "$(DS4_EXAONE_MODEL)" 0

test-exaone-kernels: tests/test_exaone_kernels
	./tests/test_exaone_kernels $(DS4_EXAONE_MODEL)

tests/test_dots3_mtp_guards: tests/test_dots3_mtp_guards.c ds4.c ds4_dots3_mtp.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. -Wl,--gc-sections -o $@ $< -lm

tests/test_eos_sampling: tests/test_eos_sampling.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. -Wl,--gc-sections -o $@ $< -lm

# The C image path C hosts still run, compiled like ds4.o so the Rust
# port's floats can be compared exactly (Qwen, Ling-3.0-VL, GLM-5.3).
tests/vit_image_ref: tests/vit_image_ref.c ds4.c ds4.h ds4_gpu.h ds4_glm53_image.inc ds4_ling3vl_vision.inc vendor/stb_image.h
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -I. -Wl,--gc-sections -o $@ $< -lm

test-vit-image: tests/vit_image_ref
	cargo test -p ds4-core --release --lib vit_image::tests::matches_c_reference -- --ignored --exact --nocapture

test-eos-sampling: tests/test_eos_sampling
	./tests/test_eos_sampling

tests/test_dots3_mtp.o: tests/test_dots3_mtp.c ds4.c ds4_dots3_mtp.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/test_dots3_mtp tests/test_dots3_batch tests/test_dots3_checkpoint \
    tests/test_exaone_checkpoint tests/test_exaone_partial: %: %.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -Xlinker --gc-sections -o $@ $^ $(CUDA_LDLIBS)

tests/test_dots3_batch.o: tests/test_dots3_batch.c ds4.c ds4_dots3_batch.inc ds4_dots3_mtp.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/test_dots3_checkpoint.o: tests/test_dots3_checkpoint.c ds4.c ds4_dots3_batch.inc ds4_dots3_mtp.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/test_exaone_checkpoint.o: tests/test_exaone_checkpoint.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/test_exaone_partial.o: tests/test_exaone_partial.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/test_exaone_batch.o: tests/test_exaone_batch.c ds4.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_exaone_batch: tests/test_exaone_batch.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-exaone-batch: tests/test_exaone_batch
	@test -n "$(DS4_EXAONE_MODEL)" || \
		{ echo "set DS4_EXAONE_MODEL to the first EXAONE GGUF shard" >&2; exit 2; }
	./tests/test_exaone_batch "$(DS4_EXAONE_MODEL)"

tests/test_exaone_tokenizer.o: tests/test_exaone_tokenizer.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. $(DEPFLAGS) -c -o $@ $<

tests/test_exaone_tokenizer: tests/test_exaone_tokenizer.o
	$(CC) $(CFLAGS) -O0 -o $@ $^ -Wl,--gc-sections $(LDLIBS)
endif

tests/test_split_gguf: tests/test_split_gguf.c ds4.c ds4.h native/bridge/ds4_host_load.h native/bridge/ds4_named_map.inc
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

tests/test_inkling_loader tests/test_solar_loader tests/test_glm53_loader \
    tests/test_glm53_vision_loader tests/test_glm53_image: %: %.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

tests/test_step37_loader tests/test_step37_state tests/test_glm53_quant: %: %.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

ifeq ($(UNAME_S),Linux)
tests/test_step37_media.o: tests/test_step37_media.c ds4.c ds4_step37_graph.inc ds4_step37_vision.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/test_step37_media tests/test_ling3vl_media tests/test_step37_checkpoint \
    tests/test_cuda_span_lease: %: %.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -Xlinker --gc-sections -o $@ $^ $(CUDA_LDLIBS)

tests/test_ling3vl_media.o: tests/test_ling3vl_media.c ds4.c ds4_ling3vl_graph.inc ds4_ling3vl_vision.inc ds4_ling3vl_rope.h ds4_ling3vl_batch.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

.PHONY: test-ling3vl-media
test-ling3vl-media: tests/test_ling3vl_media
	./tests/test_ling3vl_media

tests/test_ling3vl_vision.o: tests/test_ling3vl_vision.c ds4.c ds4_ling3vl_graph.inc ds4_ling3vl_vision.inc ds4_ling3vl_rope.h ds4_ling3vl_batch.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_ling3vl_vision tests/test_step37_vision tests/test_step37_forward \
    tests/test_step37_session tests/test_step37_mtp tests/test_step37_spec tests/test_step37_cont: %: %.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_step37_vision.o tests/test_step37_forward.o tests/test_step37_session.o \
    tests/test_step37_mtp.o tests/test_step37_spec.o tests/test_step37_cont.o: %.o: %.c ds4.c ds4_step37_graph.inc ds4_step37_vision.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_step37_norm.o: tests/test_step37_norm.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_step37_norm: tests/test_step37_norm.o $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_step37_checkpoint.o: tests/test_step37_checkpoint.c ds4.c ds4_step37_graph.inc ds4_step37_vision.inc ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/test_cuda_span_lease.o: tests/test_cuda_span_lease.c ds4.c ds4_step37_graph.inc ds4_step37_vision.inc ds4.h ds4_gpu.h ds4_mem_gov.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

tests/test_cuda_artifact_scope.o: tests/test_cuda_artifact_scope.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_cuda_artifact_scope: tests/test_cuda_artifact_scope.o $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

.PHONY: test-cuda-artifact-scope
test-cuda-artifact-scope: tests/test_cuda_artifact_scope
	python3 tests/test_cuda_artifact_scope.py
endif

test-solar-loader: tests/test_solar_loader
	@test -n "$(DS4_SOLAR_MODEL)" || \
		{ echo "set DS4_SOLAR_MODEL to the first Solar GGUF shard" >&2; exit 2; }
	./tests/test_solar_loader "$(DS4_SOLAR_MODEL)"

test-glm53-loader: tests/test_glm53_loader
	@test -n "$(DS4_GLM53_MODEL)" || \
		{ echo "set DS4_GLM53_MODEL to GLM-5.3-Flash-Q2.gguf" >&2; exit 2; }
	./tests/test_glm53_loader "$(DS4_GLM53_MODEL)"

test-glm53-quant: tests/test_glm53_quant
	./tests/test_glm53_quant

tests/test_glm53_mixed.o: tests/test_glm53_mixed.c ds4_gpu.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -std=c11 -I. $(DEPFLAGS) -c -o $@ $<

test-glm53-mixed: tests/test_glm53_mixed
	./tests/test_glm53_mixed

GLMVQ_PYTHON ?= python3

glm-vq-gate: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example glm_vq_gate --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/glm_vq_gate" $@

tests/glm_vq_quality: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example glm_vq_quality --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/glm_vq_quality" $@

tests/ling31_mtp_gate: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example ling31_mtp_gate --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/ling31_mtp_gate" $@

tests/ling31_quality: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example ling31_quality --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/ling31_quality" $@

tests/ling32_goldens: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example ling32_goldens --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/ling32_goldens" $@

tests/beam_quality: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example beam_quality --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/beam_quality" $@

tests/inkling2_quality: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example inkling2_quality --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/inkling2_quality" $@

tests/test_agnes_cuda: tests/test_agnes_cuda.cu ds4_agnes.h ds4_gpu.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

tests/test_hy4_cuda: tests/test_hy4_cuda.cu ds4_hy4.h ds4_gpu.h $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

tests/minimax_quality tests/gemma4_quality tests/hy4_quality tests/ernie55_quality tests/xing41_quality tests/nemochonk_quality tests/nemochonk_goldens tests/nemochonk_prefill tests/intellect4_quality: tests/%: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example $* --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/$*" $@

tests/mimo2_vq_quality: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example mimo2_vq_quality --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/mimo2_vq_quality" $@

tests/axk2_quality: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example axk2_quality --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/axk2_quality" $@

tests/k2h_quality: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example k2h_quality --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/k2h_quality" $@

tests/minimax_vision: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example minimax_vision --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/minimax_vision" $@

tests/minimax_state: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example minimax_state --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/minimax_state" $@

tests/beam_mtp_gate: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example beam_mtp_gate --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/beam_mtp_gate" $@

tests/glm_vq_state: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example glm_vq_state --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/glm_vq_state" $@

tests/test_glm_vq_cache.o: tests/test_glm_vq_cache.c ds4_glmvq.h ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_glm_vq_q4.o tests/test_glm_vq_kv.o tests/test_glm_vq_owner.o: %.o: %.c ds4.h ds4_glmvq.h ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_glm_vq_sparse.o: tests/test_glm_vq_sparse.c ds4.h ds4_glmvq.h ds4_gpu.h ds4_glm53_compact.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/libglm_vq_index.so: tests/test_glm_vq_index.cu cuda/glm_vq_index.cuh cuda/glm_vq_linear.cuh \
	cuda/glm_vq_ops.cuh cuda/glm_vq.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh ds4_glm53_compact.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -shared --cudart shared -Xcompiler -fPIC -I. -o $@ $< -lcublas

.PHONY: test-glm-vq-index
test-glm-vq-index: tests/libglm_vq_index.so
	$(GLMVQ_PYTHON) tests/test_glm_vq_index.py --lib $< --model "$(GLMVQ_MODEL)"

# The persistent index kernel against the fused one, bit for bit (no model);
# DS4_IDX_BIG=1 also times 256K and 1M contexts (9 GiB of scores).
tests/test_glm_vq_index_walk: tests/test_glm_vq_index_walk.cu cuda/glm_vq_index.cuh cuda/glm_vq_linear.cuh \
	cuda/glm_vq_ops.cuh cuda/glm_vq.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh ds4_glm53_compact.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

.PHONY: test-glm-vq-index-walk
test-glm-vq-index-walk: tests/test_glm_vq_index_walk
	./tests/test_glm_vq_index_walk

.PHONY: test-glm-vq-cache
test-glm-vq-cache: tests/test_glm_vq_cache
	./tests/test_glm_vq_cache

.PHONY: test-glm-vq-owner
test-glm-vq-owner: tests/test_glm_vq_owner
	./tests/test_glm_vq_owner

tests/test_glm_vq_bind: tests/test_glm_vq_bind.c ds4.c ds4.h ds4_glmvq_bind.inc ds4_model_catalog.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

tests/test_glm_vq_mtp_mode: tests/test_glm_vq_mtp_mode.c ds4.c ds4.h ds4_model_catalog.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

.PHONY: test-glm-vq-mtp-mode
test-glm-vq-mtp-mode: tests/test_glm_vq_mtp_mode
	./tests/test_glm_vq_mtp_mode

.PHONY: test-glm-vq-bind
test-glm-vq-bind: tests/test_glm_vq_bind
	$(GLMVQ_PYTHON) tests/test_glm_vq_bind.py --binary tests/test_glm_vq_bind --model "$(GLMVQ_MODEL)"

# The Gemma-4 MTP losslessness gate: plain against drafting greedy streams,
# the block state against a one-row replay, prefix reuse, snapshot restore,
# a stop inside an accepted block, and sample-and-match at temp 0.8.
tests/gemma4_mtp_gate: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example gemma4_mtp_gate --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/gemma4_mtp_gate" $@

tests/test_glm_vq_quote.o: tests/test_glm_vq_quote.c ds4.c
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -Wno-unused-function -I. $(DEPFLAGS) -c -o $@ $<

tests/test_glm_vq_quote: tests/test_glm_vq_quote.o $(DS4_CUDA_SUPPORT_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ -Xlinker --gc-sections $(CUDA_LDLIBS)

.PHONY: test-glm-vq-quote
test-glm-vq-quote: tests/test_glm_vq_quote
	$(GLMVQ_PYTHON) tests/test_glm_vq_bind.py --binary tests/test_glm_vq_quote --model "$(GLMVQ_MODEL)"

tests/libglm_vq_test.so: tests/test_glm_vq_cuda.cu cuda/glm_vq.cuh cuda/glm_vq_ops.cuh cuda/glm_vq_kda.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -shared -Xcompiler -fPIC -I. -o $@ $<

.PHONY: test-glm-vq-restore
test-glm-vq-restore: tests/libglm_vq_test.so
	@test -n "$(GLMVQ_FIXTURES)" || \
		{ echo "set GLMVQ_FIXTURES to the immutable golden-fixtures directory" >&2; exit 2; }
	$(GLMVQ_PYTHON) tests/test_glm_vq_cuda.py --lib tests/libglm_vq_test.so --fixtures "$(GLMVQ_FIXTURES)"

tests/test_ling31_residual: tests/test_ling31_residual.cu cuda/l31_residual.cuh cuda/glm_vq.cuh cuda/glm_vq_ops.cuh \
    cuda/glm_vq_mma.cuh ds4_ling31.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

.PHONY: test-ling31-residual
test-ling31-residual: tests/test_ling31_residual
	./tests/test_ling31_residual

tests/test_ling31_mlp: tests/test_ling31_mlp.cu cuda/l31_swiglu.cuh cuda/glm_vq_q4p.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $<

tests/test_ling31_flash: tests/test_ling31_flash.cu cuda/l31_flash.cuh cuda/l31_latent.cuh ds4_ling31.h cuda/glm_vq_flash.cuh cuda/glm_vq.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -Xptxas -v -o $@ $< 2> $@.ptxas || { cat $@.ptxas >&2; exit 1; }
	@grep -A1 "l31_fa_kernel" $@.ptxas | grep -E "registers|spill" || true

.PHONY: test-ling31-flash
test-ling31-flash: tests/test_ling31_flash
	./tests/test_ling31_flash

tests/test_ling33_csa: tests/test_ling33_csa.cu ds4_ling33.h cuda/l33_fa8.cuh cuda/l33_csa.cuh cuda/l31_flash.cuh cuda/l31_latent.cuh \
    cuda/xing41_fa8.cuh cuda/axk2_flash.cuh cuda/xing41_kernels.cuh \
    cuda/glm_vq_index.cuh cuda/glm_vq_flash.cuh cuda/flash_index.cuh cuda/axk2_topk.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

tests/test_ling33_draft: tests/test_ling33_draft.cu ds4_ling33.h cuda/l33_draft.cuh cuda/l31_flash.cuh cuda/glm_vq_decode.cuh \
    cuda/glm_vq_kda.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

# The row tier on plain memory against the rows last written.
tests/test_ling33_kv: tests/test_ling33_kv.c ds4_ling33_kv.h ds4_ling33_kv.inc
	$(CC) -O2 -Wall -Wextra -std=c99 -I. -o $@ $<

tests/test_payload_file: tests/test_payload_file.c native/bridge/ds4_payload_file.h
	$(CC) $(CFLAGS) -UNDEBUG -I. -o $@ tests/test_payload_file.c $(LDLIBS)

.PHONY: test-payload-file
test-payload-file: tests/test_payload_file
	./tests/test_payload_file

.PHONY: test-ling33-kv
test-ling33-kv: tests/test_ling33_kv
	./tests/test_ling33_kv

.PHONY: test-ling33-draft
test-ling33-draft: tests/test_ling33_draft
	./tests/test_ling33_draft

# The Ling tower's fused passes against the separate steps in F64 (needs a GPU).
tests/test_ling32_vit: tests/test_ling32_vit.cu cuda/l32_vit_rows.cuh cuda/inkling2_vit_attn.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

.PHONY: test-ling32-vit
test-ling32-vit: tests/test_ling32_vit
	./tests/test_ling32_vit

.PHONY: test-ling33-csa
test-ling33-csa: tests/test_ling33_csa
	./tests/test_ling33_csa

tests/test_axk2_topk: tests/test_axk2_topk.cu cuda/axk2_topk.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

tests/test_axk2_flash: tests/test_axk2_flash.cu cuda/axk2_flash.cuh cuda/l31_flash.cuh cuda/glm_vq_flash.cuh cuda/glm_vq.cuh cuda/l31_latent.cuh ds4_axk2.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

tests/test_axk2_q8: tests/test_axk2_q8.cu cuda/axk2_q8.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

tests/test_axk2_decode: tests/test_axk2_decode.cu cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

tests/test_axk2_norm: tests/test_axk2_norm.cu cuda/axk2_norm.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh ds4_axk2.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

.PHONY: test-axk2-topk
test-axk2-topk: tests/test_axk2_topk
	./tests/test_axk2_topk

tests/test_ling31_prefill_attn: tests/test_ling31_prefill_attn.cu cuda/mmq/ds4_fattn.o cuda/mmq/ds4_ggml_stubs.o cuda/mmq/ds4_mmq.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ tests/test_ling31_prefill_attn.cu cuda/mmq/ds4_fattn.o cuda/mmq/ds4_ggml_stubs.o $(CUDA_LDLIBS)

.PHONY: test-ling31-prefill-attn
test-ling31-prefill-attn: tests/test_ling31_prefill_attn
	./tests/test_ling31_prefill_attn

.PHONY: test-glm-vq-ops
test-glm-vq-ops: tests/libglm_vq_test.so
	$(GLMVQ_PYTHON) tests/test_glm_vq_ops.py --lib tests/libglm_vq_test.so

.PHONY: test-glm-vq-kda-source
test-glm-vq-kda-source: tests/libglm_vq_test.so
	$(GLMVQ_PYTHON) tests/test_glm_vq_kda.py --lib tests/libglm_vq_test.so

gguf-tools/libds4q.so: gguf-tools/quants.c gguf-tools/quants.h
	$(CC) -O3 -fPIC -shared -o $@ $< -lm -pthread

# Without FMA contraction (GCC's default on aarch64) the encoder makes the
# x86 converter's choices: tools/ling31_vq_v2.py reproduces Ling v1's
# Q4_K/Q8_0 fixtures byte for byte (with contraction 3 of 244 Q4_K blocks moved).
gguf-tools/libds4q-ieee.so: gguf-tools/quants.c gguf-tools/quants.h
	$(CC) -O3 -ffp-contract=off -fPIC -shared -o $@ $< -lm -pthread

.PHONY: test-glm-vq-select-q4
test-glm-vq-select-q4:
	$(GLMVQ_PYTHON) tests/test_glm_vq_select_q4.py

tests/libglm_vq_linear.so: tests/test_glm_vq_linear.cu cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -shared -Xcompiler -fPIC -I. -o $@ $< -lcublas

tests/libglm_vq_decode.so: tests/test_glm_vq_decode.cu cuda/glm_vq_decode.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -shared -Xcompiler -fPIC -I. -o $@ $< $(CUDA_LDLIBS)

tests/libglm_vq_fp8.so: tests/test_glm_vq_fp8.cu cuda/glm_vq_fp8.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -shared -Xcompiler -fPIC -I. -o $@ $< $(CUDA_LDLIBS)

.PHONY: test-glm-vq-linear
test-glm-vq-linear: tests/libglm_vq_linear.so
	$(GLMVQ_PYTHON) tests/test_glm_vq_linear.py --lib tests/libglm_vq_linear.so --fixtures "$(GLMVQ_FIXTURES)"

tests/libglm_vq_attention.so: tests/test_glm_vq_attention.cu cuda/glm_vq_attention.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -shared -Xcompiler -fPIC -I. -o $@ $< -lcublas

tests/libglm_vq_mma.so: tests/test_glm_vq_mma.cu cuda/glm_vq_mma.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -shared -Xcompiler -fPIC -I. -o $@ $< -lcublas

.PHONY: test-glm-vq-mma-map
test-glm-vq-mma-map: tests/libglm_vq_mma.so
	$(GLMVQ_PYTHON) tests/test_glm_vq_mma.py --lib tests/libglm_vq_mma.so --mapping-only

.PHONY: test-glm-vq-attention
test-glm-vq-attention: tests/libglm_vq_attention.so
	$(GLMVQ_PYTHON) tests/test_glm_vq_attention.py --lib tests/libglm_vq_attention.so

tests/test_glm_vq_flash: tests/test_glm_vq_flash.cu cuda/glm_vq_flash.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $<

.PHONY: test-glm-vq-flash
test-glm-vq-flash: tests/test_glm_vq_flash
	./tests/test_glm_vq_flash

tests/test_glm_vq_q4p: tests/test_glm_vq_q4p.cu cuda/glm_vq_q4p.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $<

.PHONY: test-glm-vq-q4p
test-glm-vq-q4p: tests/test_glm_vq_q4p
	./tests/test_glm_vq_q4p

tests/test_glm_vq_q4f8: tests/test_glm_vq_q4f8.cu cuda/glm_vq_q4f8.cuh cuda/glm_vq_q4p.cuh \
	cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $<

.PHONY: test-glm-vq-q4f8
test-glm-vq-q4f8: tests/test_glm_vq_q4f8
	./tests/test_glm_vq_q4f8

tests/test_glm_vq_kda: tests/test_glm_vq_kda.cu cuda/glm_vq_kda.cuh cuda/glm_vq_ops.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $<

.PHONY: test-glm-vq-kda
test-glm-vq-kda: tests/test_glm_vq_kda
	./tests/test_glm_vq_kda

tests/test_glm_vq_verify: tests/test_glm_vq_verify.cu cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/glm_vq_q4m.cuh cuda/q4_k.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh cuda/glm_vq_gemv.cuh cuda/glm_vq_flash.cuh cuda/glm_vq_fp8.cuh cuda/glm_vq_index.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

.PHONY: test-glm-vq-verify
test-glm-vq-verify: tests/test_glm_vq_verify
	./tests/test_glm_vq_verify

# GB10 peak probes behind docs/hardware/gb10.md (no model; run on an idle GPU).
tools/gb10_peaks: tools/gb10_peaks.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# MiniMax warp-specialized prefill experts vs glmvq_mma8_kernel (bit parity + timing, no model).
tests/test_minimax_mma8w: tests/test_minimax_mma8w.cu cuda/minimax_mma8w.cuh cuda/beam_mma8w.cuh cuda/glm_vq_mma8.cuh cuda/glm_vq_mma.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

tests/test_ernie55_group: tests/test_ernie55_group.cu ds4_ernie55.h cuda/ernie55_attn.cuh cuda/ernie55_math.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh cuda/mmq/quantize.cuh cuda/mmq/quantize.o
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< cuda/mmq/quantize.o -lcublas

tests/test_nemochonk_cuda: tests/test_nemochonk_cuda.cu ds4_nemochonk.h cuda/nemochonk_kernels.cuh cuda/glm_vq_q4f8.cuh cuda/glm_vq_q4p.cuh cuda/glm_vq_q4.cuh cuda/axk2_topk.cuh cuda/nemochonk_flash.cuh cuda/minimax_mma8w.cuh cuda/glm_vq_linear.cuh cuda/axk2_index.cuh cuda/axk2_flash.cuh cuda/l31_flash.cuh cuda/l31_latent.cuh cuda/glm_vq_flash.cuh ds4_axk2.h cuda/ernie55_attn.cuh cuda/ernie55_math.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

tests/test_glm54_cuda: tests/test_glm54_cuda.cu ds4_glm54.h cuda/index_floor.cuh cuda/flash_index.cuh cuda/axk2_index.cuh cuda/axk2_topk.cuh cuda/ernie55_math.cuh cuda/ernie55_attn.cuh ds4_ernie55.h cuda/glm54_kernels.cuh cuda/axk2_flash.cuh cuda/q4_k.cuh ds4_axk2.h ds4_xing41.h cuda/xing41_fa8.cuh cuda/xing41_kernels.cuh cuda/flash_tiles.cuh cuda/minimax_mma8w.cuh cuda/beam_mma8w.cuh cuda/glm_vq_mma8.cuh cuda/glm_vq_mma.cuh cuda/glm_vq_flash.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh cuda/flash_hvq.cuh cuda/glm_vq_decode.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

tests/test_ernie55_attention: tests/test_ernie55_attention.cu ds4_ernie55.h cuda/ernie55_hca.cuh cuda/axk2_index.cuh cuda/axk2_flash.cuh cuda/l31_flash.cuh cuda/l31_latent.cuh cuda/glm_vq_flash.cuh ds4_axk2.h cuda/ernie55_attn.cuh cuda/ernie55_math.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

tests/test_ernie55_routes: tests/test_ernie55_routes.cu ds4_ernie55.h cuda/ernie55_moe.cuh cuda/ernie55_math.cuh cuda/minimax_mma8w.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

tests/test_minimax_decode: tests/test_minimax_decode.cu cuda/minimax_decode.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh ds4_minimax.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

tests/test_minimax_reduce: tests/test_minimax_reduce.cu cuda/minimax_decode.cuh cuda/glm_vq_decode.cuh cuda/minimax_rows.cuh cuda/minimax_q8.cuh cuda/mmq/quantize.cuh cuda/glm_vq_q4p.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh ds4_minimax.h ds4_glmvq.h ds4_gpu.h cuda/mmq/quantize.o cuda/mmq/ds4_ggml_stubs.o
	$(NVCC) $(NVCCFLAGS) $(MMQ_INCLUDES) -std=c++17 -I. -o $@ $< cuda/mmq/quantize.o cuda/mmq/ds4_ggml_stubs.o $(CUDA_LDLIBS)

tests/test_minimax_rows.o: tests/test_minimax_rows.c ds4.h ds4_gpu.h ds4_glmvq.h ds4_minimax.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_minimax_rows: tests/test_minimax_rows.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_minimax_artifacts: tests/test_minimax_artifacts.c ds4.c ds4.h ds4_minimax.h ds4_minimax_bind.inc ds4_model_catalog.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

.PHONY: test-minimax-artifacts
test-minimax-artifacts: tests/test_minimax_artifacts
	./tests/test_minimax_artifacts

# The second run is DeepSeek V4.1's shape: 18 input stages on down, an odd
# number of 13th-bit plane words per unit. The third is GLM-5.3's (288
# experts, top-8) with its gate-clamp SwiGLU; the fourth K2-Horizon's (192
# experts, 14 down stages: 4n + 2 again).
.PHONY: test-minimax-mma8w
test-minimax-mma8w: tests/test_minimax_mma8w
	./tests/test_minimax_mma8w
	DS4_MW_H=5120 DS4_MW_F=2304 DS4_MW_E=384 DS4_MW_USED=6 DS4_MW_ROWS=2048 ./tests/test_minimax_mma8w
	DS4_MW_H=4096 DS4_MW_F=2048 DS4_MW_E=288 DS4_MW_USED=8 DS4_MW_CLAMP=gate ./tests/test_minimax_mma8w
	DS4_MW_H=6144 DS4_MW_F=1792 DS4_MW_E=192 DS4_MW_USED=8 DS4_MW_ROWS=2048 DS4_MW_CLAMP=gate ./tests/test_minimax_mma8w

# DeepSeek V4 Flash's R13+8 experts (INTELLECT-4-VQ) vs a plain F32 evaluation (no model).
tests/test_flash_hvq: tests/test_flash_hvq.cu cuda/flash_hvq.cuh cuda/flash_tiles.cuh cuda/glm_vq_decode.cuh cuda/minimax_mma8w.cuh cuda/beam_mma8w.cuh cuda/glm_vq_mma8.cuh cuda/glm_vq_mma.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

.PHONY: test-flash-hvq
test-flash-hvq: tests/test_flash_hvq
	./tests/test_flash_hvq

# DeepSeek V4 Flash's prefill attention tile vs a plain F64 evaluation (no model).
tests/test_flash_attn: tests/test_flash_attn.cu cuda/flash_attn.cuh cuda/flash_dense.cuh cuda/xing41_fa8.cuh cuda/xing41_kernels.cuh cuda/axk2_flash.cuh cuda/l31_flash.cuh cuda/glm_vq_flash.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

.PHONY: test-flash-attn
test-flash-attn: tests/test_flash_attn
	./tests/test_flash_attn

# DeepSeek V4 Flash's key index over a run vs a plain selection (no model).
tests/test_flash_index: tests/test_flash_index.cu cuda/flash_index.cuh cuda/axk2_topk.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

.PHONY: test-flash-index
test-flash-index: tests/test_flash_index
	./tests/test_flash_index

# DeepSeek V4 Flash's output projection A in S8 vs a plain F64 evaluation (no model).
tests/test_flash_out: tests/test_flash_out.cu cuda/flash_out.cuh cuda/flash_attn.cuh cuda/flash_dense.cuh cuda/xing41_fa8.cuh cuda/xing41_kernels.cuh cuda/axk2_flash.cuh cuda/l31_flash.cuh cuda/glm_vq_flash.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -Icuda -o $@ $< -lcublasLt -lcublas

.PHONY: test-flash-out
test-flash-out: tests/test_flash_out
	./tests/test_flash_out

# DeepSeek V4 Flash's dense matrices in 8 bits vs a plain F64 evaluation (no model).
tests/test_flash_dense: tests/test_flash_dense.cu cuda/flash_dense.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublasLt -lcublas

.PHONY: test-flash-dense
test-flash-dense: tests/test_flash_dense
	./tests/test_flash_dense

# DeepSeek V4 Flash's fused hyper-connection step vs a plain F64 evaluation (no model).
tests/test_flash_hc: tests/test_flash_hc.cu cuda/flash_hc.cuh cuda/hc4_decode.cuh cuda/flash_tiles.cuh cuda/hc4_split.cuh cuda/minimax_mma8w.cuh cuda/beam_mma8w.cuh cuda/glm_vq_mma8.cuh cuda/glm_vq_mma.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

.PHONY: test-flash-hc
test-flash-hc: tests/test_flash_hc
	./tests/test_flash_hc

# K2-Horizon hVQ attention (both prefill tiles and both decode splits) vs FP64 over NVFP4 pages (no model).
tests/test_k2h_attn: tests/test_k2h_attn.cu cuda/k2h_attn.cuh cuda/inkling2_attn.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

.PHONY: test-k2h-attn
test-k2h-attn: tests/test_k2h_attn
	./tests/test_k2h_attn

# MiMo VQ full-layer FP8 attention (prefill and decode) vs the f16-staged kernels and FP64 (no model).
tests/mimo2_ga8: tests/mimo2_ga8.cu ds4_mimo2_gpu.cuh cuda/mimo2_primitives.cuh cuda/mimo2_prefill.cuh cuda/mimo2_media.cuh cuda/mimo2_dflash_attn.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $<

.PHONY: test-mimo2-ga8
test-mimo2-ga8: tests/mimo2_ga8
	./tests/mimo2_ga8

# R13+8 residual stage: restore bits, decode/verify experts and FP8 prefill MMA.
tests/test_glm_vq_res: tests/test_glm_vq_res.cu cuda/glm_vq.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/q4_k.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh cuda/glm_vq_mma.cuh cuda/glm_vq_mma8.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 -I. -o $@ $< -lcublas

.PHONY: test-glm-vq-res
test-glm-vq-res: tests/test_glm_vq_res
	./tests/test_glm_vq_res

test-glm53-pair: tests/test_glm53_pair
	./tests/test_glm53_pair

test-glm53-upload-async: tests/test_glm53_upload_async
	./tests/test_glm53_upload_async

tests/glm53_state_gate: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example glm53_state_gate --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/glm53_state_gate" $@

tests/glm53_mtp_gate: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example glm53_mtp_gate --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/glm53_mtp_gate" $@

tests/glm53_nll: $(DS4_RS_SOURCES) native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example glm53_nll --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
	cp -f "$(DS4_RS_TARGET_DIR)/release/examples/glm53_nll" $@

GLM53_NATIVE_DEPS = ds4_glm53_cache.h ds4_glm53_stream.inc ds4_glm53_compact.h \
	ds4_glm53_graph.inc ds4_glm53_payload.inc ds4_glm53_mtp.inc ds4_glm53_batch.inc \
	ds4_glm53_image.inc
ds4.o: $(GLM53_NATIVE_DEPS)
GLMVQ_NATIVE_DEPS = ds4_glmvq.h ds4_glmvq_bind.inc ds4_glmvq_graph.inc ds4_glmvq_mtp.inc
ds4.o ds4_cpu.o: $(GLMVQ_NATIVE_DEPS)
tests/test_glm_vq_quote.o: $(GLMVQ_NATIVE_DEPS) $(GLM53_NATIVE_DEPS)
ds4_cuda.o ds4_cuda_range_test.o: ds4_glmvq.h ds4_glmvq_gpu.cuh \
	cuda/glm_vq.cuh cuda/glm_vq_ops.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/glm_vq_q4m.cuh cuda/q4_k.cuh \
	cuda/glm_vq_kda.cuh cuda/glm_vq_attention.cuh cuda/glm_vq_index.cuh cuda/glm_vq_mma.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_fp8.cuh \
	cuda/glm_vq_flash.cuh cuda/glm_vq_gemv.cuh cuda/glm_vq_mma8.cuh cuda/glm_vq_q4p.cuh cuda/glm_vq_q4f8.cuh
tests/test_glm53_loader tests/test_glm53_vision_loader tests/test_glm53_image \
	tests/test_glm53_vision.o tests/test_glm53_bounds.o tests/test_glm53_stream \
	tests/test_glm53_payload: $(GLM53_NATIVE_DEPS)
ds4_cuda.o ds4_cuda_range_test.o: ds4_glm53_compact.h ds4_glm53_compact_gpu.cuh ds4_glm53_map.inc \
	cuda/glm53_vision_norm.cuh ds4_glm53_attn.h cuda/glm53_low_attn.cuh cuda/glm53_pool_score.cuh \
	cuda/glm53_flash.cuh
LING31_NATIVE_DEPS = ds4_ling31.h ds4_ling31_bind.inc ds4_ling31_graph.inc ds4_ling31_payload.inc \
	ds4_ling31_session.inc ds4_ling31_mtp.inc ds4_ling31_batch.inc ds4_ling31_bank_payload.inc \
	ds4_ling33.h ds4_ling33_csa.inc ds4_ling33_draft.inc ds4_ling33_kv.h ds4_ling33_kv.inc
ds4.o ds4_cpu.o: $(LING31_NATIVE_DEPS)
ds4_cuda.o ds4_cuda_range_test.o: ds4_ling31.h ds4_ling31_gpu.cuh cuda/l31_residual.cuh cuda/l31_flash.cuh cuda/l31_swiglu.cuh cuda/l32_vit_rows.cuh
ds4_cuda.o ds4_cuda_range_test.o: ds4_ling33.h ds4_ling33_gpu.cuh cuda/l33_fa8.cuh cuda/l33_csa.cuh cuda/flash_index.cuh \
	ds4_ling33_draft_gpu.cuh cuda/l33_draft.cuh
BEAM_NATIVE_DEPS = ds4_beam.h ds4_beam_bind.inc ds4_beam_graph.inc ds4_beam_payload.inc ds4_beam_session.inc ds4_beam_draft.inc \
	ds4_beam_batch.inc ds4_beam_bank_payload.inc
ds4.o ds4_cpu.o: $(BEAM_NATIVE_DEPS)
ds4_cuda.o ds4_cuda_range_test.o: ds4_beam.h ds4_beam_gpu.cuh cuda/beam_mma8w.cuh
ds4_cuda.o ds4_cuda_range_test.o: ds4_mimo2vq.h ds4_mimo2vq_gpu.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_mma8.cuh cuda/minimax_mma8w.cuh
ds4.o ds4_cpu.o: ds4_mimo2vq.h ds4_mimo2vq_bind.inc
MINIMAX_NATIVE_DEPS = ds4_minimax.h ds4_minimax_bind.inc ds4_minimax_kv.inc ds4_minimax_graph.inc \
	ds4_minimax_payload.inc ds4_minimax_session.inc ds4_minimax_batch.inc ds4_minimax_bank_payload.inc \
	ds4_minimax_draft.inc ds4_minimax_vision.inc
ds4.o ds4_cpu.o: $(MINIMAX_NATIVE_DEPS)
ds4_cuda.o ds4_cuda_range_test.o: ds4_minimax.h ds4_minimax_gpu.cuh cuda/minimax_decode.cuh cuda/minimax_mma8w.cuh cuda/minimax_rows.cuh cuda/minimax_q8.cuh cuda/glm_vq_ops.cuh
INKLING2_NATIVE_DEPS = ds4_inkling2.h ds4_inkling2_bind.inc ds4_inkling2_kv.inc ds4_inkling2_graph.inc \
	ds4_inkling2_draft.inc ds4_inkling2_session.inc ds4_inkling2_vision.inc ds4_inkling2_payload.inc \
	ds4_inkling2_batch.inc ds4_inkling2_bank_payload.inc
ds4.o ds4_cpu.o: $(INKLING2_NATIVE_DEPS)
ds4_cuda.o ds4_cuda_range_test.o: ds4_inkling2.h ds4_inkling2_gpu.cuh cuda/inkling2_attn.cuh cuda/inkling2_res.cuh cuda/inkling2_draft.cuh \
	cuda/inkling2_vit_attn.cuh cuda/beam_mma8w.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh
ds4.o ds4_cpu.o: ds4_agnes.h ds4_agnes_bind.inc ds4_agnes_draft.inc ds4_agnes_graph.inc ds4_agnes_session.inc ds4_agnes_vision.inc ds4_hy4.h ds4_hy4_bind.inc ds4_hy4_vision.inc ds4_hy4_graph.inc ds4_hy4_payload.inc ds4_hy4_session.inc ds4_hy4_draft.inc ds4_hy4_batch.inc ds4_hy4_bank_payload.inc
ds4_cuda.o ds4_cuda_range_test.o: ds4_hy4.h ds4_hy4_gpu.cuh cuda/hy4_moe.cuh ds4_agnes.h ds4_agnes_gpu.cuh cuda/agnes_attn.cuh cuda/agnes_index.cuh cuda/agnes_dense.cuh cuda/agnes_experts.cuh cuda/agnes_gdn.cuh cuda/agnes_hc.cuh cuda/agnes_draft.cuh

ds4.o ds4_cpu.o ds4_cuda.o ds4_cuda_range_test.o tests/test_xing41_cuda: native/mapped_rows.h
ds4.o ds4_cpu.o: ds4_ernie55.h ds4_ernie55_bind.inc ds4_ernie55_graph.inc ds4_ernie55_session.inc ds4_payload_state.inc \
	ds4_ernie55_batch.inc ds4_ernie55_payload.inc ds4_ernie55_bank_payload.inc
ds4.o ds4_cpu.o: ds4_nemochonk.h ds4_nemochonk_bind.inc ds4_nemochonk_session.inc ds4_nemochonk_payload.inc ds4_nemochonk_batch.inc ds4_nemochonk_bank_payload.inc
ds4.o ds4_cpu.o: ds4_glm54.h ds4_glm54_bind.inc ds4_glm54_session.inc ds4_glm54_payload.inc ds4_glm54_batch.inc ds4_glm54_bank_payload.inc
ds4_cuda.o ds4_cuda_range_test.o: ds4_glm54.h ds4_glm54_gpu.cuh ds4_glm54_pool.cuh cuda/glm54_kernels.cuh cuda/index_floor.cuh
ds4_cuda.o ds4_cuda_range_test.o: ds4_nemochonk.h ds4_nemochonk_gpu.cuh cuda/nemochonk_kernels.cuh cuda/nemochonk_vision.cuh cuda/nemochonk_mtp.cuh cuda/nemochonk_flash.cuh
ds4.o ds4_cpu.o: ds4_xing41.h ds4_xing41_bind.inc ds4_xing41_session.inc ds4_xing41_io.h ds4_xing41_payload.inc ds4_xing41_batch.inc ds4_xing41_bank_payload.inc
ds4_cuda.o ds4_cuda_range_test.o: ds4_xing41.h ds4_xing41_gpu.cuh ds4_xing41_prefill.cuh ds4_xing41_io.h cuda/xing41_kernels.cuh cuda/xing41_fa8.cuh cuda/xing41_spill.cuh cuda/xing41_s8.cuh cuda/xing41_index4.cuh cuda/nvfp4_mma.cuh cuda/axk2_topk.cuh cuda/axk2_flash.cuh cuda/l31_flash.cuh cuda/glm_vq_flash.cuh
ds4_cuda.o ds4_cuda_range_test.o: ds4_ernie55.h ds4_ernie55_gpu.cuh cuda/ernie55_math.cuh cuda/ernie55_attn.cuh cuda/ernie55_moe.cuh cuda/ernie55_hca.cuh
ds4_cuda.o ds4_cuda_range_test.o: cuda/flash_hvq.cuh cuda/flash_tiles.cuh cuda/flash_attn.cuh cuda/flash_index.cuh cuda/flash_out.cuh cuda/flash_dense.cuh cuda/flash_hc.cuh cuda/hc4_split.cuh cuda/hc4_decode.cuh ds4_flash_run.h

AXK2_NATIVE_DEPS = ds4_axk2.h ds4_axk2_bind.inc ds4_axk2_graph.inc ds4_axk2_payload.inc ds4_axk2_session.inc \
	ds4_axk2_batch.inc ds4_axk2_bank_payload.inc
ds4.o ds4_cpu.o: $(AXK2_NATIVE_DEPS)
ds4_cuda.o ds4_cuda_range_test.o: ds4_axk2.h ds4_axk2_gpu.cuh cuda/axk2_topk.cuh cuda/axk2_index.cuh cuda/axk2_flash.cuh cuda/axk2_q8.cuh cuda/axk2_norm.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_mma8.cuh cuda/glm_vq.cuh \
	cuda/l31_flash.cuh cuda/l31_latent.cuh

K2H_NATIVE_DEPS = ds4_k2h.h ds4_k2h_bind.inc ds4_k2h_graph.inc ds4_k2h_payload.inc ds4_k2h_session.inc \
	ds4_k2h_batch.inc ds4_k2h_bank_payload.inc
ds4.o ds4_cpu.o: $(K2H_NATIVE_DEPS)
ds4_cuda.o ds4_cuda_range_test.o: ds4_k2h.h ds4_k2h_gpu.cuh cuda/k2h_attn.cuh cuda/inkling2_attn.cuh \
	cuda/minimax_mma8w.cuh cuda/glm_vq_decode.cuh cuda/glm_vq_ops.cuh

tests/test_xing41_payload: tests/test_xing41_payload.c ds4.c ds4_xing41_payload.inc ds4_xing41_batch.inc ds4_xing41_io.h ds4_payload_state.inc
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

tests/test_minimax_payload: tests/test_minimax_payload.c ds4.c ds4.h ds4_gpu.h ds4_snapshot.inc $(MINIMAX_NATIVE_DEPS)
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

.PHONY: test-minimax-payload
test-minimax-payload: tests/test_minimax_payload
	./tests/test_minimax_payload

tests/test_glm53_cache: tests/test_glm53_cache.c ds4_glm53_cache.h
	$(CC) $(CFLAGS) -Werror -o $@ $<

tests/test_glm53_compact.o: tests/test_glm53_compact.c ds4_glm53_compact.h ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

.PHONY: test-glm53-cache test-glm53-compact
test-glm53-cache: tests/test_glm53_cache
	./tests/test_glm53_cache

tests/test_glm53_stream: tests/test_glm53_stream.c ds4.c ds4.h ds4_gpu.h ds4_glm53_cache.h ds4_glm53_stream.inc
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -o $@ $< -Wl,--gc-sections -lm -pthread

.PHONY: test-glm53-stream
test-glm53-stream: tests/test_glm53_stream
	./tests/test_glm53_stream

.PHONY: test-glm53-lifetime
test-glm53-lifetime:
	@glm_fixture_dir=$$(mktemp -d); \
	trap 'rm -rf "$$glm_fixture_dir"' EXIT; \
	python3 tests/test_glm53_close_fixture.py "$$glm_fixture_dir/close" \
		ctor close finish finish_retry finish_cancel && \
	python3 tests/test_glm53_prefill_fixture.py "$$glm_fixture_dir/prefill"

.PHONY: test-glm53-fit
test-glm53-fit:
	@glm_fixture_dir=$$(mktemp -d); \
	trap 'rm -rf "$$glm_fixture_dir"' EXIT; \
	DS4_GLM_FIT_POLICY_RECEIPT="$$glm_fixture_dir/window" \
		cargo test -p ds4-core --lib glm_fit_keeps_retry_window --locked -- --test-threads=1 && \
	python3 tests/test_glm53_fit_fixture.py "$$glm_fixture_dir/fit" --sanitize \
		--window-policy "$$glm_fixture_dir/window" && \
	python3 tests/test_glm53_lazy_fixture.py "$$glm_fixture_dir/lazy" --sanitize

tests/test_glm53_width: tests/test_glm53_width.cu $(DS4_CUDA_CORE_OBJS)
	@test -f "$(DS4_GLM53_WIDTH_FIXTURE)/weights.h" || \
		{ echo "set DS4_GLM53_WIDTH_FIXTURE to the extracted fixture directory" >&2; exit 2; }
	$(NVCC) $(NVCCFLAGS) -I. -I"$(DS4_GLM53_WIDTH_FIXTURE)" -o $@ $^ $(CUDA_LDLIBS)

test-glm53-compact: tests/test_glm53_compact
	./tests/test_glm53_compact

tests/test_glm53_weight.o: tests/test_glm53_weight.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

test-glm53-weight: tests/test_glm53_weight
	./tests/test_glm53_weight
	./tests/test_glm53_weight freeze

tests/test_glm53_payload: tests/test_glm53_payload.c ds4.c ds4.h ds4_glm53_payload.inc ds4_glm53_compact.h
	$(CC) $(CFLAGS) -O0 -fno-fast-math -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

test-glm53-payload: tests/test_glm53_payload
	./tests/test_glm53_payload

tests/test_glm53_stop tests/test_ling31_stop tests/test_glm53_tokens: %: %.c ds4.c ds4.h $(GLM53_NATIVE_DEPS)
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

.PHONY: test-glm53-stop
test-glm53-stop: tests/test_glm53_stop
	./tests/test_glm53_stop

.PHONY: test-ling31-stop
test-ling31-stop: tests/test_ling31_stop
	./tests/test_ling31_stop

tests/test_glm53_mtp: tests/test_glm53_mtp.c ds4_glm53_mtp.inc ds4_gpu.h
	$(CC) $(CFLAGS) -Werror -Wno-unused-function -I. -o $@ $< -lm

test-glm53-mtp: tests/test_glm53_mtp
	./tests/test_glm53_mtp
	./tests/test_glm53_mtp gate

tests/test_glm53_banks: tests/test_glm53_banks.c ds4_glm53_batch.inc ds4_glm53_compact.h
	$(CC) $(CFLAGS) -Werror -I. -o $@ $< -lm

test-glm53-banks: tests/test_glm53_banks
	./tests/test_glm53_banks

tests/test_glm53_map: tests/test_glm53_map.c ds4_glm53_map.inc
	$(CC) $(CFLAGS) -Werror -Wno-unused-function -I. -o $@ $<

test-glm53-map: tests/test_glm53_map
	./tests/test_glm53_map

tests/test_glm53_vision_norm: tests/test_glm53_vision_norm.cu cuda/glm53_vision_norm.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< -lcudart

test-glm53-vision-norm: tests/test_glm53_vision_norm
	./tests/test_glm53_vision_norm

tests/test_glm53_attention: tests/test_glm53_attention.c ds4_glm53_attn.h
	$(CC) $(CFLAGS) -Werror -I. -o $@ $<

tests/test_glm53_attention_cuda: tests/test_glm53_attention.cu ds4_glm53_attn.h cuda/glm53_low_attn.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< -lcudart

tests/bench_glm53_attention: tests/bench_glm53_attention.cu ds4_glm53_attn.h ds4_glm53_compact.h cuda/glm53_low_attn.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< -lcudart

tests/test_glm53_flash: tests/test_glm53_flash.cu ds4_glm53_attn.h ds4_glm53_compact.h cuda/glm53_low_attn.cuh \
	cuda/glm53_flash.cuh cuda/glm_vq_flash.cuh cuda/glm_vq_ops.cuh cuda/glm_vq.cuh cuda/glm53_pool_score.cuh \
	cuda/glm_vq_index.cuh cuda/glm_vq_linear.cuh cuda/glm_vq_q4.cuh cuda/glm_vq_gemv.cuh cuda/glm_vq_kda.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< -lcudart -lcublas

tests/bench_glm53_pool: tests/bench_glm53_pool.cu ds4_glm53_compact.h cuda/glm53_pool_score.cuh
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< -lcudart

tests/bench_glm53_shared: tests/bench_glm53_shared.cu $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

.PHONY: test-glm53-attention test-glm53-attention-cuda
test-glm53-attention: tests/test_glm53_attention
	./tests/test_glm53_attention

test-glm53-attention-cuda: tests/test_glm53_attention_cuda
	./tests/test_glm53_attention_cuda

.PHONY: test-glm53-flash
test-glm53-flash: tests/test_glm53_flash
	./tests/test_glm53_flash

.PHONY: test-glm53-quant test-glm53-mixed test-glm53-weight \
	test-glm53-payload test-glm53-mtp test-glm53-banks test-glm53-map test-glm53-vision-norm

test-glm53-vision-loader: tests/test_glm53_vision_loader
	@test -n "$(DS4_GLM53_VISION_MODEL)" || \
		{ echo "set DS4_GLM53_VISION_MODEL to GLM-5.3-Flash-Vision-Encoder.gguf" >&2; exit 2; }
	./tests/test_glm53_vision_loader "$(DS4_GLM53_VISION_MODEL)"

test-glm53-image: tests/test_glm53_image
	./tests/test_glm53_image

tests/test_glm53_vision.o: tests/test_glm53_vision.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -Wno-unused-function -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

test-glm53-vision: tests/test_glm53_vision
	@test -n "$(DS4_GLM53_VISION_MODEL)" || \
		{ echo "set DS4_GLM53_VISION_MODEL to GLM-5.3-Flash-Vision-Encoder.gguf" >&2; exit 2; }
	./tests/test_glm53_vision "$(DS4_GLM53_VISION_MODEL)"

test-glm53-dsa: tests/test_glm53_dsa
	./tests/test_glm53_dsa

tests/test_k2_rewind tests/test_v4_rewind: tests/%: tests/%.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. -Wl,--gc-sections -o $@ $< -lm

# Where a DeepSeek V4 state resumes inside a changed prompt (no model).
.PHONY: test-v4-rewind
test-v4-rewind: tests/test_v4_rewind
	./tests/test_v4_rewind

tests/test_deepseek_budget: tests/test_deepseek_budget.c ds4_server.c ds4.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. -Wl,--gc-sections -o $@ $< -lm -pthread

tests/test_k2_lifecycle.o: tests/test_k2_lifecycle.c ds4.h
	$(CC) $(CFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_glm53_bounds.o: tests/test_glm53_bounds.c ds4.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections -I. $(DEPFLAGS) -c -o $@ $<

test-glm53-bounds: tests/test_glm53_bounds
	./tests/test_glm53_bounds

tests/test_glm53_long.o tests/test_glm53_mtp_actual.o tests/test_glm53_mtp_long.o: %.o: %.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_glm53_compare: tests/test_glm53_mtp_long.c ds4.h ds4_gpu.h
	$(CC) $(CFLAGS) -DGLM53_COMPARE_ONLY -I. -o $@ $<

tests/bench_glm53_stream.o: tests/bench_glm53_stream.cu ds4_gpu.h
	$(NVCC) $(NVCCFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

# Build only; the operator runs each arm in a separate process.
.PHONY: bench-glm53-stream glm53-stream-plan
bench-glm53-stream: tests/bench_glm53_stream

glm53-stream-plan:
	@test -n "$(DS4_GLM53_MODEL)" -a -n "$(DS4_GLM53_HASH_RECEIPT)" -a -n "$(DS4_GLM53_IO_PLAN_DIR)" || \
		{ echo "set DS4_GLM53_MODEL, DS4_GLM53_HASH_RECEIPT and DS4_GLM53_IO_PLAN_DIR" >&2; exit 2; }
	python3 tests/glm53_stream_fixture.py --model "$(DS4_GLM53_MODEL)" \
		--receipt "$(DS4_GLM53_HASH_RECEIPT)" --output "$(DS4_GLM53_IO_PLAN_DIR)"

test-glm53-session: tests/test_glm53_session
	@test -n "$(DS4_GLM53_MODEL)" || \
		{ echo "set DS4_GLM53_MODEL to GLM-5.3-Flash-Q2.gguf" >&2; exit 2; }
	./tests/test_glm53_session "$(DS4_GLM53_MODEL)"

test-glm53-multimodal-session: tests/test_glm53_session
	@test -n "$(DS4_GLM53_MODEL)" || \
		{ echo "set DS4_GLM53_MODEL to GLM-5.3-Flash-Q2.gguf" >&2; exit 2; }
	@test -n "$(DS4_GLM53_VISION_MODEL)" || \
		{ echo "set DS4_GLM53_VISION_MODEL to GLM-5.3-Flash-Vision-Encoder.gguf" >&2; exit 2; }
	./tests/test_glm53_session "$(DS4_GLM53_MODEL)" "$(DS4_GLM53_VISION_MODEL)"

tests/test_solar_tokenizer: tests/test_solar_tokenizer.c ds4.c ds4.h
	$(CC) $(CFLAGS) -O0 -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

test-solar-tokenizer: tests/test_solar_tokenizer
	@test -n "$(DS4_SOLAR_MODEL)" || \
		{ echo "set DS4_SOLAR_MODEL to the first Solar GGUF shard" >&2; exit 2; }
	./tests/test_solar_tokenizer "$(DS4_SOLAR_MODEL)"

test: ds4_test ds4-eval tests/test_split_gguf
	./ds4-eval --self-test-extractors
	./ds4_test
	./tests/test_split_gguf

# PQ2_0 block format (Prism/Bonsai ternary).  The block bytes and the expected
# f32 checksums come from the reference dequantizer in the PrismML llama.cpp
# fork, so a mismatch means this tree no longer reads the file the way the
# exporter's runtime does.  tests/pq2_0/reference_checksums.txt is the same
# oracle over all 851 tensors of the Ternary-Bonsai-2-27B-PQ2_0 artifact.
pq2-0-test: tests/test_pq2_0.c
	$(CC) -O2 -Wall -Wextra -std=c99 -o tests/test_pq2_0 tests/test_pq2_0.c -lm
	./tests/test_pq2_0

# A tiny CPU projection needs no model; sanitizer instrumentation keeps null
# state accesses visible even when the optimizer would discard the load.
tests/test_qwen35_ref: tests/test_qwen35_ref.c ds4.c ds4.h
	$(CC) $(CFLAGS) -O1 -DDS4_NO_GPU -Wno-unused-function \
	-fsanitize=undefined -fno-sanitize-recover=undefined \
	-ffunction-sections -fdata-sections -I. -o $@ $< \
	-Wl,--gc-sections $(LDLIBS)

.PHONY: test-qwen35-ref
test-qwen35-ref: tests/test_qwen35_ref
	./tests/test_qwen35_ref

# Bonsai (qwen35) reference checks.  They need the Prism Bonsai GGUF and the
# CPU host binary (make cpu); no llama.cpp is involved.  DS4_BONSAI_MODEL and
# DS4_BONSAI_STEPS override the artifact path and the greedy step count.
DS4_BONSAI_MODEL ?= /data/models/Ternary-Bonsai-2-27B-PQ2_0.gguf
DS4_BONSAI_STEPS ?= 12

# Every tensor of the artifact read through this tree's own row reader, against
# the checksums the exporter's ggml dequantizer produced (tests/pq2_0).
tests/test_qwen35_rows: tests/test_qwen35_rows.c ds4.c ds4.h tests/pq2_0/reference_checksums.txt
	$(CC) $(CFLAGS) -O2 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
	-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

test-qwen35-rows: tests/test_qwen35_rows
	@test -n "$(DS4_BONSAI_MODEL)" || \
	{ echo "set DS4_BONSAI_MODEL to the Prism Bonsai GGUF" >&2; exit 2; }
	./tests/test_qwen35_rows "$(DS4_BONSAI_MODEL)"

.PHONY: bonsai-fold-selftest bonsai-ref-check
bonsai-fold-selftest: ds4-c
	DS4_QWEN35_FOLD_SELFTEST=1 ./ds4-c -m "$(DS4_BONSAI_MODEL)" --cpu --first-token-test -p "x" | grep "fold selftest"

bonsai-ref-check: ds4-c
	DS4_QWEN35_STEPS="$${DS4_QWEN35_STEPS:-$(DS4_BONSAI_STEPS)}" ./ds4-c -m "$(DS4_BONSAI_MODEL)" --cpu --first-token-test -p "The capital of France is" | grep -E "^token|next-token"

# The same greedy check on the CUDA graph.  On this box the whole-map host
# registration fails (RLIMIT_MEMLOCK is 8 MiB), so the artifact is copied to the
# device instead: DS4_CUDA_COPY_MODEL=1.  Needs the CUDA build of ds4-c.
DS4_BONSAI_PARITY_TOKENS ?= 760,6511,314,9338,369
DS4_BONSAI_PARITY_STEPS ?= 8

.PHONY: bonsai-cuda-check bonsai-cuda-parity
bonsai-cuda-check: ds4-c
	DS4_CUDA_COPY_MODEL=1 DS4_QWEN35_STEPS="$${DS4_QWEN35_STEPS:-$(DS4_BONSAI_STEPS)}" ./ds4-c -m "$(DS4_BONSAI_MODEL)" --cuda --first-token-test -p "The capital of France is" | grep -E "^token|next-token"

# CPU reference and CUDA graph on the same prompt ids: the two streams must
# print the same ids.  Slow, the CPU reference is about 3 s per token.
bonsai-cuda-parity: ds4-c
	@mkdir -p misc/scratch
	DS4_QWEN35_TOKENS=$(DS4_BONSAI_PARITY_TOKENS) DS4_QWEN35_STEPS=$(DS4_BONSAI_PARITY_STEPS) ./ds4-c -m "$(DS4_BONSAI_MODEL)" --cpu --first-token-test -p x 2>/dev/null | grep -E "^token " > misc/scratch/bonsai-cpu.tokens
	DS4_CUDA_COPY_MODEL=1 DS4_QWEN35_TOKENS=$(DS4_BONSAI_PARITY_TOKENS) DS4_QWEN35_STEPS=$(DS4_BONSAI_PARITY_STEPS) ./ds4-c -m "$(DS4_BONSAI_MODEL)" --cuda --first-token-test -p x 2>/dev/null | grep -E "^token " > misc/scratch/bonsai-cuda.tokens
	@diff misc/scratch/bonsai-cpu.tokens misc/scratch/bonsai-cuda.tokens && echo "bonsai cuda parity: PASS"

# Metadata and full tensor-layout smoke. The structural GGUF is sparse, so
# this validates all descriptors without materializing an 88 GiB copy.
tests/test_motif3_loader tests/test_dots3_loader tests/test_qwen4exp_loader \
    tests/test_qwen4exp_tokenizer tests/test_motif3_reference tests/test_motif3_tokenizer: %: %.c ds4.c ds4.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

test-motif3-loader: tests/test_motif3_loader
	@test -n "$(DS4_MOTIF3_MODEL)" || \
		{ echo "set DS4_MOTIF3_MODEL to the structural or completed GGUF" >&2; exit 2; }
	./tests/test_motif3_loader "$(DS4_MOTIF3_MODEL)"

test-dots3-loader: tests/test_dots3_loader
	@test -n "$(DS4_DOTS3_MODEL)" || \
		{ echo "set DS4_DOTS3_MODEL to the first dots3 GGUF shard" >&2; exit 2; }
	./tests/test_dots3_loader "$(DS4_DOTS3_MODEL)"

test-qwen4exp-loader: tests/test_qwen4exp_loader
	@test -n "$(DS4_QWEN4EXP_MODEL)" || \
		{ echo "set DS4_QWEN4EXP_MODEL to the first Qwen4Exp GGUF shard" >&2; exit 2; }
	./tests/test_qwen4exp_loader "$(DS4_QWEN4EXP_MODEL)"

test-qwen4exp-tokenizer: tests/test_qwen4exp_tokenizer
	@test -n "$(DS4_QWEN4EXP_MODEL)" || \
		{ echo "set DS4_QWEN4EXP_MODEL to the structural or completed Qwen4Exp GGUF" >&2; exit 2; }
	./tests/test_qwen4exp_tokenizer "$(DS4_QWEN4EXP_MODEL)"

tests/test_qwen4exp_ple: tests/test_qwen4exp_ple.c ds4_ple.c ds4_ple.h ds4_ple_ring.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_ple.c ds4_ple.c $(LDLIBS)

test-qwen4exp-ple: tests/test_qwen4exp_ple
	@test -n "$(DS4_QWEN4EXP_ROOT)" || \
		{ echo "set DS4_QWEN4EXP_ROOT to the SSD-PLE artifact root" >&2; exit 2; }
	./tests/test_qwen4exp_ple "$(DS4_QWEN4EXP_ROOT)"

tests/libds4ple_test.so: ds4_ple.c ds4_ple.h ds4_ple_ring.h native/bridge/ds4_host_load.h
	$(CC) $(CFLAGS) -fPIC -shared -I. -o $@ ds4_ple.c $(LDLIBS)

.PHONY: test-ple-formats
test-ple-formats: tests/libds4ple_test.so
	python3 tests/test_ple_fp8.py

test-qwen4exp-ple-reference: tests/libds4ple_test.so
	@test -n "$(DS4_QWEN4EXP_ROOT)" || \
		{ echo "set DS4_QWEN4EXP_ROOT to the SSD-PLE artifact root" >&2; exit 2; }
	@test -n "$(DS4_QWEN4EXP_SOURCE)" || \
		{ echo "set DS4_QWEN4EXP_SOURCE to the pinned safetensors root" >&2; exit 2; }
	python3 tests/test_qwen4exp_ple_reference.py \
		--library tests/libds4ple_test.so \
		--artifact-root "$(DS4_QWEN4EXP_ROOT)" \
		--source-root "$(DS4_QWEN4EXP_SOURCE)"

ifeq ($(UNAME_S),Darwin)
test-qwen4exp-ple-cuda:
	@echo "test-qwen4exp-ple-cuda requires a CUDA build"
else
cuda/qwen38_ple.o: cuda/qwen38_ple.cu cuda/qwen38_ple.h ds4_ple.h
	$(NVCC) $(NVCCFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_qwen4exp_ple_cuda.o: tests/test_qwen4exp_ple_cuda.cu cuda/qwen38_ple.h ds4_ple.h
	$(NVCC) $(NVCCFLAGS) -I. $(DEPFLAGS) -c -o $@ $<

tests/test_qwen4exp_ple_cuda: tests/test_qwen4exp_ple_cuda.o cuda/qwen38_ple.o ds4_ple.o
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-qwen4exp-ple-cuda: tests/test_qwen4exp_ple_cuda
	@test -n "$(DS4_QWEN4EXP_ROOT)" || \
		{ echo "set DS4_QWEN4EXP_ROOT to the SSD-PLE artifact root" >&2; exit 2; }
	./tests/test_qwen4exp_ple_cuda "$(DS4_QWEN4EXP_ROOT)"
endif

test-motif3-reference: tests/test_motif3_reference
	./tests/test_motif3_reference "$(DS4_MOTIF3_FIXTURES)"

tests/test_dots3_tokenizer: tests/test_dots3_tokenizer.c tests/dots3_tokenizer_goldens.inc ds4.c ds4.h
	$(CC) $(CFLAGS) -O0 -DDS4_NO_GPU -ffunction-sections -fdata-sections \
		-Wno-unused-function -I. -o $@ $< -Wl,--gc-sections $(LDLIBS)

test-dots3-tokenizer: tests/test_dots3_tokenizer
	@test -n "$(DS4_DOTS3_MODEL)" || \
		{ echo "set DS4_DOTS3_MODEL to the first dots3 GGUF shard" >&2; exit 2; }
	./tests/test_dots3_tokenizer "$(DS4_DOTS3_MODEL)"

test-motif3-tokenizer: tests/test_motif3_tokenizer
	@test -n "$(DS4_MOTIF3_MODEL)" || \
		{ echo "set DS4_MOTIF3_MODEL to the structural or completed GGUF" >&2; exit 2; }
	./tests/test_motif3_tokenizer "$(DS4_MOTIF3_MODEL)" \
		"$(DS4_MOTIF3_FIXTURES)/tokenizer-chat.ds4tok"

ifneq ($(UNAME_S),Darwin)
tests/test_motif3_cuda: tests/test_motif3_cuda.cu $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

test-motif3-cuda: tests/test_motif3_cuda
	./tests/test_motif3_cuda "$(DS4_MOTIF3_FIXTURES)"

tests/test_dots3_cuda: tests/test_dots3_cuda.cu $(DS4_CUDA_CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -I. -o $@ $< $(DS4_CUDA_CORE_OBJS) $(CUDA_LDLIBS)

test-dots3-cuda: tests/test_dots3_cuda
	./tests/test_dots3_cuda

tests/test_dots3_resident.o tests/test_motif3_resident.o tests/test_motif3_batch.o \
    tests/test_motif3_long.o: %.o: %.c ds4.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include $(DEPFLAGS) -c -o $@ $<

tests/test_dots3_resident tests/test_motif3_resident tests/test_motif3_batch \
    tests/test_motif3_long: %: %.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-dots3-resident: tests/test_dots3_resident
	@test -n "$(DS4_DOTS3_MODEL)" || \
		{ echo "set DS4_DOTS3_MODEL to the first dots3 GGUF shard" >&2; exit 2; }
	CUDA_VISIBLE_DEVICES=0 ./tests/test_dots3_resident "$(DS4_DOTS3_MODEL)"

test-motif3-resident: tests/test_motif3_resident
	CUDA_VISIBLE_DEVICES=0 ./tests/test_motif3_resident "$(DS4_MOTIF3_MODEL)"

test-motif3-batch: tests/test_motif3_batch
	@test -n "$(DS4_MOTIF3_MODEL)" || \
		{ echo "set DS4_MOTIF3_MODEL to the completed GGUF" >&2; exit 2; }
	CUDA_VISIBLE_DEVICES=0 ./tests/test_motif3_batch "$(DS4_MOTIF3_MODEL)"

endif

BUILD_OBJECTS := \
    cuda/mmq/ds4_fattn.o cuda/mmq/ds4_ggml_stubs.o cuda/mmq/ds4_mmq.o cuda/mmq/ds4_mmq_d2r.o \
    cuda/mmq/ds4_repack.o cuda/mmq/mmid.o cuda/mmq/mmvq.o cuda/mmq/quantize.o \
    cuda/mmq/test/test_inkling_batch.o cuda/mmq/test/test_mmq_parity.o cuda/qwen38_ple.o ds4.o \
    ds4_bench.o ds4_bench_cpu.o ds4_cli.o ds4_cli_cpu.o ds4_cpu.o \
    ds4_cuda.o ds4_cuda_range_test.o ds4_cuda_test_hooks.o ds4_distributed.o ds4_eval.o ds4_eval_cpu.o ds4_kvstore.o ds4_metal.o \
    ds4_ple.o ds4_server.o ds4_server_cpu.o ds4_test.o linenoise.o \
    native/bridge/ds4_bridge.o rax.o tests/bench_glm53_stream.o tests/cuda_long_context_smoke.o \
    tests/cuda_tokentile_ldmatrix.o tests/naive_banks.o tests/naive_dense.o \
    tests/naive_draft_graph.o tests/naive_graph.o tests/naive_trial.o tests/naive_trial_live.o \
    tests/parity/admit_c_oracle.o tests/parity/bind_c_oracle.o \
    tests/parity/bind_lookup_c_oracle.o tests/parity/bridge_null_oracle.o \
    tests/parity/bridge_null_stubs.o tests/parity/catalog_c_oracle.o tests/parity/cont_c_oracle.o \
    tests/parity/dist_c_oracle.o tests/parity/dsml_c_oracle.o tests/parity/kv_c_oracle.o \
    tests/parity/kv_c_stubs.o tests/parity/layout_c_oracle.o tests/parity/load_c_oracle.o \
    tests/parity/memgov_c_oracle.o tests/parity/parse_c_oracle.o tests/parity/payload_c_oracle.o \
    tests/parity/render_c_oracle.o tests/parity/retry_c_oracle.o tests/parity/route_c_oracle.o \
    tests/parity/server_c_oracle.o tests/parity/session_c_oracle.o tests/parity/shape_c_oracle.o \
    tests/parity/stream_c_oracle.o tests/parity/tensor_c_oracle.o tests/parity/tokenizer_c_oracle.o \
    tests/parity/tool_stream_c_oracle.o tests/parity/validate_c_oracle.o \
    tests/parity/vocab_c_oracle.o tests/test_cuda_artifact_scope.o \
    tests/test_cuda_span_lease.o tests/test_dots3_batch.o tests/test_dots3_checkpoint.o \
    tests/test_dots3_mtp.o tests/test_dots3_resident.o tests/test_exaone_batch.o \
    tests/test_exaone_checkpoint.o tests/test_exaone_forward.o tests/test_exaone_kernels.o \
    tests/test_exaone_partial.o tests/test_exaone_ref.o tests/test_exaone_tokenizer.o \
    tests/test_glm53_bounds.o tests/test_glm53_compact.o tests/test_glm53_dsa.o \
    tests/test_glm53_long.o tests/test_glm53_mixed.o tests/test_glm53_mtp_actual.o \
    tests/test_glm53_mtp_long.o tests/test_glm53_session.o tests/test_glm53_vision.o \
    tests/test_glm53_weight.o tests/test_glm_vq_cache.o tests/test_glm_vq_kv.o \
    tests/test_glm_vq_owner.o tests/test_glm_vq_q4.o tests/test_glm_vq_quote.o tests/test_minimax_rows.o \
    tests/test_glm_vq_sparse.o tests/test_inkling_attention.o tests/test_inkling_attn_prep.o \
    tests/test_inkling_encoders.o tests/test_inkling_forward.o tests/test_inkling_kernels.o \
    tests/test_inkling_linear.o tests/test_inkling_media.o tests/test_inkling_moe.o \
    tests/test_inkling_mtp.o tests/test_inkling_mtp_shared.o tests/test_inkling_norm.o \
    tests/test_inkling_payload.o tests/test_inkling_q8_batch.o tests/test_inkling_session.o \
    tests/test_k2_lifecycle.o tests/test_ling3vl_matmul.o tests/test_ling3vl_media.o \
    tests/test_ling3vl_moefuse.o tests/test_ling3vl_q5pair.o tests/test_ling3vl_vision.o \
    tests/test_mmid_fast.o tests/test_model_family_kernels.o tests/test_motif3_batch.o \
    tests/test_motif3_long.o tests/test_motif3_resident.o tests/test_qwen35_session.o \
    tests/test_qwen4exp_batch.o tests/test_qwen4exp_draft.o tests/test_qwen4exp_gdn.o \
    tests/test_qwen4exp_gdn_forward.o tests/test_qwen4exp_hc_forward.o tests/test_qwen4exp_moe.o \
    tests/test_qwen4exp_moe_forward.o tests/test_qwen4exp_ple_compute.o \
    tests/test_qwen4exp_ple_cuda.o tests/test_qwen4exp_ple_forward.o \
    tests/test_qwen4exp_primitives.o tests/test_qwen4exp_qsa.o tests/test_qwen4exp_qsa_forward.o \
    tests/test_qwen4exp_verify.o tests/test_qwen_vision_attention.o tests/test_qwen_vision_host.o \
    tests/test_qwen_vision_model.o tests/test_qwen_vision_norm.o tests/test_qwen_vision_rope.o \
    tests/test_solar_fattn.o tests/test_solar_forward.o tests/test_solar_gates.o \
    tests/test_solar_kda.o tests/test_solar_kda_chunk.o tests/test_solar_kda_prefill.o \
    tests/test_solar_kv.o tests/test_solar_session.o tests/test_step37_checkpoint.o \
    tests/test_step37_cont.o tests/test_step37_forward.o tests/test_step37_media.o \
    tests/test_step37_mtp.o tests/test_step37_norm.o tests/test_step37_session.o \
    tests/test_step37_spec.o tests/test_step37_vision.o

BUILD_PROGRAMS := \
    tests/test_inkling2_res \
    tests/test_inkling2_attn \
    ds4 ds4-bench ds4-bench-c ds4-bench-perf ds4-bench-rs ds4-c \
    ds4-eval ds4-rs ds4-server ds4-server-c ds4-server-rs ds4_cpu ds4_native ds4_server_test \
    ds4_test ds4_weight_server gguf-tools/libds4q-ieee.so gguf-tools/libds4q.so glm-vq-gate \
    tests/beam_mtp_gate tests/beam_quality tests/inkling2_quality tests/bench_glm53_attention tests/bench_glm53_pool \
    tests/bench_glm53_shared tests/bench_glm53_stream tests/cuda_long_context_smoke \
    tests/cuda_tokentile_ldmatrix tests/ds41_boundary_verify tests/glm53_mtp_gate tests/glm53_nll \
    tests/glm53_state_gate tests/glm_vq_quality tests/glm_vq_state tests/iquest_attention_profile \
    tests/iquest_attn_precision tests/iquest_bank_verify tests/iquest_perf_verify \
    tests/iquest_reduce_verify tests/iquest_router_profile tests/iquest_router_verify \
    tests/iquest_verify tests/libds4ple_test.so tests/libglm_vq_attention.so \
    tests/libglm_vq_decode.so tests/libglm_vq_fp8.so tests/libglm_vq_index.so \
    tests/libglm_vq_linear.so tests/libglm_vq_mma.so tests/libglm_vq_test.so tests/ling31_mtp_gate \
    tests/gemma4_head_rows tests/gemma4_moe_persist tests/gemma4_mtp_gate tests/gemma4_q4_decode \
    tests/gemma4_ring tests/gemma4_drafter_knob tests/gemma4_q8_down_gate tests/ling31_quality tests/ling32_goldens tests/minimax_quality tests/gemma4_quality tests/hy4_quality tests/ernie55_quality tests/test_hy4_cuda tests/test_agnes_cuda tests/minimax_state tests/minimax_vision tests/axk2_quality tests/k2h_quality tests/mimo2_vq_quality tests/mimo2_ga8 \
    tests/naive_attention_profile tests/naive_banks tests/naive_bind tests/naive_dense \
    tests/naive_draft_bind tests/naive_draft_graph tests/naive_draft_ops tests/naive_gate \
    tests/naive_graph tests/naive_index_profile tests/naive_index_u2_profile tests/naive_memory \
    tests/naive_primitives tests/naive_router_profile tests/naive_serve_gate tests/naive_softmax \
    tests/naive_state tests/naive_sum_profile tests/naive_swiglu_profile tests/naive_trial \
    tests/naive_trial_live tests/parity/admit_c_oracle \
    tests/parity/bind_c_oracle tests/parity/bind_lookup_c_oracle tests/parity/bridge_null_oracle \
    tests/parity/catalog_c_oracle tests/parity/cont_c_oracle tests/parity/dist_c_oracle \
    tests/parity/dsml_c_oracle tests/parity/kv_c_oracle tests/parity/layout_c_oracle \
    tests/parity/load_c_oracle tests/parity/memgov_c_oracle tests/parity/parse_c_oracle \
    tests/parity/payload_c_oracle tests/parity/render_c_oracle tests/parity/retry_c_oracle \
    tests/parity/route_c_oracle tests/parity/server_c_oracle tests/parity/session_c_oracle \
    tests/parity/shape_c_oracle tests/parity/stream_c_oracle tests/parity/tensor_c_oracle \
    tests/parity/tokenizer_c_oracle tests/parity/tool_stream_c_oracle tests/parity/validate_c_oracle \
    tests/parity/vocab_c_oracle tests/test_cuda_artifact_scope \
    tests/test_cuda_span_lease tests/test_deepseek_budget tests/test_dots3_batch \
    tests/test_dots3_checkpoint tests/test_dots3_cuda tests/test_dots3_loader tests/test_dots3_mtp \
    tests/test_dots3_mtp_guards tests/test_dots3_resident tests/test_dots3_tokenizer \
    tests/test_ds41_bridge_lifetime tests/test_ds41_engram tests/test_ds41_forward \
    tests/test_ds41_fp8 tests/test_ds41_generate tests/test_ds41_indexer tests/test_ds41_kv_import tests/test_ds41_moe tests/test_ds41_q4p \
    tests/test_ds41_pick tests/test_ds41_sample tests/test_ds41_vq tests/test_eos_sampling \
    tests/test_exaone_batch tests/test_exaone_checkpoint tests/test_exaone_forward \
    tests/test_exaone_kernels tests/test_exaone_partial tests/test_exaone_ref \
    tests/test_exaone_tokenizer tests/test_glm53_attention tests/test_glm53_attention_cuda tests/test_glm53_flash \
    tests/test_glm53_banks tests/test_glm53_bounds tests/test_glm53_cache tests/test_glm53_compact \
    tests/test_glm53_compare tests/test_glm53_dsa tests/test_glm53_image \
    tests/test_glm53_loader tests/test_glm53_long tests/test_glm53_map tests/test_glm53_mixed \
    tests/test_glm53_mtp tests/test_glm53_mtp_actual tests/test_glm53_mtp_long tests/test_glm53_pair \
    tests/test_glm53_payload tests/test_glm53_quant tests/test_glm53_session tests/test_glm53_stop \
    tests/test_glm53_stream tests/test_glm53_tokens tests/test_glm53_upload_async \
    tests/test_glm53_vision tests/test_glm53_vision_loader tests/test_glm53_vision_norm \
    tests/test_glm53_weight tests/test_glm53_width tests/test_glm_vq_bind tests/test_glm_vq_cache \
    tests/test_glm_vq_flash tests/test_glm_vq_kda tests/test_glm_vq_kv tests/test_glm_vq_mtp_mode \
    tests/test_glm_vq_owner tests/test_glm_vq_q4 tests/test_glm_vq_q4p tests/test_glm_vq_q4f8 tests/test_glm_vq_quote \
    tests/test_glm_vq_res tests/test_glm_vq_sparse tests/test_glm_vq_verify \
    tests/test_inkling_attention tests/test_inkling_attn_prep tests/test_inkling_batch \
    tests/test_inkling_encoders tests/test_inkling_forward tests/test_inkling_kernels \
    tests/test_inkling_linear tests/test_inkling_loader tests/test_inkling_media \
    tests/test_inkling_moe tests/test_inkling_mtp tests/test_inkling_mtp_shared \
    tests/test_inkling_norm tests/test_inkling_payload tests/test_inkling_q8_batch \
    tests/test_inkling_session tests/test_iquest_dispatch tests/test_iquest_prefix \
    tests/test_gemma4_primitives tests/test_iquest_primitives tests/test_k2_lifecycle tests/test_k2_rewind tests/test_v4_rewind \
    tests/test_ling31_flash tests/test_ling33_csa tests/test_ling33_draft tests/test_ling33_kv tests/test_payload_file tests/test_ling32_vit tests/test_ling31_prefill_attn tests/test_ling31_residual tests/test_ling31_mlp tests/test_glm_vq_index_walk tests/test_axk2_topk tests/test_axk2_flash tests/test_axk2_q8 tests/test_axk2_decode tests/test_axk2_norm tests/test_k2h_attn tests/test_flash_hvq tests/test_flash_attn tests/test_flash_index tests/test_flash_out tests/test_flash_dense tests/test_flash_hc \
    tests/test_ling31_stop tests/test_ling3vl_matmul tests/test_ling3vl_media tests/test_ling3vl_mla \
    tests/test_ling3vl_mla_expand tests/test_ling3vl_moefuse tests/test_ling3vl_primitives \
    tests/test_ling3vl_q5pair tests/test_ling3vl_vision tests/test_minimax_artifacts \
    tests/test_xing41_cuda tests/test_xing41_payload tests/xing41_mtp_logits tests/xing41_quality tests/nemochonk_quality tests/nemochonk_goldens tests/nemochonk_prefill tests/intellect4_quality tests/test_nemochonk_cuda tests/test_glm54_cuda \
    tests/test_ernie55_routes tests/test_ernie55_group tests/test_ernie55_attention tests/test_minimax_decode tests/test_minimax_mma8w tests/test_minimax_rows tests/test_minimax_reduce tests/test_minimax_payload \
    tests/test_mmid_fast tests/test_mmq_parity tests/test_model_family_kernels \
    tests/test_model_range tests/test_motif3_batch tests/test_motif3_cuda tests/test_motif3_loader \
    tests/test_motif3_long tests/test_motif3_reference tests/test_motif3_resident \
    tests/test_motif3_tokenizer tests/test_qwen35_cuda tests/test_qwen35_ref tests/test_qwen35_rows \
    tests/test_qwen35_session tests/test_qwen4exp_batch tests/test_qwen4exp_draft \
    tests/test_qwen4exp_gdn tests/test_qwen4exp_gdn_forward tests/test_qwen4exp_hc_forward \
    tests/test_qwen4exp_loader tests/test_qwen4exp_moe tests/test_qwen4exp_moe_forward \
    tests/test_qwen4exp_ple tests/test_qwen4exp_ple_compute tests/test_qwen4exp_ple_cuda \
    tests/test_qwen4exp_ple_forward tests/test_qwen4exp_primitives tests/test_qwen4exp_qsa \
    tests/test_qwen4exp_qsa_forward tests/test_qwen4exp_tokenizer tests/test_qwen4exp_verify \
    tests/test_qwen_vision_attention tests/test_qwen_vision_host tests/test_qwen_vision_model \
    tests/test_qwen_vision_norm tests/test_qwen_vision_rope tests/test_repack_premapped \
    tests/test_snapshot_backing tests/test_solar_fattn tests/test_solar_forward \
    tests/test_solar_gates tests/test_solar_kda tests/test_solar_kda_chunk \
    tests/test_solar_kda_prefill tests/test_solar_kv tests/test_solar_loader \
    tests/test_solar_session tests/test_solar_tokenizer tests/test_split_gguf \
    tests/test_step37_checkpoint tests/test_step37_cont tests/test_step37_forward \
    tests/test_step37_loader tests/test_step37_media tests/test_step37_mtp tests/test_step37_norm \
    tests/test_step37_primitives tests/test_step37_session tests/test_step37_spec \
    tests/test_step37_state tests/test_step37_vision tests/test_step37_vision_ops \
    tests/weight_mapping_policy tests/weight_mapping_probe tools/gb10_peaks

BUILD_OBJECTS += tests/test_iquest_prefix.o $(H3_OBJS)
BUILD_PROGRAMS += h3-rs h3-server-rs $(H3_GATES) $(H3_REFERENCE_SUITE) \
    tests/h3/native_test tools/minimax_h3/ppm_diff
DEPFILES := $(addsuffix .d,$(BUILD_OBJECTS))
-include $(wildcard $(DEPFILES))

clean:
	rm -f $(BUILD_OBJECTS) $(BUILD_PROGRAMS) $(DEPFILES)

# Standalone selected-row eviction and R13+8 CUDA projection checks.
tests/test_xing41_cuda: tests/test_xing41_cuda.cu ds4_xing41_gpu.cuh ds4_xing41.h ds4_xing41_io.h cuda/xing41_kernels.cuh cuda/xing41_fa8.cuh cuda/xing41_spill.cuh cuda/xing41_s8.cuh cuda/xing41_index4.cuh cuda/nvfp4_mma.cuh cuda/axk2_topk.cuh cuda/axk2_flash.cuh cuda/l31_flash.cuh cuda/glm_vq_flash.cuh cuda/glm_vq_decode.cuh cuda/ernie55_attn.cuh cuda/ernie55_math.cuh $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -I. $< $(MMQ_OBJS) -lcublas -o $@
