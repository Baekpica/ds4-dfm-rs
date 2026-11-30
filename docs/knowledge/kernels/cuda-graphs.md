# CUDA graph capture and replay

## Applicability and state

Capture repeated kernel sequences with stable storage and dependencies. By-value kernel arguments retain their capture-time values. Read changing positions, ring offsets, selected row counts and scratch pointers from live device state, or key the graph cache by every regime that changes them.

## Prefill and decode

Variable-width prefill and verify can have different workspaces and launch shapes. Check each supported width and fallback. Plain decode with many short launches is a candidate when the trace shows exposed dispatch gaps. MiMo's FP8 decode attention reads its live position on the device under replay to select key slices.

## Validated and rejected techniques

Step-3.7's captured projection/MoE paths and eager control produced identical frontier logits and 1,024 generated tokens after a 16,384-token prompt. Its attention stayed eager. Decode measured 13.73 vs 13.90 tok/s in one run each. That comparison supports replay correctness at the tested length. Baking a moving position into the graph caused the earlier stale-position regression.

## Numerical constraints and performance bound

Compare captured and eager continuations into regimes where rings wrap or compressed rows appear. Include state used by subsequent tokens. Capture alone can recover only the exposed scheduling time. Measure it at matched widths, separately from kernel work and graph instantiation.

## Implementation and evidence

[Native backend](../../../ds4_cuda.cu) · [Graph parameter probe](../../../tests/cuda_graph_layer_array_probe.cu) · [Long parity harness](../../../tests/ds4_proof.py) · [Step eager/captured control](../../evidence/campaigns/2026-09/step37-optimization-2026-09-13.md) · [MiMo live slices](../../evidence/campaigns/2026-10/mimo2-vq-optimization-2026-10-30.md) · [Stale-position fix 8fb3c54](https://github.com/Baekpica/ds4-dfm-rs/commit/8fb3c54)
