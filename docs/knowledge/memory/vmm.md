# Virtual memory management and shared weights

## Applicability and state

The CUDA weight owner uploads immutable tensor spans. For cross-process sharing, its broker passes allocation file descriptors over a Unix socket. Workers validate the manifest and map the spans into their own address spaces. Account separately for aligned copies, allocation granularity and session-private state.

## Prefill and decode

Reusing one owner allows fresh workers to benchmark the same resident weights. Record owner startup, import and per-worker scratch separately from timed inference. Changing a repack can change both kernel eligibility and physical residency.

## Validated and rejected techniques

The v0.1.0 ledger qualified K2's in-process VMM one-bank HTTP lane at a configured 32K. The external owner rejected that artifact at catalog inspection. For Qwen, extending the aligned Q8 repack from 160 to 278 tensors added 2.68 GiB of residency. A zero-growth assumption would underquote the serving plan.

## Numerical constraints and performance bound

Verify tensor identity, scope, offsets, live owner and successful cleanup. Mapping the same bytes changes their ownership, while repacking or selecting a different kernel needs its own result comparison. Size the physical allocations and runtime growth against GB10's single shared memory budget. Virtual address reservations alone cannot predict fit or tokens/s.

## Implementation and evidence

[CUDA owner](../../../tools/ds4_weight_server.cu) · [Manifest policy test](../../../tests/test_weight_manifest_policy.py) · [Broker lifecycle harness](../../../tests/ds4_weight_server_harness_smoke.py) · [Owner/worker contract](../../../misc/proof-harness/README.md) · [v0.1.0 gates](../../releases/v0.1.0.md)
