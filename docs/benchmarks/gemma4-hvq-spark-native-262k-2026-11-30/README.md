# Gemma-4 26B A4B hVQ, native 262,144 frontier on one DGX Spark

The native context is `max_position_embeddings` = 262,144. This record
measures the whole frontier in one process: a prompt of exactly 262,144
tokens, prefilled with zero reused tokens, with the logits of the last row
written out and read.

```
ctx_tokens,prefill_tokens,prefill_tps,gen_tokens,gen_tps,gen_tps_ss,first_token_sec,kvcache_bytes
262144,262144,929.37,0,0.00,0.00,0.0000,5999951924
```

Prefill is 929.37 tok/s for 262,144 tokens, so the frontier takes about 282 s.
Generation is off for this record because a generated token does not fit
inside the native window at this context: the bench asks the engine for
`ctx + gen + 1`, and `G4_CONTEXT` is 262,144, so any `--gen-tokens` above
zero is refused before the model opens. That refusal is the correct
behaviour, not a defect; this record therefore states prefill and frontier
logits at the native width, and decode at the widths the 128K records carry.

## Setup

| Item | Value |
|---|---|
| Host | one NVIDIA DGX Spark, GB10, 121 GiB unified memory, `sm_121`, driver 580.178.04 |
| Clocks | 300-2,200 MHz policy active; busy SM clocks 2,190 MHz median during the run |
| Binary | `ds4-bench` SHA-256 `a47298e07278828ce31d65982ff69c8df8d44e4fcaa4dfbb1901dc25c3804222` |
| Build | `make cuda-spark` at `f9bce303` |
| Artifact | the hVQ release directory, recipe `gemma-4-26b-a4b-hvq`, format 1, 7.29 GiB in three parts |
| Corpus | `speed-bench/promessi_sposi.txt`, 821,115 tokens after one appended copy |
| Model residency | base, drafter and MTP copied to device; whole release resident in unified memory; no expert pool and no `--ssd-streaming` |
| Memory policy | `tools/host_memory_guard.py`, 120 GiB max, 2 GiB reserve, PSI recorded |

The engine's own plan line for the run:

```
ds4: Gemma-4 graph ctx=262144 chunk=2048 rows=2048 KV=5.59 GiB workspace=839.1 MiB
     (activation 321.6 + linear 32.1 + moe 485.4) session=6.41 GiB
ds4: session graph allocated lazily (ctx=262144 prefill_cap=2048)
```

The session is 6.41 GiB beside the 7.29 GiB release, and 104.5 GiB of unified
memory stayed available at the end of the run, so the native window is a
capacity decision on this host, not a limit.

## Command

```
PROMPT=$(mktemp)
cat speed-bench/promessi_sposi.txt speed-bench/promessi_sposi.txt > "$PROMPT"
python3 tools/host_memory_guard.py --max-gib 120 --high-gib 118 \
  --reserve-gib 2 --trip-gib 2 --psi-full-limit 0 --timeout 0 \
  --log memory.jsonl -- env \
  DS4_GEMMA4_PREFILL_CHUNK=2048 DS4_GEMMA4_Q8_DOWN_TOK=32 \
  DS4_GEMMA4_DRAFTER_DEVICE=1 \
  ./ds4-bench --cuda -m "$MODEL_DIR" --prompt-file "$PROMPT" \
    --ctx-start 262144 --ctx-max 262144 --gen-tokens 0 \
    --dump-frontier-logits-dir logits --csv run.csv
```

The doubled corpus has 2,658,278 bytes, SHA-256
`249d9819548c72d7d379f5e56624512323caff606d38030821b78e0d25bc2dae`, which
tokenizes past 262,144 so the frontier is reachable. It is built on the host
and never enters the tree; the tracked corpus hash is in the 128K record.

## Frontier

`logits/frontier_262144.logits.json` records
`ctx` 262,144, `frontier_tokens` 262,144, `prefill_tokens` 262,144,
`vocab` 262,144, `backend` cuda, `quant_bits` 2, `argmax_id` 21793 at
`argmax_logit` -1.59375. The next four rows are -2.969, -3.203, -3.625 and
-4.219, so the frontier is a sharp distribution, not a flat or degenerate
one, and the last row was computed from all 262,144 positions.

## What this establishes and what it does not

Established: the engine opens a session at the native 262,144 context, prefills
all 262,144 tokens in 128 chunks of 2,048, writes finite logits over the full
vocabulary at the last position with a well-separated argmax, and does so with
the release, the drafter and the MTP weights resident in 121 GiB of unified
memory.

Not established: generated text at 262,144 (a token does not fit beside the
context), decode rate at 262,144 (draft 2 shares the same window limit),
answer quality at the frontier, and the same at 262,144 on a 12 GiB card,
where the E4M3 full-layer lane is the 128K record and the drafter is not
qualified past it.

Also measured on the way: through the server at `-c 262144`, an 78,412-token
prompt prefilled cold at 1,456.7 tok/s and decoded 30.9 tok/s with draft 2
(18 tokens), and the 262,144 context boots with the request default
`max_tokens` 393,216. That request is not part of this record's CSV.
