# Sampled speculation

Drafts (embedded MTP blocks, MTP sidecars, DFlash2 and DSpark drafters) verify
against the sampler the request decodes with. Temperature, thinking and forced
control prefixes never turn drafting off for a request: a position the plain
loop would force ends one prefix, and the next step drafts again.

## Policy

Sample-and-match. The target draws each verify row in order with the request's
sampler and random stream; a draft is kept while it equals the draw. The first
mismatch ends the prefix, and that draw is the next token. A draft `d` is kept
with probability `p(d)`, the target's probability after temperature, top-k,
top-p and min-p: the acceptance and the output distribution of vLLM's and
SGLang's target-only rejection of argmax drafts. Temperature 0 keeps argmax.

| Engine (October 2026) | Verification of argmax drafts |
|---|---|
| vLLM | rejection sampler (`standard`); argmax drafts leave the target's draw |
| SGLang | greedy only when every request is greedy, else target-only tree sampling (thresholds 1.0, exact) |
| TensorRT-LLM | MTP samples target tokens with the request's parameters and matches; relaxed acceptance is opt-in and lossy |
| llama.cpp | `--spec-draft-sampling greedy` (default): sample and accept |

Every draw is spent. When the host keeps the whole accepted prefix, the last
kept row's draw (the mismatch, or the row after the last draft) is the next
token if the plain loop samples that position with the same sampler; a cut
position, or one the host decides another way, takes a fresh draw past all of
the trial's. A draw whose position was cut matched its draft, so reusing it,
or replaying the stream before it, would bias the next token (Codex on #129:
draft 0 over two uniform rows then came out 25% instead of 50%).

## Contract

```
 host (server, CLI, agent)        core: Session::eval_speculative      native trial
 -------------------------        -------------------------------      ------------
 sampler + rng          ------->  lend sample::match_rows to the  ->  forward first + drafts;
                                  trial                                spec_sample_rows hands it
                                                                       the verify rows
                                  keep = matched prefix, ending   <-   (argmax at temperature 0)
                                  after EOS
 limit(prefix): stop token,  <->  keep = limit(prefix)
 forced position, closed call     commit(keep)                   ->   keep rows, roll back the rest
```

1. A family's trial leaves each verify row's logits readable (a host buffer, or
   a device tensor read with `spec_host_rows`) and fills its targets with
   `spec_sample_rows` when `spec_sampling(&s->spec)`, argmax otherwise. That
   helper hands the rows to the host's sample-and-match (Rust's
   `sample::match_rows`; on the native bank lane, the bank's sampler,
   whose every draw calls back into the same Rust `sample::draw`),
   which spends every draw. Rows after the first mismatch repeat its draw;
   acceptance never reads them.
2. Rust keeps the prefix whose drafts match their targets, ending after EOS,
   and cuts it with the host's `limit` before commit. Every serial family,
   Ling-3.1 included, goes through this path.
3. The host's `limit` ends the prefix after a stop token and before a position
   its own loop would decide: a forced token or anything past a closed DSML
   call. Tool syntax samples like any other position.
   The server replays the committed text on a copy of its accumulator to find
   that position. Banks apply the same rule natively (`cont_spec_forced`) and
   ask the host once a position (`family_cont_override`): a question hands out
   the next token of a forced opener. Asked again where a trial ended, the host
   had nothing left, and "required" after thinking gave a plain answer.

New families implement step 1 in their trial and call the shared step 2.

## Coverage

| Family | Lanes | Drafter |
|---|---|---|
| MiMo-V2.6 (MOPD, VQ) | serial | embedded MTP blocks |
| GLM-5.3, GLM-5.3 VQ | serial, banks | embedded MTP |
| GLM-5.4 hVQ | serial | embedded MTP, up to 2 drafts, as many as the predictor is sure of |
| Ling-3.1 VQ | serial, banks | embedded MTP |
| [Ling-3.3 VQ](../models/ling33-flash-vq.md#dspark) | serial | DSpark, five proposals, as many verified as its confidence head finds worth their row |
| IQuest-Q1 | serial, banks | embedded MTP |
| dots3 | serial | embedded MTP |
| Step-3.7, Inkling | serial (Step also banks) | MTP sidecar |
| Naive N0.5 | serial, banks | DSpark sidecar |
| Beam VQ | serial | DFlash2 |
| Hy4-flash MXQ | serial, banks | DFly2 sidecar |
| MiniMax VQ | serial | DSpark |
| [NemoChonk-Flash Preview hVQ](../models/nemochonk-vq.md) | serial | one embedded block, two or three recursive proposals, recurrent state saved at each cut |
| ERNIE 5.5 Flash Preview hVQ | serial | three bundled DSpark blocks, two proposals in automatic mode, selectable from two to seven |
| DeepSeek V4, Qwen4Exp | banks | MTP (bank lanes sampled before this change) |
| [Agnes-3.1-Pro hVQ](../models/agnes31-pro-vq.md#dflash-2) | serial, banks while one decodes | DFlash 2 sidecar, seven proposals, as many verified as are likely enough to be kept |
| DeepSeek V4.1 | serial | in-kernel sampling of its own engine |

Hy4 checks the target distribution at the width that verified the drafts. The
gate replays the same prefix at each possible cut, samples the resulting
logits independently and checks the final RNG state. It reports agreement with
one-row greedy and seeded decoding separately. Batched MoE arithmetic can
change those streams. With Hy4.1 and Q8_0 DFly2.1 configured for two drafts,
the [confidence score](../models/hy41-flash-vq.md) can shorten a proposal
before target sampling. It never accepts a token. [Hy4 qualification](../models/hy4-flash-mxq.md).

ERNIE uses the same width-matched target replay for greedy and sampled trials. The three draft blocks attend to the recent prompt and the entire requested query block. The host commits accepted rows through the shared stop and rollback path. [ERNIE qualification](../models/ernie55-vq.md)

The DeepSeek V4 and Qwen4Exp serial verifiers (CLI `--mtp` only) compare
argmax rows; a sampling session there decodes one target token per step.

## Cost

Greedy-only drafting kept host sampling off the measured path. Sampling is
host work, so it moved to Rust (`ds4-core` `sample.rs`): plain draws and the
trials' verify-row draws go through one function, and native trials call it
back for each row. MiMo-V2.6 VQ on GB10, serial lane, two MTP drafts,
temperature 1.0, top-p 0.95:

- The C sampler sorts every logit for top-p: 13 ms per draw over 152,576
  tokens on one Grace core. A sampled verify step draws up to three rows and
  the plain loop draws once more: 127 ms per step against 79 greedy.
- The Rust sampler sorts the head first. Tokens at least 1e-3 as likely as
  the top one outrank every other token, so their order is the full order's
  prefix; a wider head is sorted only when the nucleus reaches past it. A
  sampled step took 83 ms, a plain sampled token 42 ms against 41 greedy.

| tok/s, short prompt included | Plain decode | Two drafts | Tokens per step |
|---|---:|---:|---:|
| Code, sampled | 23.7 | **32.7** | 2.70 |
| Thinking, sampled | 22.8 | **31.6** | 2.81 |
| Tool call, sampled | 20.3 | **25.7** | 2.47 |
| Story, sampled | 23.0 | 22.1 | 1.81 |
| Code, greedy | 24.6 | 35.7 | 2.82 |

Before this change the code request decoded without drafts through the C
sampler: 18.4 tok/s. Low acceptance (the story, 1.81 tokens per step) still
loses to plain decode at two drafts; matching the draft count to acceptance
is open. The banks still sample in C with the full sort (MiMo's bank lane: 55
ms per sampled token against 41 greedy); moving their draws to the Rust
sampler is the next step.

## Validation

Gates follow the change, not one number:

- Sampler: argmax, exclusion, top-k, top-p and min-p semantics; frequencies
  within 4σ of the probabilities; the head-first walk against a full sort.
- Distribution: 40 seeded requests for 30 random digits per run, drafting
  against plain decode on MiMo: chi-square 0.07, against 0.04 and 0.07
  between the halves of each run (9 degrees of freedom, p = 0.01 at 21.7).
- Acceptance, speed and output: the table above, finish reasons and tool
  calls on both runs.
- Every drafting family with a local artifact, one server each with its
  drafter (`--ctx 16384`, the same requests, sampled at temperature 1.0 and
  top-p 0.95 except the greedy one). Tokens per decode step; every request
  finished with stop, length or tool_calls:

| Family, lane, drafter | Story | Code | Thinking | Greedy | Tool call | Digits |
|---|---:|---:|---:|---:|---:|---:|
| MiMo-V2.6 VQ, serial, MTP 2 | 1.81 | 2.70 | 2.81 | 2.82 | 2.47 | 2.49 |
| MiMo-V2.6 VQ, serial, DFlash 7 | 1.69 | 5.00 | 6.00 | 5.13 | 4.11 | 3.73 |
| MiMo-V2.6 MOPD, serial, MTP 2 | 1.81 | 2.60 | 2.66 | 2.74 | 2.47 | 2.49 |
| MiMo-V2.6 MOPD, serial, DFlash 7 | 1.62 | 1.89 | 2.60 | 2.08 | 2.85 | 2.70 |
| GLM-5.3 VQ, banks, MTP 2 | 1.69 | 2.74 | 2.55 | 2.86 | 1.38 | 2.31 |
| GLM-5.3 VQ, serial, MTP 2 | 1.69 | 2.70 | 2.55 | 2.86 | 1.22 | 2.27 |
| Ling-3.1 VQ, banks, MTP 2 | 1.83 | 2.67 | 2.63 | 2.82 | 2.64 | 2.36 |
| Ling-3.1 VQ, serial, MTP 2 | 1.83 | 2.67 | 2.63 | 2.78 | 2.64 | 2.32 |
| IQuest-Q1, banks, MTP 3 | 1.32 | 2.74 | 2.21 | 3.12 | 3.67 | 2.09 |
| IQuest-Q1, serial, MTP 3 | 1.32 | 2.74 | 2.21 | 3.12 | 3.67 | 2.06 |
| Naive N0.5, banks, DSpark 2 | 1.42 | 1.48 | 1.37 | 1.53 | 1.70 | 1.07 |
| Naive N0.5, serial, DSpark 2 | 1.42 | 1.47 | 1.37 | 1.52 | 1.70 | 1.05 |
| Step-3.7, banks, MTP 3 | 1.90 | 3.70 | 3.26 | 3.51 | 3.83 | 2.90 |
| Step-3.7, serial, MTP 3 | 1.90 | 3.70 | 3.26 | 3.51 | 3.83 | 2.85 |
| Inkling, serial, MTP 8 | 1.61 | 5.26 | 4.16 | 4.88 | 8.75 | 3.46 |
| dots3, serial, MTP 2 | 1.67 | 2.70 | 2.67 | 2.86 | 2.86 | 2.52 |
| Beam VQ, serial, DFlash2 7 | 1.59 | 2.25 | 3.17 | 2.22 | 2.21 | 2.32 |
| MiniMax VQ, serial, DSpark 3 | 1.15 | 2.63 | 3.22 | 3.03 | 3.93 | 2.44 |

  Measured while tool syntax still decoded by argmax (it ended GLM's tool
  call prefixes under sampling). Naive's DSpark drafter accepts little at any temperature (greedy
  1.53). IQuest ran in its documented weight-server shape, and Step-3.7's
  banks need `--max-seqs 2`.

Each A/B ran the same server twice, with its drafter and with `--mtp-mode
off` on the same lane. `--mtp-mode on` removes `DS4_MTP_SPEC_DISABLE` from
the environment, so an off run drops the drafting flags instead; MiMo's off
plan picks the bank lane unless `DS4_SERVER_CONTINUOUS=0` keeps it serial.
