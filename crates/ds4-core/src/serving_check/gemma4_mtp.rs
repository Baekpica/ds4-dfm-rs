//! Sidecar drafting checks for target draws, accepted state, snapshots and stops.

use super::*;

/// One multi-token accepted block and the state checks around it.
#[derive(Clone, Debug)]
pub struct MtpBlock {
    pub frontier: i32,
    pub tokens: Vec<i32>,
    pub max_abs: f32,
    pub rel_l2: f32,
    pub payload_equal: bool,
    pub stop_accepted: Vec<i32>,
    pub stop_max_abs: f32,
    pub stop_rel_l2: f32,
    pub stop_payload_equal: bool,
}

/// Width-matched target draws and their agreement with ordinary decode.
#[derive(Clone, Debug)]
pub struct TargetReplay {
    pub greedy_rows: usize,
    pub sampled_rows: usize,
    pub greedy_stream_equal: bool,
    pub sampled_stream_equal: bool,
}

/// The drafting stream, accepted counts and state checks. `block` is None
/// when no accepted block left room to check a stop inside it.
#[derive(Clone, Debug)]
pub struct MtpReport {
    pub ids: Vec<i32>,
    pub counts: Vec<usize>,
    pub block: Option<MtpBlock>,
    pub prefix_reuse: Option<bool>,
    pub snapshot_restore: bool,
    pub sampling_ids: Vec<i32>,
    pub sampling_counts: Vec<usize>,
    pub verify_rows: Option<TargetReplay>,
}

impl MtpReport {
    pub fn tokens_per_call(&self) -> f64 {
        self.ids.len() as f64 / self.counts.len().max(1) as f64
    }

    pub fn max_accepted(&self) -> usize {
        self.counts.iter().copied().max().unwrap_or(0)
    }
}

/// The sampling temperature the trial compares, and its seed.
pub(super) const MTP_TEMPERATURE: f32 = 0.8;
const MTP_TOP_P: f32 = 0.95;
const MTP_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// A verify block worth the stop check: the stop has at least one draft
/// behind it in the accepted prefix.
pub(super) fn mtp_block_min(model: &Model) -> usize {
    if model.family() == ModelFamily::Xing41Vq
        || (model.family() == ModelFamily::Gemma4Vq && model.mtp_draft_tokens() == 1)
    {
        2
    } else {
        3
    }
}
const MTP_IO_BYTES: usize = 65536;

fn mtp_scratch(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "ds4-check-{}-mtp-{tag}.payload",
        std::process::id()
    ))
}

/// The first byte two files disagree on, or None when they are equal.
fn mtp_first_diff(a: &Path, b: &Path) -> Result<Option<usize>> {
    let io = |e: std::io::Error| fail(format!("MTP payload compare: {e}"));
    let mut left = std::fs::File::open(a).map_err(io)?;
    let mut right = std::fs::File::open(b).map_err(io)?;
    let la = left.metadata().map_err(io)?.len();
    let lb = right.metadata().map_err(io)?.len();
    let mut x = [0u8; MTP_IO_BYTES];
    let mut y = [0u8; MTP_IO_BYTES];
    let mut offset = 0usize;
    loop {
        let n = left.read(&mut x).map_err(io)?;
        if n == 0 {
            return Ok((la != lb).then_some(offset));
        }
        let m = right.read(&mut y[..n]).map_err(io)?;
        if m != n || x[..n] != y[..n] {
            let at = x[..n.min(m)]
                .iter()
                .zip(&y[..n.min(m)])
                .position(|(p, q)| p != q);
            return Ok(Some(offset + at.unwrap_or(0)));
        }
        offset += n;
    }
}

fn mtp_max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0f32, f32::max)
}

fn mtp_rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let mut num = 0f64;
    let mut den = 0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(x) * f64::from(x);
    }
    if den == 0.0 {
        0.0
    } else {
        (num / den).sqrt() as f32
    }
}

fn mtp_plain_greedy(model: &Model, prompt: &TokenBuffer, ctx: i32, n: usize) -> Result<Vec<i32>> {
    let mut s = model.session(ctx)?;
    s.sync(prompt)?;
    let mut ids = Vec::with_capacity(n);
    while ids.len() < n {
        let token = s.argmax();
        if model.token_is_stop(token) {
            break;
        }
        s.eval(token)?;
        ids.push(token);
    }
    Ok(ids)
}

/// Drafted steps until `ids` holds `n` tokens. A drafted route keeps the
/// capture's budgets, so a stop short of its `n` ends on a captured step.
fn mtp_continue(
    s: &mut Session<'_>,
    model: &Model,
    n: usize,
    eos: i32,
    ids: &mut Vec<i32>,
    counts: &mut Vec<usize>,
    route: Route,
) -> Result<()> {
    while ids.len() < n {
        let token = s.argmax();
        if model.token_is_stop(token) {
            break;
        }
        let budget = route.budget(n - ids.len(), ids.len());
        let accepted = s.eval_speculative_argmax(token, budget, eos)?;
        if accepted.is_empty() {
            return Err(fail("the speculative step accepted no token"));
        }
        counts.push(accepted.len());
        ids.extend_from_slice(&accepted);
    }
    Ok(())
}

/// The drafting stream plus the state captured before its first multi-token
/// accepted block.
struct MtpCapture {
    ids: Vec<i32>,
    counts: Vec<usize>,
    block: Option<(i32, Vec<i32>)>,
    snap: SessionSnapshot,
}

fn mtp_capture(
    model: &Model,
    prompt: &TokenBuffer,
    ctx: i32,
    n: usize,
    eos: i32,
) -> Result<MtpCapture> {
    let mut s = model.session(ctx)?;
    s.sync(prompt)?;
    let mut snap = SessionSnapshot::new()?;
    let mut taken = false;
    let mut block = None;
    let mut ids = Vec::with_capacity(n);
    let mut counts = Vec::new();
    while ids.len() < n {
        let token = s.argmax();
        if model.token_is_stop(token) {
            break;
        }
        if !taken {
            s.save_snapshot(&mut snap)?;
        }
        let frontier = s.pos();
        let accepted = s.eval_speculative_argmax(token, (n - ids.len()) as i32, eos)?;
        if accepted.is_empty() {
            return Err(fail("the speculative step accepted no token"));
        }
        if !taken && accepted.len() >= mtp_block_min(model) {
            taken = true;
            block = Some((frontier, accepted.clone()));
        }
        counts.push(accepted.len());
        ids.extend_from_slice(&accepted);
    }
    Ok(MtpCapture {
        ids,
        counts,
        block,
        snap,
    })
}

/// How the gate's replays reach the capture's states.
#[derive(Clone, Copy)]
enum Route {
    /// One-row argmax decode to a frontier; each step's own budget.
    Plain,
    /// The capture's own steps and budgets. Hy4, ERNIE and Agnes verify rows round
    /// apart from one-row rows, and a budget cut narrows a verify, so any
    /// other route can leave the captured stream at a near tie.
    Drafted { n: usize, eos: i32 },
}

impl Route {
    /// A step's token budget: `tokens` on a plain route, the capture's at
    /// `emitted` on a drafted one, so verify widths match.
    fn budget(self, tokens: usize, emitted: usize) -> i32 {
        match self {
            Route::Plain => tokens as i32,
            Route::Drafted { n, .. } => (n - emitted) as i32,
        }
    }
}

/// A session whose frontier is `frontier`, reached by `route` so the
/// drafter's published hidden row is live (a snapshot restore drops it).
fn mtp_replay<'a>(
    model: &'a Model,
    prompt: &TokenBuffer,
    ctx: i32,
    frontier: i32,
    route: Route,
) -> Result<Session<'a>> {
    let mut s = model.session(ctx)?;
    s.sync(prompt)?;
    let start = s.pos();
    while s.pos() < frontier {
        let token = s.argmax();
        if model.token_is_stop(token) {
            return Err(fail(format!(
                "the MTP replay hit a stop at pos {}",
                s.pos()
            )));
        }
        let Route::Drafted { eos, .. } = route else {
            s.eval(token)?;
            continue;
        };
        let budget = route.budget(0, (s.pos() - start) as usize);
        if s.eval_speculative_argmax(token, budget, eos)?.is_empty() {
            return Err(fail("the drafted MTP replay accepted no token"));
        }
    }
    if s.pos() != frontier {
        return Err(fail(format!(
            "the MTP replay reached {} not {}",
            s.pos(),
            frontier
        )));
    }
    Ok(s)
}

/// Compare the state after a speculative block with a one-row replay of the
/// same tokens: the frontier logits, the argmax, and the saved payloads.
/// The block's frontier against `tokens` fed one at a time from `snap`. A
/// moved top-1 has to be a near tie between that and a prefill of `history`,
/// the prompt through the block.
fn mtp_compare(
    s: &mut Session<'_>,
    history: &[i32],
    snap: &SessionSnapshot,
    tokens: &[i32],
    spec_logits: &[f32],
    vocab: usize,
    tag: &str,
) -> Result<(f32, f32, bool, bool)> {
    let spec_path = mtp_scratch(&format!("{tag}-spec"));
    let plain_path = mtp_scratch(&format!("{tag}-plain"));
    s.save_payload(&spec_path)?;
    s.load_snapshot(snap)?;
    for &token in tokens {
        s.eval(token)?;
    }
    let plain_logits = s.copy_logits(vocab)?;
    s.save_payload(&plain_path)?;
    let same_pick = argmax(spec_logits) == argmax(&plain_logits) || {
        s.invalidate();
        s.sync(&TokenBuffer::from_tokens(history.to_vec()))?;
        let row = |logits| Rows {
            logits: vec![logits],
            tokens: Vec::new(),
        };
        let (fed, prefilled) = (row(plain_logits.clone()), row(s.copy_logits(vocab)?));
        let refs = [("one by one", &fed), ("prefill", &prefilled)];
        match compare(&refs, &row(spec_logits.to_vec()), 0) {
            Measured::Works(_) => true,
            Measured::Wrong(detail) => return Err(fail(format!("the {tag} frontier: {detail}"))),
            _ => false,
        }
    };
    let abs = mtp_max_abs(spec_logits, &plain_logits);
    let rel = mtp_rel_l2(spec_logits, &plain_logits);
    let bytes = mtp_first_diff(&spec_path, &plain_path)?.is_none();
    let _ = std::fs::remove_file(&spec_path);
    let _ = std::fs::remove_file(&plain_path);
    Ok((abs, rel, same_pick, bytes))
}

fn mtp_plain_sampled(
    model: &Model,
    prompt: &TokenBuffer,
    ctx: i32,
    n: usize,
    sampler: crate::Sampler,
) -> Result<Vec<i32>> {
    let mut s = model.session(ctx)?;
    s.sync(prompt)?;
    let mut rng = MTP_SEED;
    let mut ids = Vec::with_capacity(n);
    while ids.len() < n {
        let token = s.sample(
            sampler.temperature,
            sampler.top_k,
            sampler.top_p,
            sampler.min_p,
            &mut rng,
        );
        if model.token_is_stop(token) {
            break;
        }
        s.eval(token)?;
        ids.push(token);
    }
    Ok(ids)
}

fn mtp_spec_sampled(
    model: &Model,
    prompt: &TokenBuffer,
    ctx: i32,
    n: usize,
    eos: i32,
    sampler: crate::Sampler,
) -> Result<(Vec<i32>, Vec<usize>)> {
    let mut s = model.session(ctx)?;
    s.sync(prompt)?;
    let mut rng = MTP_SEED;
    let mut ids = Vec::with_capacity(n);
    let mut counts = Vec::new();
    while ids.len() < n {
        let token = s.sample(
            sampler.temperature,
            sampler.top_k,
            sampler.top_p,
            sampler.min_p,
            &mut rng,
        );
        if model.token_is_stop(token) {
            break;
        }
        let accepted = s.eval_speculative(
            token,
            (n - ids.len()) as i32,
            eos,
            sampler,
            &mut rng,
            &mut |prefix: &[i32]| prefix.len(),
        )?;
        if accepted.is_empty() {
            return Err(fail("the sampled speculative step accepted no token"));
        }
        counts.push(accepted.len());
        ids.extend_from_slice(&accepted);
    }
    Ok((ids, counts))
}

/// Check the Gemma assistant against its target at the width that verified it.
/// Report single-row stream agreement alongside host cuts, continuation and restore.
pub fn gemma4_mtp_gate(model: &Model, prompt: &[i32], ctx: i32, n: usize) -> Result<MtpReport> {
    if model.family() != ModelFamily::Gemma4Vq {
        return Err(fail("the MTP gate is Gemma-4 only"));
    }
    if model.mtp().is_none() {
        return Err(fail("no Gemma-4 drafter is bound"));
    }
    sidecar_gate(model, prompt, ctx, n)
}

// Compare each emitted token to a separate sample from its verified row. Replaying
// with a host cut exposes intermediate logits without changing the verify width.
fn replay_verify_rows(
    model: &Model,
    buf: &TokenBuffer,
    ctx: i32,
    n: usize,
    sampler: crate::Sampler,
) -> Result<usize> {
    let eos = model.token_eos();
    let vocab = model.vocab().n_vocab() as usize;
    let gemma = model.family() == ModelFamily::Gemma4Vq;
    let mut run = model.session(ctx)?;
    let mut replay = model.session(ctx)?;
    run.sync(buf)?;
    let mut snap = SessionSnapshot::new()?;
    let (mut rng, mut reference) = (MTP_SEED, MTP_SEED);
    let sample = |s: &mut Session<'_>, rng: &mut u64| {
        s.sample(
            sampler.temperature,
            sampler.top_k,
            sampler.top_p,
            sampler.min_p,
            rng,
        )
    };
    let mut first = sample(&mut run, &mut rng);
    let pick = |logits: &[f32], rng: &mut u64| crate::sample::draw(logits, &sampler, rng, [-1, -1]);
    if first != pick(&run.copy_logits(vocab)?, &mut reference) || reference != rng {
        return Err(fail("the first target draw or RNG differs"));
    }
    let mut emitted = 0;
    let mut verified = 0;
    let mut checked_cut = false;
    while emitted < n && !model.token_is_stop(first) {
        run.save_snapshot(&mut snap)?;
        // Gemma snapshots contain KV and logits. One identical ordinary row
        // republishes the assistant's hidden input on both sides of the replay.
        let primer = gemma.then_some(first);
        if let Some(token) = primer {
            run.eval(token)?;
            first = sample(&mut run, &mut rng);
            if first != pick(&run.copy_logits(vocab)?, &mut reference) || reference != rng {
                return Err(fail("target draw after the replay primer differs"));
            }
            emitted += 1;
            if emitted == n || model.token_is_stop(first) {
                break;
            }
        }
        let budget = (n - emitted) as i32;
        let start_rng = rng;
        let expected = (budget.min(run.ctx() - run.pos()) - 1)
            .clamp(0, model.mtp_draft_tokens().max(0)) as u64;
        let drafts = (gemma
            || matches!(
                model.family(),
                ModelFamily::NemochonkVq | ModelFamily::Glm54Vq
            ))
        .then(crate::snapshot_spec);
        let tokens =
            run.eval_speculative(first, budget, eos, sampler, &mut rng, &mut |p| p.len())?;
        if tokens.is_empty() || tokens[0] != first {
            return Err(fail("missing initiating token"));
        }
        let offered = drafts.map(|before| crate::snapshot_spec().drafts - before.drafts);
        if let Some(actual) = offered {
            if actual != expected {
                return Err(fail(format!(
                    "drafter offered {actual} drafts, expected {expected}"
                )));
            }
        }
        if offered != Some(0) {
            verified += tokens.len();
        }
        let mut fork = None;
        let mut next = -1;
        for i in 0..tokens.len() {
            replay.load_snapshot(&snap)?;
            if let Some(token) = primer {
                replay.eval(token)?;
            }
            let mut replay_rng = start_rng;
            let before = offered.map(|_| crate::snapshot_spec().drafts);
            let cut = replay.eval_speculative(
                first,
                budget,
                eos,
                sampler,
                &mut replay_rng,
                &mut |p| p.len().min(i + 1),
            )?;
            if cut != tokens[..=i]
                || (gemma && replay_rng != rng)
                || before.map(|b| crate::snapshot_spec().drafts - b) != offered
            {
                return Err(fail(format!("row {i} replayed a different prefix")));
            }
            let logits = replay.copy_logits(vocab)?;
            next = pick(&logits, &mut reference);
            if i + 1 < tokens.len() && next != tokens[i + 1] {
                return Err(fail(
                    "a draft differs from the independently sampled target row",
                ));
            }
            if i + 1 == tokens.len() && run.copy_logits(vocab)? != logits {
                return Err(fail("published verify logits differ after a prefix replay"));
            }
            if gemma && !checked_cut && fork.is_none() && i + 1 < tokens.len() {
                // A host cut spends the remaining draws. Its next draw is fresh.
                let mut fresh_rng = replay_rng;
                let fresh = pick(&logits, &mut fresh_rng);
                let offer = sample(&mut replay, &mut replay_rng);
                if offer != fresh || replay_rng != fresh_rng {
                    return Err(fail("the cut reused a conditioned target draw"));
                }
                // Force a different next token so the uncut session must rewind here.
                let token = (tokens[i + 1] + 1) % vocab as i32;
                replay.eval(token)?;
                fork = Some((replay.host().tokens().to_vec(), replay.copy_logits(vocab)?));
            }
        }
        let stopped = gemma && tokens.last().is_some_and(|t| model.token_is_stop(*t));
        if !stopped {
            first = sample(&mut run, &mut rng);
        }
        if !stopped && (first != next || reference != rng) {
            return Err(fail(format!(
                "target handoff at {} got {first}, expected {next}, rng_match={}",
                emitted + tokens.len(),
                rng == reference
            )));
        }
        if let Some((branch, logits)) = fork {
            run.save_snapshot(&mut snap)?;
            if run.last_plan(&branch).start as usize != branch.len() - 1 {
                return Err(fail("the live fork did not keep the cut prefix"));
            }
            run.sync(&TokenBuffer::from_tokens(branch))?;
            if run.copy_logits(vocab)? != logits {
                return Err(fail("the post-cut continuation differs from the live fork"));
            }
            run.load_snapshot(&snap)?;
            checked_cut = true;
        }
        emitted += tokens.len();
        if stopped {
            break;
        }
    }
    if gemma && !checked_cut {
        return Err(fail(
            "no accepted Gemma draft available to verify a host cut",
        ));
    }
    if verified == 0 {
        return Err(fail(
            "the target stopped before any verify row could be checked",
        ));
    }
    Ok(verified)
}

pub(super) fn sidecar_gate(model: &Model, prompt: &[i32], ctx: i32, n: usize) -> Result<MtpReport> {
    if prompt.len() < 2 {
        return Err(fail("the MTP gate needs a prompt of at least two tokens"));
    }
    let block_min = mtp_block_min(model);
    let gemma = model.family() == ModelFamily::Gemma4Vq;
    if n < block_min {
        return Err(fail(format!(
            "the MTP gate needs at least {block_min} tokens"
        )));
    }
    let buf = TokenBuffer::from_tokens(prompt.to_vec());
    let vocab = usize::try_from(model.vocab().n_vocab()).unwrap_or(0);
    let eos = model.token_eos();
    // The engine's switch reading (ds4_gemma4_knob_bool): 1, true or on.
    let exact = model.family() == ModelFamily::Gemma4Vq
        && matches!(
            std::env::var("DS4_GEMMA4_EXACT_PREFILL").as_deref(),
            Ok("1" | "true" | "on")
        );

    let sampler = crate::Sampler {
        temperature: MTP_TEMPERATURE,
        top_k: 0,
        top_p: MTP_TOP_P,
        min_p: 0.0,
    };
    let sampled_n = (n / 2).max(4);
    let replay = if matches!(
        model.family(),
        ModelFamily::Gemma4Vq
            | ModelFamily::Hy4
            | ModelFamily::Ernie55Vq
            | ModelFamily::NemochonkVq
            | ModelFamily::Glm54Vq
            | ModelFamily::Xing41Vq
            | ModelFamily::Qwen4Exp
    ) {
        Some((
            replay_verify_rows(model, &buf, ctx, n, crate::Sampler::GREEDY)?,
            replay_verify_rows(model, &buf, ctx, sampled_n, sampler)?,
        ))
    } else {
        None
    };

    let plain = mtp_plain_greedy(model, &buf, ctx, n)?;
    let cap = mtp_capture(model, &buf, ctx, n, eos)?;
    if replay.is_none() && plain != cap.ids {
        return Err(fail(format!(
            "drafting moved the greedy stream: plain {:?}, drafting {:?}",
            plain, cap.ids
        )));
    }

    let route = match replay {
        Some(_) => Route::Drafted { n, eos },
        None => Route::Plain,
    };
    let block = match cap.block {
        Some((frontier, tokens)) => {
            let budget = route.budget(tokens.len(), frontier as usize - prompt.len());
            let mut s = mtp_replay(model, &buf, ctx, frontier, route)?;
            let first = s.argmax();
            let accepted = s.eval_speculative_argmax(first, budget, eos)?;
            if accepted != tokens {
                return Err(fail(format!(
                    "the replayed block differs: {:?} against {:?}",
                    accepted, tokens
                )));
            }
            let logits = s.copy_logits(vocab)?;
            let mut history = prompt.to_vec();
            history.extend(&cap.ids[..frontier as usize - prompt.len()]);
            let rows = history.len();
            history.extend(&tokens);
            let (max_abs, rel_l2, pick, payload_equal) = mtp_compare(
                &mut s, &history, &cap.snap, &tokens, &logits, vocab, "block",
            )?;
            if !pick && (!gemma || exact) {
                return Err(fail("the block frontier moved its argmax"));
            }
            if exact && !payload_equal {
                return Err(fail("the exact path's block payloads differ"));
            }
            let mut stop = mtp_replay(model, &buf, ctx, frontier, route)?;
            let first = stop.argmax();
            // Keep a suffix behind the stop even for a one-proposal predictor.
            let stop_len = if tokens.len() > 2 && tokens[1] != tokens[0] {
                2
            } else {
                1
            };
            let stop_accepted =
                stop.eval_speculative_argmax(first, budget, tokens[stop_len - 1])?;
            if stop_accepted != tokens[..stop_len] {
                return Err(fail(format!(
                    "the stop round accepted {:?}, want {:?}",
                    stop_accepted,
                    &tokens[..stop_len]
                )));
            }
            let stop_logits = stop.copy_logits(vocab)?;
            let (stop_max_abs, stop_rel_l2, stop_pick, stop_payload_equal) = mtp_compare(
                &mut stop,
                &history[..rows + stop_len],
                &cap.snap,
                &tokens[..stop_len],
                &stop_logits,
                vocab,
                "stop",
            )?;
            if !stop_pick && (!gemma || exact) {
                return Err(fail("the stop frontier moved its argmax"));
            }
            if exact && !stop_payload_equal {
                return Err(fail("the exact path's stop payloads differ"));
            }
            Some(MtpBlock {
                frontier,
                tokens,
                max_abs,
                rel_l2,
                payload_equal,
                stop_accepted,
                stop_max_abs,
                stop_rel_l2,
                stop_payload_equal,
            })
        }
        None if gemma => {
            return Err(fail(format!(
                "no accepted block of {block_min} tokens to check a stop"
            )));
        }
        None => None,
    };

    let prefix_reuse = {
        // The kept prefix must land on the prefill grid, or the fresh and the
        // reused syncs run different chunk widths and the comparison measures
        // the chunk trade, not reuse (session_items' own rule). The exact
        // path is one row at a time, so any split is exact there.
        let probe = model.session(ctx)?;
        let grid = probe.host().prefill_cap as usize;
        drop(probe);
        let split = if exact {
            prompt.len() / 2
        } else if grid > 0 && prompt.len() > grid {
            (prompt.len() - 1) / grid * grid
        } else {
            0
        };
        if split >= 2 && split < prompt.len() {
            let mut s = model.session(ctx)?;
            s.sync(&TokenBuffer::from_tokens(prompt[..split].to_vec()))?;
            s.sync(&buf)?;
            let mut ids = Vec::with_capacity(n);
            let mut _counts = Vec::new();
            mtp_continue(&mut s, model, n, eos, &mut ids, &mut _counts, route)?;
            if ids != cap.ids {
                return Err(fail(
                    "the reused-prefix stream differs from the fresh stream",
                ));
            }
            Some(true)
        } else {
            None
        }
    };

    let mut s = model.session(ctx)?;
    s.sync(&buf)?;
    let half = n / 2;
    let mut head = Vec::new();
    let mut head_counts = Vec::new();
    mtp_continue(&mut s, model, half, eos, &mut head, &mut head_counts, route)?;
    let mut snap = SessionSnapshot::new()?;
    s.save_snapshot(&mut snap)?;
    let frontier_logits = if gemma {
        Some(s.copy_logits(vocab)?)
    } else {
        None
    };
    let continue_from_snapshot =
        |s: &mut Session<'_>, ids: &mut Vec<i32>, counts: &mut Vec<usize>| {
            // The hot and restored Gemma paths resume at the same arithmetic width.
            if gemma && ids.len() < n {
                let token = s.argmax();
                if !model.token_is_stop(token) {
                    s.eval(token)?;
                    ids.push(token);
                }
            }
            mtp_continue(s, model, n, eos, ids, counts, route)
        };
    let mut first = head.clone();
    let mut first_counts = head_counts.clone();
    continue_from_snapshot(&mut s, &mut first, &mut first_counts)?;
    let mut second = head.clone();
    let mut second_counts = head_counts.clone();
    s.load_snapshot(&snap)?;
    if let Some(logits) = frontier_logits {
        if s.copy_logits(vocab)? != logits {
            return Err(fail("the restored Gemma frontier logits differ"));
        }
    }
    continue_from_snapshot(&mut s, &mut second, &mut second_counts)?;
    if first != second {
        return Err(fail("the restored snapshot stream differs"));
    }
    if !gemma && first != cap.ids {
        return Err(fail("the snapshot stream differs from the fresh stream"));
    }

    let sampled_plain = mtp_plain_sampled(model, &buf, ctx, sampled_n, sampler)?;
    let (sampling_ids, sampling_counts) =
        mtp_spec_sampled(model, &buf, ctx, sampled_n, eos, sampler)?;
    if replay.is_none() && sampled_plain != sampling_ids {
        return Err(fail(format!(
            "sampled ids differ: plain {:?}, drafting {:?}",
            sampled_plain, sampling_ids
        )));
    }

    let verify_rows = replay.map(|(greedy_rows, sampled_rows)| TargetReplay {
        greedy_rows,
        sampled_rows,
        greedy_stream_equal: plain == cap.ids,
        sampled_stream_equal: sampled_plain == sampling_ids,
    });
    Ok(MtpReport {
        verify_rows,
        ids: cap.ids,
        counts: cap.counts,
        block,
        prefix_reuse,
        snapshot_restore: true,
        sampling_ids,
        sampling_counts,
    })
}
