//! Ling-3.1 MTP losslessness: greedy generation through drafts and batched
//! verify, then a plain one-row decode teacher-forced on the same tokens.
//! Verify rows round differently from one-row decode, so the gate compares
//! against this host's floor: the same tokens prefilled in blocks of the
//! verify width, no drafts. At each scored step it takes the KL of the
//! decode's distribution from a path's; the verify path's worst must stay
//! within the floor's. A broken KDA or draft-row rollback moves every later
//! step. Token gaps (decode's top logit minus the path's choice) are reported.
//! Usage: ling31_mtp_gate MODEL FIXTURE_JSON DRAFTS [OUTPUT_TOKENS]
use ds4_core::{Backend, Model, ModelFamily, ModelOpenOption, Session, TokenBuffer};
use serde_json::{json, Value};
use std::io::Write;

type Error = Box<dyn std::error::Error>;
// Logits a path produced, by generated step.
type Scored = Vec<(usize, Vec<f32>)>;

const CONTEXT: i32 = 4096;
const DEFAULT_OUTPUT: usize = 192;

// A path's worst step against the one-row decode.
#[derive(Clone, Copy, Default)]
struct Worst {
    gap: f32,
    kl: f64,
}

fn ids(value: &Value) -> Result<Vec<i32>, Error> {
    let list = value.as_array().ok_or("expected a token list")?;
    list.iter()
        .map(|v| {
            v.as_i64()
                .map(|t| t as i32)
                .ok_or_else(|| "bad token".into())
        })
        .collect()
}

// KL(decode || path) of the two softmax distributions; padded vocabulary
// rows carry masked logits and drop out.
fn kl(decode: &[f32], path: &[f32]) -> f64 {
    let log_z = |l: &[f32]| {
        let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        max + l.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln()
    };
    let (zd, zp) = (log_z(decode), log_z(path));
    decode.iter().zip(path).fold(0f64, |sum, (&d, &p)| {
        let lp = d as f64 - zd;
        let p_d = lp.exp();
        if p_d == 0.0 {
            return sum;
        }
        sum + p_d * (lp - (p as f64 - zp))
    })
}

// Drafts + batched verify, as ds4/ds4-server generate greedily. Each call
// leaves the logits of its last kept verify row: the next step's.
fn speculate(
    model: &Model,
    prompt: &TokenBuffer,
    limit: usize,
) -> Result<(Vec<i32>, Scored, usize), Error> {
    let vocab = model.vocab().n_vocab() as usize;
    let (mut tokens, mut scored, mut calls) = (Vec::new(), Scored::new(), 0usize);
    let mut session = model.session(CONTEXT)?;
    session.sync(prompt)?;
    while tokens.len() < limit {
        let token = session.argmax();
        if model.token_is_stop(token) {
            break;
        }
        let left = (limit - tokens.len()) as i32;
        tokens.extend(session.eval_speculative_argmax(token, left, model.token_eos())?);
        calls += 1;
        scored.push((tokens.len(), session.copy_logits(vocab)?));
    }
    Ok((tokens, scored, calls))
}

// Each step's argmax and logits when the history is prefilled `width` rows
// at a time: step t is a block end in exactly one of `width` offsets.
fn blocked(
    model: &Model,
    prompt: &[i32],
    tokens: &[i32],
    width: usize,
) -> Result<(Vec<i32>, Scored), Error> {
    let vocab = model.vocab().n_vocab() as usize;
    let mut chosen = vec![0; tokens.len()];
    let mut scored = Scored::new();
    for offset in 0..width.min(tokens.len()) {
        let mut session = model.session(CONTEXT)?;
        for step in (offset..tokens.len()).step_by(width) {
            let history = [prompt, &tokens[..step]].concat();
            session.sync(&TokenBuffer::from_tokens(history))?;
            chosen[step] = session.argmax();
            scored.push((step, session.copy_logits(vocab)?));
        }
    }
    scored.sort_by_key(|(step, _)| *step);
    Ok((chosen, scored))
}

// One-row decode on `tokens` scores every path: the gap below its top logit
// of the path's choice, and the path's logits wherever it has them.
fn compare(
    session: &mut Session,
    vocab: usize,
    tokens: &[i32],
    paths: &[(&[i32], &Scored)],
) -> Result<Vec<Worst>, Error> {
    let mut worst = vec![Worst::default(); paths.len()];
    let mut next = vec![0usize; paths.len()];
    for (step, &token) in tokens.iter().enumerate() {
        let logits = session.copy_logits(vocab)?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for (i, (chosen, scored)) in paths.iter().enumerate() {
            worst[i].gap = worst[i].gap.max(max - logits[chosen[step] as usize]);
            let Some((at, path)) = scored.get(next[i]) else {
                continue;
            };
            if *at != step {
                continue;
            }
            worst[i].kl = worst[i].kl.max(kl(&logits, path));
            next[i] += 1;
        }
        session.eval(token)?;
    }
    Ok(worst)
}

fn main() -> Result<(), Error> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: ling31_mtp_gate MODEL FIXTURE_JSON DRAFTS [OUTPUT_TOKENS]".into());
    }
    let fixture: Value = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let drafts: i32 = args[2].parse()?;
    let limit = args
        .get(3)
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(DEFAULT_OUTPUT);
    let options = [ModelOpenOption::MtpDraftTokens(drafts)];
    let model =
        Model::open_with_support_options(&args[0], Backend::Cuda, 8, true, None, None, &options)?;
    if model.family() != ModelFamily::Ling31Vq {
        return Err("this gate requires the Ling-3.1 VQ release".into());
    }
    let vocab = model.vocab().n_vocab() as usize;
    let width = drafts.max(0) as usize + 1;
    let (mut total, mut calls) = (0usize, 0usize);
    let (mut mtp, mut floor) = (Worst::default(), Worst::default());
    for case in fixture["cases"].as_array().ok_or("fixture needs cases")? {
        let id = case["id"].as_str().ok_or("case needs id")?;
        let prompt = TokenBuffer::from_tokens(ids(&case["prompt_ids"])?);
        let (tokens, scored, verifies) = speculate(&model, &prompt, limit)?;
        let (floor_ids, floor_scored) = blocked(&model, prompt.as_slice(), &tokens, width)?;

        let mut session = model.session(CONTEXT)?;
        session.sync(&prompt)?;
        let paths: [(&[i32], &Scored); 2] = [(&tokens, &scored), (&floor_ids, &floor_scored)];
        let found = compare(&mut session, vocab, &tokens, &paths)?;
        drop(session);

        total += tokens.len();
        calls += verifies;
        mtp = Worst {
            gap: mtp.gap.max(found[0].gap),
            kl: mtp.kl.max(found[0].kl),
        };
        floor = Worst {
            gap: floor.gap.max(found[1].gap),
            kl: floor.kl.max(found[1].kl),
        };
        println!(
            "{}",
            json!({"id": id, "tokens": tokens.len(), "speculative_calls": verifies,
                "tokens_per_call": tokens.len() as f64 / verifies.max(1) as f64,
                "max_gap": found[0].gap, "floor_gap": found[1].gap,
                "kl": found[0].kl, "floor_kl": found[1].kl})
        );
        std::io::stdout().flush()?;
    }
    println!(
        "{}",
        json!({"drafts": drafts, "tokens": total, "speculative_calls": calls,
            "tokens_per_call": total as f64 / calls.max(1) as f64, "max_gap": mtp.gap,
            "floor_gap": floor.gap, "kl": mtp.kl, "floor_kl": floor.kl})
    );
    if mtp.kl > floor.kl {
        return Err(format!("verify KL {} beyond the {} floor", mtp.kl, floor.kl).into());
    }
    Ok(())
}
