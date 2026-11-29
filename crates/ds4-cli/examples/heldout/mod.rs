//! Teacher-forced logits after zero-based held-out frontiers.
use ds4_core::{Model, Sampler, TokenBuffer};
use serde_json::{json, Value};
use std::io::{BufWriter, Write};

pub fn score(
    model: Model,
    reference: &str,
    output: &str,
    drafts: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let cases: Value = serde_json::from_reader(std::fs::File::open(reference)?)?;
    let cases = cases.as_array().ok_or("expected an array of cases")?;
    let mut writer = BufWriter::new(std::fs::File::create(output)?);
    for case in cases {
        let ids: Vec<i32> = serde_json::from_value(case["ids"].clone())?;
        let positions = case["positions"]
            .as_array()
            .ok_or("missing teacher positions")?;
        let mut session = model.session(i32::try_from(ids.len())?)?;
        let mut consumed = 0;
        for reference in positions {
            let at = usize::try_from(reference["position"].as_u64().ok_or("missing position")?)?;
            if at + 1 >= ids.len() || at + 1 <= consumed {
                return Err("invalid teacher frontier".into());
            }
            let (mut verify_rows, mut accepted) = (0, 0);
            if at == consumed && consumed != 0 && (drafts > 1 || model.drafter_path().is_some()) {
                verify_rows = (ids.len() - at).min(drafts + 1);
                // The trial's own prefix (teacher token plus matching drafts)
                // measures draft acceptance on fixed text; only the teacher
                // token is committed.
                let kept = session.eval_speculative(
                    ids[at],
                    verify_rows as i32,
                    model.token_eos(),
                    Sampler::GREEDY,
                    &mut 0,
                    &mut |prefix| {
                        accepted = prefix.len();
                        1
                    },
                )?;
                if kept != [ids[at]] {
                    return Err("verify did not commit the teacher token".into());
                }
            } else if at == consumed && consumed != 0 {
                session.eval(ids[at])?;
            } else {
                session.sync(&TokenBuffer::from_tokens(ids[..=at].to_vec()))?;
            }
            consumed = at + 1;
            let logits = session.copy_logits(model.vocab().n_vocab() as usize)?;
            if !logits.iter().all(|x| x.is_finite()) {
                return Err("nonfinite target logits".into());
            }
            let (top1, &peak) = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .ok_or("empty logits")?;
            let lse = f64::from(peak)
                + logits
                    .iter()
                    .map(|&x| f64::from(x - peak).exp())
                    .sum::<f64>()
                    .ln();
            let next = usize::try_from(ids[at + 1])?;
            let nll = lse - f64::from(*logits.get(next).ok_or("next token out of range")?);
            let row = json!({"case":case["case"],"position":at,"token":ids[at+1],"nll":nll,"top1":top1,
                "verify_rows":verify_rows,"accepted":accepted,"teacher_nll":reference["nll"],"teacher_top1":reference["top1"]});
            serde_json::to_writer(&mut writer, &row)?;
            writeln!(writer)?;
        }
        writer.flush()?;
    }
    Ok(())
}
