// Reuse the open weight owner, then allocate one fresh session per measurement.
use ds4_core::{Backend, Model, ModelOpenOption, TokenBuffer};
use serde_json::json;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    let [path, switch, order, drafts, context, length, output] = a.as_slice() else {
        return Err("MODEL SWITCH ORDER DRAFTS CTX TOKENS OUT".into());
    };
    let drafts = drafts.parse::<i32>()?;
    let n = context.parse::<usize>()?;
    let limit = length.parse::<usize>()?;
    let model = if drafts > 0 {
        Model::open_with_support_options(path, Backend::Cuda, 8, true, None, None,
            &[ModelOpenOption::MtpDraftTokens(drafts)])?
    } else {
        Model::open(path, Backend::Cuda, 8, false)?
    };
    let text = std::fs::read_to_string("speed-bench/promessi_sposi.txt")?;
    let corpus = model.tokenize_text(&text)?;
    let prompt = TokenBuffer::from_tokens(corpus.as_slice()[..n].to_vec());
    let eos = model.token_eos();
    let mut readings = Vec::new();
    let mut reference = None;
    for (i, mode) in order.chars().enumerate() {
        assert!(matches!(mode, '0' | '1'));
        std::env::set_var(switch, mode.to_string());
        let mut session = model.session((n + limit + 1).try_into()?)?;
        let start = Instant::now();
        session.sync(&prompt)?;
        let elapsed_prefill = start.elapsed().as_secs_f64();
        let vocab = model.vocab().n_vocab() as usize;
        let frontier = session.copy_logits(vocab)?;
        let mut tokens = Vec::new();
        let mut cycles = Vec::new();
        let start = Instant::now();
        while tokens.len() < limit {
            let first = session.argmax_excluding(eos);
            let accepted = if drafts > 0 {
                session.eval_speculative_argmax(first, (limit - tokens.len()) as i32, eos)?
            } else {
                session.eval(first)?;
                vec![first]
            };
            cycles.push(accepted.len());
            for token in accepted {
                if token == eos { break; }
                tokens.push(token);
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        let end = session.copy_logits(vocab)?;
        assert!(frontier.iter().chain(&end).all(|v| v.is_finite()));
        let as_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let signature = (as_bytes(&frontier), as_bytes(&end), tokens.clone(), cycles.clone());
        if i == 0 {
            std::fs::write(format!("{output}.frontier.f32"), &signature.0)?;
            std::fs::write(format!("{output}.end.f32"), &signature.1)?;
        }
        let exact = match &reference { None => true, Some(prior) => prior == &signature };
        if reference.is_none() { reference = Some(signature); }
        readings.push(json!({"sample": i, "mode": mode, "prefill": n as f64 / elapsed_prefill,
            "decode": tokens.len() as f64 / seconds, "exact": exact, "tokens": tokens, "cycles": cycles}));
        println!("{}",json!({"sample":i,"mode":mode,"decode":limit as f64/seconds,"exact":exact}));
    }
    std::fs::write(output, serde_json::to_vec(&readings)?)?;
    Ok(())
}
