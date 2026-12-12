use ds4_core::{Backend, Model, TokenBuffer};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [model, output] = args.as_slice() else {
        return Err("MODEL OUTPUT".into());
    };
    let model = Model::open(model, Backend::Cuda, 8, false)?;
    let vocab = model.vocab().n_vocab() as usize;
    let text = fs::read_to_string("speed-bench/promessi_sposi.txt")?;
    let corpus = model.tokenize_text(&text)?;
    let data: Value = serde_json::from_slice(&fs::read(
        "tests/fixtures/ling32/evaluation-token-ids.json",
    )?)?;
    let cases = data["cases"].as_array().ok_or("cases")?;
    let mut records = Vec::new();
    for (mode, chunk, segment) in [
        ("baseline", "4096", "0"),
        ("candidate", "4096", "1"),
        ("chunk", "2048", "0"),
        ("small", "1024", "0"),
    ] {
        std::env::set_var("DS4_LING31_PREFILL_CHUNK", chunk);
        std::env::set_var("DS4_LING32_WIDE_K", segment);
        for (id, prefix) in [
            ("held_ko", 12_288),
            ("held_code", 16_384),
            ("held_math", 24_576),
            ("corpus", 65_536),
        ] {
            let mut prompt = corpus.as_slice()[..prefix].to_vec();
            let targets: Vec<i32> = if id == "corpus" {
                corpus.as_slice()[prefix..prefix + 128].to_vec()
            } else {
                let case = cases.iter().find(|c| c["id"] == id).ok_or(id)?;
                let prompt_ids: Vec<i32> = serde_json::from_value(case["prompt_ids"].clone())?;
                prompt.extend(prompt_ids);
                serde_json::from_value(case["target_ids"].clone())?
            };
            let mut session = model.session((prompt.len() + targets.len() + 1).try_into()?)?;
            session.sync(&TokenBuffer::from_tokens(prompt))?;
            let mut scores = Vec::new();
            let mut top1 = Vec::new();
            for &token in &targets {
                let logits = session.copy_logits(vocab)?;
                if logits.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite logits".into());
                }
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let normalizer: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
                scores.push(max + normalizer.ln() - logits[token as usize] as f64);
                top1.push(session.argmax());
                session.eval(token)?;
            }
            records.push(json!({"mode":mode,"case":id,"prefix":prefix,"nll":scores,"top1":top1}));
            fs::write(Path::new(output), serde_json::to_vec(&records)?)?;
            println!("{mode} {id} {}", targets.len());
        }
    }
    Ok(())
}
