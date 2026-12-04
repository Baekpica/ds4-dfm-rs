//! Teacher-forced target logits, with an optional Gemma assistant trial.
use ds4_core::{Backend, Model, ModelFamily, ModelOpenOption};
mod heldout;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(args.len() == 3 || args.len() == 5) {
        return Err("usage: gemma4_quality MODEL CASES.json OUTPUT.jsonl [MTP.gguf DRAFTS]".into());
    }
    let drafter = args.get(3).map(String::as_str);
    let drafts: i32 = args.get(4).map_or(Ok(0), |value| value.parse())?;
    if drafter.is_some() && drafts < 1 {
        return Err("the assistant needs a positive draft count".into());
    }
    let depth = [ModelOpenOption::MtpDraftTokens(drafts)];
    let model = Model::open_with_support_options(
        &args[0],
        Backend::Cuda,
        8,
        true,
        drafter,
        None,
        if drafter.is_some() { &depth } else { &[] },
    )?;
    if model.family() != ModelFamily::Gemma4Vq {
        return Err("Gemma-4 VQ release required".into());
    }
    heldout::score(model, &args[1], &args[2], usize::try_from(drafts)?)
}
