use ds4_core::{Backend, Model, ModelFamily, ModelOpenOption};
mod heldout;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: xing41_quality MODEL CASES.json OUTPUT.jsonl".into());
    }
    let model = Model::open_configured(
        &args[0],
        Backend::Cuda,
        8,
        true,
        None,
        &[ModelOpenOption::MtpDraftTokens(1)],
    )?;
    if model.family() != ModelFamily::Xing41Vq {
        return Err("Xing4.1 Preview release required".into());
    }
    heldout::score(model, &args[1], &args[2], 0)
}
