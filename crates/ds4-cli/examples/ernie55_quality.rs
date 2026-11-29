use ds4_core::{Backend, Model, ModelFamily, ModelOpenOption};
mod heldout;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: ernie55_quality MODEL CASES.json OUTPUT.jsonl [DRAFTS]".into());
    }
    let drafts = args.get(3).map_or(Ok(1), |d| d.parse::<i32>())?;
    let model = Model::open_with_support_options(
        &args[0],
        Backend::Cuda,
        8,
        true,
        None,
        None,
        &[ModelOpenOption::MtpDraftTokens(drafts)],
    )?;
    if model.family() != ModelFamily::Ernie55Vq {
        return Err("ERNIE Preview release required".into());
    }
    heldout::score(model, &args[1], &args[2], usize::try_from(drafts)?)
}
