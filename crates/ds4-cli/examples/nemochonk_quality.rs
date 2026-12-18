use ds4_core::{Backend, Model, ModelFamily, ModelOpenOption};
mod heldout;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: nemochonk_quality MODEL CASES.json OUTPUT.jsonl DRAFTS".into());
    }
    let drafts: usize = args[3].parse()?;
    let model = Model::open_configured(
        &args[0],
        Backend::Cuda,
        8,
        true,
        None,
        &[ModelOpenOption::MtpDraftTokens(drafts.max(1) as i32)],
    )?;
    if model.family() != ModelFamily::NemochonkVq {
        return Err("NemoChonk-Flash VQ release required".into());
    }
    heldout::score(model, &args[1], &args[2], drafts)
}
