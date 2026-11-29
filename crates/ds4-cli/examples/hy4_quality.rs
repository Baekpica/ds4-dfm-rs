//! Teacher-forced logits on selected held-out frontiers. Each position is zero-based,
//! including the token already consumed. Output keeps each measured reference pair.
use ds4_core::{Backend, Model, ModelFamily, ModelOpenOption};
mod heldout;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(3..=5).contains(&args.len()) {
        return Err("usage: hy4_quality MODEL CASES.json OUTPUT.jsonl [DFLY2 [DRAFTS]]".into());
    }
    let (path, reference, output) = (&args[0], &args[1], &args[2]);
    let drafter = args.get(3).map(String::as_str);
    let drafts: usize = args.get(4).map_or(Ok(2), |d| d.parse())?;
    let depth = [ModelOpenOption::MtpDraftTokens(i32::try_from(drafts)?)];
    let model = Model::open_with_support_options(
        path,
        Backend::Cuda,
        8,
        true,
        drafter,
        None,
        if drafter.is_some() { &depth } else { &[] },
    )?;
    if model.family() != ModelFamily::Hy4 {
        return Err("Hy4 release required".into());
    }
    heldout::score(
        model,
        reference,
        output,
        if drafter.is_some() { drafts } else { 0 },
    )
}
