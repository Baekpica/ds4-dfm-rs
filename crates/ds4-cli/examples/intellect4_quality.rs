//! Teacher-forced logits on INTELLECT-4 held-out frontiers: `heldout` writes
//! the engine's NLL and top-1 beside the MXFP8 release's.
use ds4_core::{Backend, Model, Variant};
mod heldout;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, reference, output] = args.as_slice() else {
        return Err("usage: intellect4_quality MODEL CASES.json OUTPUT.jsonl".into());
    };
    let model = Model::open_configured(path, Backend::Cuda, 8, true, None, &[])?;
    if model.shape().variant != Variant::Intellect4 {
        return Err("INTELLECT-4 release required".into());
    }
    heldout::score(model, reference, output, 0)
}
