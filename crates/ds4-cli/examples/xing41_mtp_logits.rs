//! Dump aligned full-vocabulary target and layer-45 rows on a committed token-ID prefix.
use ds4_core::{Backend, Model, ModelOpenOption, TokenBuffer};
use serde_json::json;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

fn dump(dir: &Path, name: &str, values: &[f32]) -> Result<(), Box<dyn Error>> {
    let mut out = BufWriter::new(File::create_new(dir.join(name))?);
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: xing41_mtp_logits MODEL_DIR TOKEN_IDS.json NEW_OUTPUT_DIR".into());
    }
    if std::env::var("DS4_XING41_VERIFY_MTP").as_deref() != Ok("1") {
        return Err("set DS4_XING41_VERIFY_MTP=1 to map the predictor at open".into());
    }
    let ids: Vec<i32> = serde_json::from_slice(&fs::read(&args[1])?)?;
    if !(2..=1_048_576).contains(&ids.len()) || ids.iter().any(|id| !(0..131_072).contains(id)) {
        return Err("expected 2..1048576 tokens from the 131072-token vocabulary".into());
    }
    let output = Path::new(&args[2]);
    if output.exists() {
        return Err("output directory already exists".into());
    }
    let model = Model::open_configured(
        &args[0],
        Backend::Cuda,
        0,
        true,
        None,
        &[ModelOpenOption::MtpDraftTokens(1)],
    )?;
    let count = ids.len();
    let mut session = model.session(count as i32)?;
    let tokens = TokenBuffer::from_tokens(ids);
    session.sync(&tokens)?;
    let target = session.copy_logits(131_072)?;
    let mtp = session.xing41_mtp_logits()?;
    fs::create_dir(output)?;
    let mut ids = BufWriter::new(File::create_new(output.join("ids.i32le"))?);
    for id in tokens.as_slice() {
        ids.write_all(&id.to_le_bytes())?;
    }
    ids.flush()?;
    dump(output, "target.f32le", &target)?;
    dump(output, "mtp.f32le", &mtp)?;
    let top = |row: &[f32]| {
        row.iter()
            .enumerate()
            .fold(0usize, |best, (i, &x)| if x > row[best] { i } else { best })
    };
    let report = json!({
        "tokens": count,
        "target_position": count-1,
        "mtp_rotary_position": count-2,
        "predicted_position": count,
        "vocab": target.len(),
        "target_top1": top(&target),
        "mtp_top1": top(&mtp),
    });
    let text = serde_json::to_string_pretty(&report)?;
    fs::write(output.join("frontier.json"), &text)?;
    println!("{text}");
    Ok(())
}
