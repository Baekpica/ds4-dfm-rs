//! NemoChonk prefill suite in one process: cold prompts, then appends to a
//! restored context (an agent turn's tool result). Prints CSV rows.
use ds4_core::{Backend, Model, ModelFamily, ModelOpenOption, SessionSnapshot, TokenBuffer};
use std::time::Instant;

fn list(arg: &str) -> Result<Vec<usize>, std::num::ParseIntError> {
    arg.split(',')
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 7 {
        return Err(
            "usage: nemochonk_prefill MODEL PROMPT CTX REPEAT COLD,.. BASE,.. ADD,..".into(),
        );
    }
    let (ctx, repeat) = (args[2].parse::<i32>()?, args[3].parse::<usize>()?);
    let (cold, bases, adds) = (list(&args[4])?, list(&args[5])?, list(&args[6])?);
    let model = Model::open_configured(
        &args[0],
        Backend::Cuda,
        8,
        false,
        None,
        &[ModelOpenOption::MtpDraftTokens(3)],
    )?;
    if model.family() != ModelFamily::NemochonkVq {
        return Err("NemoChonk-Flash VQ release required".into());
    }
    let ids = model.vocab().encode_bytes(&std::fs::read(&args[1])?);
    let prefix = |n: usize| TokenBuffer::from_tokens(ids[..n].to_vec());
    let mut session = model.session(ctx)?;
    let mut timed = |session: &mut ds4_core::Session<'_>, kind: &str, from: usize, to: usize| {
        // An idle gap marks each measurement in a Systems trace.
        std::thread::sleep(std::time::Duration::from_millis(300));
        let t0 = Instant::now();
        session.sync(&prefix(to)).map_err(|e| e.to_string())?;
        let sec = t0.elapsed().as_secs_f64();
        println!(
            "{kind},{from},{},{sec:.4},{:.2}",
            to - from,
            (to - from) as f64 / sec
        );
        Ok::<(), String>(())
    };
    println!("kind,ctx,added,sec,tok_s");

    // Lazy allocation and first launches land here, untimed.
    session.sync(&prefix(4096))?;
    for &n in &cold {
        for _ in 0..repeat {
            session.invalidate();
            timed(&mut session, "cold", 0, n)?;
        }
    }
    let mut snapshot = SessionSnapshot::new()?;
    for &base in &bases {
        session.invalidate();
        timed(&mut session, "base", 0, base)?;
        session.save_snapshot(&mut snapshot)?;
        for &add in &adds {
            for _ in 0..repeat {
                session.load_snapshot(&snapshot)?;
                timed(&mut session, "append", base, base + add)?;
            }
        }
    }
    Ok(())
}
