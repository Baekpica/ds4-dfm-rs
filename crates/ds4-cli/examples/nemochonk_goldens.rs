//! NemoChonk-Flash VQ against the release converter's forward goldens
//! (student.safetensors: p<k>.tokens, p<k>.top_ids and p<k>.top_logits per
//! position, from the BF16 reference forward of the same weights). The engine
//! differs by arithmetic noise, so the result is a top-1 share, a top-20
//! overlap and a KL over the golden top-20, not identity.
//!
//! Short prompts walk token by token (decode width); the 3,000-token prompt
//! arrives in chunks (prefill widths, and the indexer's top-k past 2,048 rows)
//! and then walks a few tokens.
//! Usage: nemochonk_goldens MODEL student.safetensors OUTPUT.jsonl
use ds4_core::{Backend, Model, ModelFamily, Session, TokenBuffer};
use serde_json::{json, Value};
use std::io::{BufWriter, Write};

const TOP: usize = 20;
const WALKED: usize = 3;
const CHUNKED: usize = 3;
const IMAGE: usize = 4;
// Frontiers of the chunked prompt, then the tokens walked after the last one.
const FRONTIERS: [usize; 5] = [127, 999, 2047, 2559, 2899];
const WALK_AFTER: usize = 32;

type Fail = Box<dyn std::error::Error>;

struct Goldens {
    header: Value,
    data: Vec<u8>,
}

impl Goldens {
    /// The safetensors container: an 8-byte header length, a JSON header, data.
    fn open(path: &str) -> Result<Self, Fail> {
        let bytes = std::fs::read(path)?;
        let n = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
        Ok(Self {
            header: serde_json::from_slice(&bytes[8..8 + n])?,
            data: bytes[8 + n..].to_vec(),
        })
    }

    fn words(&self, name: &str, dtype: &str) -> Result<impl Iterator<Item = [u8; 4]> + '_, Fail> {
        let t = &self.header[name];
        if t["dtype"] != dtype {
            return Err(format!("{name} is not {dtype}").into());
        }
        let at = |i: usize| t["data_offsets"][i].as_u64().map(|v| v as usize);
        let (a, b) = (at(0).ok_or("offsets")?, at(1).ok_or("offsets")?);
        Ok(self.data[a..b]
            .chunks_exact(4)
            .map(|w| w.try_into().unwrap()))
    }

    fn i32s(&self, name: &str) -> Result<Vec<i32>, Fail> {
        Ok(self.words(name, "I32")?.map(i32::from_le_bytes).collect())
    }

    fn f32s(&self, name: &str) -> Result<Vec<f32>, Fail> {
        Ok(self.words(name, "F32")?.map(f32::from_le_bytes).collect())
    }
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let peak = logits.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f64> = logits.iter().map(|&x| f64::from(x - peak).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

/// One position's logits against the golden top-20 of the same position.
fn compare(logits: &[f32], ids: &[i32], golden: &[f32]) -> Value {
    let mine: Vec<f32> = ids.iter().map(|&i| logits[i as usize]).collect();
    let floor = {
        let mut sorted = logits.to_vec();
        sorted.select_nth_unstable_by(TOP - 1, |a, b| b.total_cmp(a));
        sorted[TOP - 1]
    };
    let top1 = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map_or(0, |x| x.0);
    let (p, q) = (softmax(golden), softmax(&mine));
    let kl: f64 = p.iter().zip(&q).map(|(p, q)| p * (p / q).ln()).sum();
    let gap = mine
        .iter()
        .zip(golden)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    json!({
        "same_top1": top1 as i32 == ids[0],
        "overlap": mine.iter().filter(|&&x| x >= floor).count(),
        "kl": kl,
        "gap": gap,
    })
}

fn check(
    session: &mut Session,
    vocab: usize,
    g: &Goldens,
    k: usize,
    at: usize,
) -> Result<Value, Fail> {
    let logits = session.copy_logits(vocab)?;
    if !logits.iter().all(|x| x.is_finite()) {
        return Err("nonfinite logits".into());
    }
    let ids = g.i32s(&format!("p{k}.top_ids"))?;
    let golden = g.f32s(&format!("p{k}.top_logits"))?;
    let range = at * TOP..(at + 1) * TOP;
    Ok(compare(&logits, &ids[range.clone()], &golden[range]))
}

fn main() -> Result<(), Fail> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: nemochonk_goldens MODEL student.safetensors OUTPUT.jsonl".into());
    }
    let model = Model::open_configured(&args[0], Backend::Cuda, 8, true, None, &[])?;
    if model.family() != ModelFamily::NemochonkVq {
        return Err("NemoChonk-Flash VQ release required".into());
    }
    let goldens = Goldens::open(&args[1])?;
    let vocab = model.vocab().n_vocab() as usize;
    let mut out = BufWriter::new(std::fs::File::create(&args[2])?);
    let mut row = |mode: &str, k: usize, at: usize, mut v: Value| -> Result<(), Fail> {
        v["mode"] = json!(mode);
        v["prompt"] = json!(k);
        v["position"] = json!(at);
        Ok(writeln!(out, "{v}")?)
    };

    for k in 0..WALKED {
        let ids = goldens.i32s(&format!("p{k}.tokens"))?;
        let mut session = model.session(i32::try_from(ids.len())?)?;
        session.sync(&TokenBuffer::from_tokens(ids[..1].to_vec()))?;
        row("walk", k, 0, check(&mut session, vocab, &goldens, k, 0)?)?;
        for at in 1..ids.len() {
            session.eval(ids[at])?;
            row("walk", k, at, check(&mut session, vocab, &goldens, k, at)?)?;
        }

        // A one-chunk prompt has no earlier chunk boundary to resume from.
        let (&answer, prefix) = ids.split_last().ok_or("empty short fixture")?;
        let prompt = TokenBuffer::from_tokens(prefix.to_vec());
        session.invalidate();
        session.sync(&prompt)?;
        let saved = session.copy_logits(vocab)?;
        session.eval(answer)?;
        if session.last_plan(prefix).start as usize != prefix.len() {
            return Err("short resend lost the prompt checkpoint".into());
        }
        session.sync(&prompt)?;
        if session.copy_logits(vocab)? != saved {
            return Err("short resend lost the prompt logits".into());
        }
    }

    let ids = goldens.i32s(&format!("p{CHUNKED}.tokens"))?;
    let mut session = model.session(i32::try_from(ids.len())?)?;
    for at in FRONTIERS {
        session.sync(&TokenBuffer::from_tokens(ids[..=at].to_vec()))?;
        row(
            "chunk",
            CHUNKED,
            at,
            check(&mut session, vocab, &goldens, CHUNKED, at)?,
        )?;
    }
    let last = FRONTIERS[FRONTIERS.len() - 1];
    for at in last + 1..=last + WALK_AFTER {
        session.eval(ids[at])?;
        row(
            "walk",
            CHUNKED,
            at,
            check(&mut session, vocab, &goldens, CHUNKED, at)?,
        )?;
    }

    drop(session);
    let ids = goldens.i32s(&format!("p{IMAGE}.tokens"))?;
    let token_offset = ids
        .iter()
        .position(|&id| id == ds4_core::nemo_chat::IMG)
        .ok_or("missing image")?;
    let mut session = model.session(i32::try_from(ids.len())?)?;
    let image = ds4_core::VisionInput {
        data: include_bytes!("../../../tests/fixtures/nemochonk/bars.png"),
        token_offset: u32::try_from(token_offset)?,
    };
    let end = ids
        .iter()
        .rposition(|&id| id == ds4_core::nemo_chat::IMG)
        .ok_or("missing image")?
        + 1;
    session.sync_vision(&TokenBuffer::from_tokens(ids[..=end].to_vec()), &[image])?;
    row(
        "image",
        IMAGE,
        end,
        check(&mut session, vocab, &goldens, IMAGE, end)?,
    )?;
    for at in end + 1..ids.len() {
        session.eval(ids[at])?;
        row(
            "image",
            IMAGE,
            at,
            check(&mut session, vocab, &goldens, IMAGE, at)?,
        )?;
    }
    out.flush()?;
    Ok(())
}
