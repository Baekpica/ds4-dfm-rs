//! Ling-3.2 and 3.3 VQ against the release converter's logit goldens: each
//! case's exact prefix ids (and media frames) in, the trunk's next-token logits
//! out, compared with the packed model's reference forward (hvq-topk.json).
//! A BF16 reference and this engine differ by arithmetic noise, so the gate is
//! a top-k overlap and a logit band, not identity.
//! With the vision goldens, the frames' patch rows and the processor's prompt
//! expansion must also match exactly.
//! Usage: ling32_goldens MODEL GOLDEN_DIR [VISION_GOLDENS]
//!        ling32_goldens MODEL ROWS.safetensors SUITE INPUTS.safetensors [LAST_ROW]
//! (GOLDEN_DIR: manifest.json, inputs.safetensors, hvq-topk.json, frames/;
//! VISION_GOLDENS: goldens.safetensors beside goldens.json; ROWS: SUITE.rows,
//! .top_ids, .top_logits and .logsumexp of one text row, INPUTS: its
//! SUITE.input_ids. The session grows through the rows in order.)
use ds4_core::ling32_media::{self, Norm, Visual, PATCH_VALUES};
use ds4_core::{Backend, Model, ModelFamily, TokenBuffer};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

const CONTEXT: i32 = 8192;
const TOP: usize = 20;
// Golden top-20 ids the engine must also rank in its top 20, and the largest
// logit gap on them. On en_chat_think the engine's own FP8-to-BF16 latent
// switch moves those logits by up to 2.7; the golden gap is 1.25.
const MIN_OVERLAP: usize = 15;
const LOGIT_BAND: f32 = 2.0;
// Median KL of a long row's prefixes, and the KL that only one in ten may pass.
const ROW_KL: f64 = 0.03;
const ROW_KL_TAIL: f64 = 0.5;

type Tensors = HashMap<String, (String, Vec<usize>, Vec<u8>)>;

/// The safetensors container: an 8-byte header length, a JSON header, data.
fn safetensors(path: &Path) -> Result<Tensors, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let n = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n])?;
    let data = &bytes[8 + n..];
    let mut out = HashMap::new();
    for (name, t) in header.as_object().ok_or("bad header")? {
        if name == "__metadata__" {
            continue;
        }
        let range = t["data_offsets"].as_array().ok_or("offsets")?;
        let (a, b) = (
            range[0].as_u64().ok_or("a")? as usize,
            range[1].as_u64().ok_or("b")? as usize,
        );
        let shape = t["shape"].as_array().ok_or("shape")?;
        let shape = shape
            .iter()
            .map(|d| d.as_u64().unwrap_or(0) as usize)
            .collect();
        let dtype = t["dtype"].as_str().ok_or("dtype")?.to_owned();
        out.insert(name.clone(), (dtype, shape, data[a..b].to_vec()));
    }
    Ok(out)
}

fn i32s(t: &Tensors, name: &str) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
    let (dtype, _, bytes) = t.get(name).ok_or_else(|| format!("missing {name}"))?;
    if dtype != "I32" {
        return Err(format!("{name} is {dtype}").into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn bytes<'a>(
    t: &'a Tensors,
    name: &str,
    dtype: &str,
) -> Result<(&'a [usize], &'a [u8]), Box<dyn std::error::Error>> {
    let (d, shape, bytes) = t.get(name).ok_or_else(|| format!("missing {name}"))?;
    if d != dtype {
        return Err(format!("{name} is {d}").into());
    }
    Ok((shape, bytes))
}

fn i64s(t: &Tensors, name: &str) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
    let (_, b) = bytes(t, name, "I64")?;
    Ok(b.chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as i32)
        .collect())
}

/// A C-order uint8 `.npy`: magic, version, header length, dict, data.
fn npy(path: &Path) -> Result<(Vec<usize>, Vec<u8>), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let (len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (u32::from_le_bytes(bytes[8..12].try_into()?) as usize, 12),
    };
    let header = std::str::from_utf8(&bytes[start..start + len])?;
    if !header.contains("'|u1'") || header.contains("'fortran_order': True") {
        return Err(format!("{} is not C-order uint8", path.display()).into());
    }
    let shape = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or("npy shape")?;
    let shape = shape
        .split(',')
        .filter_map(|d| d.trim().parse().ok())
        .collect();
    Ok((shape, bytes[start + len..].to_vec()))
}

/// Resized THWC frames as the server packs them; a video's times are the
/// golden row's printed seconds.
fn visual(frames: &[u8], shape: &[usize], times: Option<Vec<f64>>) -> Visual {
    let (h, w) = (shape[1] as u32, shape[2] as u32);
    let mut packed = frames
        .chunks_exact((h * w * 3) as usize)
        .map(|f| ling32_media::pack(f, h, w));
    let mut pairs = Vec::new();
    while let Some(first) = packed.next() {
        pairs.push((first, packed.next()));
    }
    Visual {
        timestamps: times.unwrap_or_default(),
        pairs,
        grid_h: h / 16,
        grid_w: w / 16,
        id: 0,
    }
}

/// Seconds printed in a row's `<t.t seconds>` markers.
fn times(text: &str) -> Vec<f64> {
    text.split('<')
        .filter_map(|s| s.split_once(" seconds>")?.0.parse().ok())
        .collect()
}

/// A golden row before the processor's expansion: one placeholder per
/// still (its trailing `\n` dropped) and per video.
fn collapse(ids: &[i32]) -> Vec<i32> {
    const IMAGE_PAD: i32 = 157_157;
    const VIDEO_PAD: i32 = 156_909;
    const VISION_END: i32 = 157_159;
    const VIDEO_START: i32 = 157_160;
    const VIDEO_END: i32 = 157_161;
    let mut out = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        let id = ids[i];
        out.push(id);
        i += 1;
        if id == IMAGE_PAD {
            while ids[i] == IMAGE_PAD {
                i += 1;
            }
            out.push(VISION_END);
            i += 2;
        } else if id == VIDEO_START {
            out.extend([VIDEO_PAD, VIDEO_END]);
            while ids[i] != VIDEO_END {
                i += 1;
            }
            i += 1;
        }
    }
    out
}

/// Exact host checks on the vision goldens: patch rows per frame pair
/// against `pixel_values` ([C, t, 16, 16] rows), and each row's expansion.
fn vision_checks(model: &Model, path: &Path) -> Result<bool, Box<dyn std::error::Error>> {
    let t = safetensors(path)?;
    let meta: Value = serde_json::from_slice(&std::fs::read(path.with_file_name("goldens.json"))?)?;
    let mut visuals = HashMap::new();
    let mut pass = true;
    for case in meta["cases"].as_array().ok_or("goldens.json cases")? {
        let name = case["name"].as_str().unwrap_or("");
        let (shape, frames) = bytes(&t, &format!("{name}.frames"), "U8")?;
        let video = case["kind"] == "video";
        let v = visual(
            frames,
            shape,
            video.then(|| times(case["row_text"].as_str().unwrap_or(""))),
        );
        let (_, want) = bytes(&t, &format!("{name}.pixel_values"), "F32")?;
        let table = ling32_media::norm_table(if video { Norm::Video } else { Norm::Image });
        let rows = (v.grid_h * v.grid_w) as usize;
        let mut mismatch = 0usize;
        for (p, (first, second)) in v.pairs.iter().enumerate() {
            let frames = [first, second.as_ref().unwrap_or(first)];
            for r in 0..rows {
                for (c, f) in (0..3).flat_map(|c| (0..2).map(move |f| (c, f))) {
                    let ours = &frames[f][r * PATCH_VALUES + c * 256..][..256];
                    let at = ((p * rows + r) * 2 * PATCH_VALUES + (c * 2 + f) * 256) * 4;
                    let golden = want[at..at + 1024].chunks_exact(4);
                    mismatch += ours
                        .iter()
                        .zip(golden)
                        .filter(|(&a, b)| table[c][a as usize].to_le_bytes() != **b)
                        .count();
                }
            }
        }
        visuals.insert(name.to_owned(), v);
        pass &= mismatch == 0;
        println!("{}", json!({"vision": name, "pixel_mismatch": mismatch}));
    }
    let mut rows: Vec<(String, Vec<String>)> = meta["cases"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| {
            (
                c["name"].as_str().unwrap_or("").to_owned(),
                vec![c["name"].as_str().unwrap_or("").to_owned()],
            )
        })
        .collect();
    for (name, row) in meta["rows"].as_object().into_iter().flatten() {
        let media = row["media"].as_array().into_iter().flatten();
        rows.push((
            name.clone(),
            media
                .map(|m| m["name"].as_str().unwrap_or("").to_owned())
                .collect(),
        ));
    }
    for (name, media) in rows {
        let want = i64s(&t, &format!("{name}.input_ids"))?;
        let refs = media
            .iter()
            .map(|m| visuals.get(m).ok_or("unknown media"))
            .collect::<Result<Vec<_>, _>>()?;
        let ours = ling32_media::expand(&collapse(&want), &refs, |text| {
            model
                .tokenize_text(text)
                .map(|ids| ids.as_slice().to_vec())
                .map_err(|e| e.message)
        })?;
        let runs = ling32_media::runs(&ours, &refs)
            .map(|r| r.len())
            .map_err(|e| e.to_string());
        pass &= ours == want && runs.is_ok();
        println!(
            "{}",
            json!({"vision_row": name, "ids_equal": ours == want, "runs": runs})
        );
    }
    Ok(pass)
}

/// One reference position: its best ids with their logits, and the log partition.
struct Golden {
    ids: Vec<usize>,
    logits: Vec<f32>,
    logsumexp: f64,
}

/// One comparison: within the bands, the same best id, the golden ids' KL.
struct Score {
    pass: bool,
    top1: bool,
    kl: f64,
}

fn compare(name: &str, logits: &[f32], want: &Golden) -> Score {
    let ours = top(logits, TOP);
    let overlap = want.ids.iter().filter(|id| ours.contains(id)).count();
    let gap = want
        .ids
        .iter()
        .zip(&want.logits)
        .map(|(&id, &l)| (logits[id] - l).abs())
        .fold(0f32, f32::max);
    // Log-partition shift: the softmax is invariant to it, a real
    // arithmetic gap is not.
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max
        + logits
            .iter()
            .map(|&v| (v as f64 - max).exp())
            .sum::<f64>()
            .ln();
    // The golden ids' share of KL(reference | engine).
    let kl: f64 = want
        .ids
        .iter()
        .zip(&want.logits)
        .map(|(&id, &l)| {
            let (p, q) = (l as f64 - want.logsumexp, logits[id] as f64 - lse);
            p.exp() * (p - q)
        })
        .sum();
    let pass = overlap >= MIN_OVERLAP && gap <= LOGIT_BAND;
    println!(
        "{}",
        json!({"case": name, "pass": pass, "overlap": overlap, "max_logit_gap": gap,
            "top1": ours[0] == want.ids[0], "kl_top20": kl, "logsumexp": [lse, want.logsumexp],
            "golden": want.ids.iter().zip(&want.logits)
                .map(|(&id, &l)| (id, l, logits[id])).collect::<Vec<_>>(),
            "ours": ours.iter().map(|&i| (i, logits[i])).collect::<Vec<_>>()})
    );
    Score {
        pass,
        top1: ours[0] == want.ids[0],
        kl,
    }
}

fn f32s(t: &Tensors, name: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let (_, b) = bytes(t, name, "F32")?;
    Ok(b.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

/// Goldens after chosen rows of one long text row. The logit band catches ids
/// no sampler would reach, so the rows pass on their KL and best ids. Single
/// rows sit on an edge: Ling-3.3's row 2,044 is 0.005 from its golden or, with
/// chunks of 1,536 rows instead of 4,096, 2.9. The median and the share of
/// such rows judge the engine, not their mean.
fn row_checks(model: &Model, args: &[String]) -> Result<bool, Box<dyn std::error::Error>> {
    let (golden, suite) = (safetensors(Path::new(&args[1]))?, &args[2]);
    let ids = i32s(
        &safetensors(Path::new(&args[3]))?,
        &format!("{suite}.input_ids"),
    )?;
    let last = args
        .get(4)
        .map_or(Ok(ids.len() - 1), |v| v.parse::<usize>())?;
    let rows = i32s(&golden, &format!("{suite}.rows"))?;
    let top_ids = i32s(&golden, &format!("{suite}.top_ids"))?;
    let top_logits = f32s(&golden, &format!("{suite}.top_logits"))?;
    let logsumexp = f32s(&golden, &format!("{suite}.logsumexp"))?;
    let context = (last + 1).min(ids.len());
    let mut session = model.session(context as i32)?;
    let (mut same, mut kl) = (0usize, Vec::new());
    for (i, &row) in rows.iter().enumerate().filter(|(_, &r)| r as usize <= last) {
        let started = std::time::Instant::now();
        session.sync(&TokenBuffer::from_tokens(ids[..=row as usize].to_vec()))?;
        let logits = session.copy_logits(model.vocab().n_vocab() as usize)?;
        let want = Golden {
            ids: top_ids[i * TOP..][..TOP]
                .iter()
                .map(|&v| v as usize)
                .collect(),
            logits: top_logits[i * TOP..][..TOP].to_vec(),
            logsumexp: logsumexp[i] as f64,
        };
        let score = compare(&format!("{suite}.{row}"), &logits, &want);
        same += usize::from(score.top1);
        kl.push(score.kl);
        eprintln!("{suite}.{row}: {:.1} s", started.elapsed().as_secs_f64());
    }
    let count = kl.len();
    if count == 0 {
        return Ok(false);
    }
    kl.sort_by(f64::total_cmp);
    let (median, mean) = (kl[count / 2], kl.iter().sum::<f64>() / count as f64);
    let tail = kl.iter().filter(|&&v| v > ROW_KL_TAIL).count();
    println!(
        "{}",
        json!({"rows": count, "top1": same, "median_kl_top20": median, "mean_kl_top20": mean, "tail": tail})
    );
    Ok(same * 10 >= count * 8 && median <= ROW_KL && tail * 10 <= count)
}

fn top(logits: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    ids.truncate(k);
    ids
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(2..=5).contains(&args.len()) {
        return Err("usage: ling32_goldens MODEL GOLDEN_DIR [VISION_GOLDENS]".into());
    }
    if args.len() > 3 {
        let model = Model::open(&args[0], Backend::Cuda, 8, true)?;
        if !row_checks(&model, &args)? {
            return Err("golden comparison failed".into());
        }
        println!("LING32_GOLDENS_PASS");
        return Ok(());
    }
    let dir = Path::new(&args[1]);
    let manifest: Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?;
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("hvq-topk.json"))?)?;
    let inputs = safetensors(&dir.join("inputs.safetensors"))?;
    let model = Model::open(&args[0], Backend::Cuda, 8, true)?;
    if model.family() != ModelFamily::Ling31Vq {
        return Err("this receipt requires a Ling VQ release".into());
    }
    let vocab = model.vocab().n_vocab() as usize;
    let mut failed = false;
    if let Some(path) = args.get(2) {
        failed |= !vision_checks(&model, Path::new(path))?;
    }
    for case in manifest["cases"].as_array().ok_or("manifest needs cases")? {
        let (suite, name) = (
            case["suite"].as_str().unwrap_or(""),
            case["case"].as_str().unwrap_or(""),
        );
        let want = &golden["cases"][name]["trunk"];
        if want.is_null() {
            println!("{}", json!({"case": name, "skipped": "no golden"}));
            continue;
        }
        let ids = TokenBuffer::from_tokens(i32s(&inputs, &format!("{suite}.input_ids"))?);
        let mut visuals = Vec::new();
        for media in case["media"].as_array().into_iter().flatten() {
            let (shape, frames) = npy(&dir.join(media["file"].as_str().unwrap_or("")))?;
            let video = media["type"] == "video";
            visuals.push(visual(
                &frames,
                &shape,
                video.then(|| vec![0.0; shape[0].div_ceil(2)]),
            ));
        }
        let mut session = model.session(CONTEXT.max(ids.as_slice().len() as i32))?;
        if visuals.is_empty() {
            session.sync(&ids)?;
        } else {
            session.sync_ling32_media(&ids, &visuals.iter().collect::<Vec<_>>())?;
        }
        let logits = session.copy_logits(vocab)?;
        let ids: Vec<usize> = want["top_ids"]
            .as_array()
            .ok_or("golden top_ids")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let top_logits: Vec<f32> = want["top_logits"]
            .as_array()
            .ok_or("golden top_logits")?
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect();
        let want = Golden {
            ids,
            logits: top_logits,
            logsumexp: want["logsumexp"].as_f64().ok_or("golden logsumexp")?,
        };
        failed |= !compare(name, &logits, &want).pass;
    }
    if failed {
        return Err("golden comparison failed".into());
    }
    println!("LING32_GOLDENS_PASS");
    Ok(())
}
