use ds4_core::{ling32_media, Backend, ChatThinkMode, Model, TokenBuffer};
use serde_json::json;
use std::{fs, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, out, scheme, inputs] = args.as_slice() else {
        return Err("MODEL OUT SCHEME INPUTS".into());
    };
    if !matches!(scheme.as_str(), "normal" | "teacher" | "max" | "reference") {
        return Err("expected normal, teacher, max or reference".into());
    }
    let output = Path::new(out);
    let model = Model::open(path, Backend::Cuda, 8, false)?;
    if scheme == "reference" {
        let ids = model.tokenize_text(&fs::read_to_string("speed-bench/promessi_sposi.txt")?)?;
        fs::write(
            output.join("corpus.json"),
            serde_json::to_vec(&ids.as_slice()[65536..65664])?,
        )?;
    }
    let vocab = model.vocab().n_vocab() as usize;
    let mut session = model.session(16384)?;
    let mut receipts = vec![];
    let mut specs = vec![
        ("warm", "small.png", "Describe the picture."),
        (
            "document",
            "document.png",
            "What is the invoice total including tax? Give just the amount.",
        ),
        (
            "video",
            "sequence.mp4",
            "How does the Failed count change in this video? Give the numbers in order.",
        ),
        (
            "screen",
            "screen.png",
            "List the Queued, Running and Failed counts in order.",
        ),
        (
            "repeat",
            "screen.png",
            "List the Queued, Running and Failed counts in order.",
        ),
        (
            "changed",
            "screen-changed.png",
            "List the Queued, Running and Failed counts in order.",
        ),
        (
            "multi",
            "screen.png,screen-changed.png",
            "Which count changed between the screenshots, and from what to what?",
        ),
    ];
    if scheme == "max" {
        specs.extend([
            ("max_still", "document-2048.png", "Read the invoice number."),
            ("max_video", "large-1frame.mp4", "Describe this frame."),
        ]);
    }
    for (name, files, question) in specs {
        let blobs = files
            .split(',')
            .map(|file| {
                let path = if file.ends_with(".mp4") || file.contains("2048") {
                    Path::new(inputs)
                } else {
                    Path::new("tests/fixtures/qwen-images")
                };
                Ok((file.ends_with(".mp4"), fs::read(path.join(file))?))
            })
            .collect::<Result<Vec<_>, std::io::Error>>()?;
        let start = Instant::now();
        let mut content = Vec::new();
        let mut visuals = Vec::new();
        for (is_video, bytes) in &blobs {
            let kind = if *is_video { "video" } else { "image" };
            content.push(json!({"type":kind}));
            visuals.push(if *is_video {
                ling32_media::video(bytes)?
            } else {
                ling32_media::image(bytes)?
            });
        }
        content.push(json!({"type":"text","text":question}));
        let refs: Vec<_> = visuals.iter().collect();
        let tokens = model.encode_messages(
            &[json!({"role":"user","content":content})],
            ChatThinkMode::None,
        )?;
        let ids = ling32_media::expand(tokens.as_slice(), &refs, |s| {
            model
                .tokenize_text(s)
                .map(|a| a.as_slice().to_vec())
                .map_err(|e| e.to_string())
        })?;
        let prompt = TokenBuffer::from_tokens(ids);
        let t = start.elapsed().as_secs_f64();
        let range = nvtx::LocalRange::new(c"ds4.prefill");
        let p = Instant::now();
        session.sync_ling32_media(&prompt, &refs)?;
        let first = session.argmax_excluding(model.token_eos());
        let sync = p.elapsed().as_secs_f64();
        let first_sec = start.elapsed().as_secs_f64();
        drop(range);
        let frontier = session.copy_logits(vocab)?;
        let mut tokens = Vec::new();
        let mut scores = Vec::new();
        let mut top = Vec::new();
        let teacher = if scheme == "teacher" {
            let answer = match name {
                "document" => "$385.00",
                "video" => "The Failed count changes from 3 to 9 and back to 3.",
                "screen" | "repeat" => "Queued: 12, Running: 7, Failed: 3.",
                "changed" => "Queued: 12, Running: 7, Failed: 9.",
                "multi" => "The Failed count changed from 3 to 9.",
                _ => "A task dashboard.",
            };
            model.tokenize_text(answer)?.as_slice().to_vec()
        } else {
            vec![]
        };
        let range = nvtx::LocalRange::new(c"ds4.decode");
        let z = Instant::now();
        if teacher.is_empty() {
            for _ in 0..16 {
                let id = session.argmax_excluding(model.token_eos());
                session.eval(id)?;
                tokens.push(id);
            }
            assert_eq!(tokens[0], first);
        } else {
            for id in teacher {
                let logits = session.copy_logits(vocab)?;
                assert!(logits.iter().all(|v| v.is_finite()));
                let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z: f64 = logits.iter().map(|&v| (v as f64 - peak).exp()).sum();
                scores.push(peak + z.ln() - logits[id as usize] as f64);
                top.push(session.argmax());
                session.eval(id)?;
                tokens.push(id);
            }
        }
        let decode = z.elapsed().as_secs_f64();
        drop(range);
        let end = session.copy_logits(vocab)?;
        for (key, logits) in [("first", &frontier), ("final", &end)] {
            assert_eq!(logits.len(), vocab);
            assert!(logits.iter().all(|v| v.is_finite()));
            fs::write(
                output.join(format!("{name}.{key}.bin")),
                logits
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
        let text = tokens
            .iter()
            .map(|&i| model.token_text(i))
            .collect::<Result<Vec<_>, _>>()?
            .concat();
        let shapes: Vec<_> = visuals
            .iter()
            .map(|v| [v.grid_h, v.grid_w, v.pairs.len() as u32])
            .collect();
        let row = json!({
            "name": name, "files": files, "question": question, "shapes": shapes,
            "prompt": prompt.as_slice().len(), "prep": t, "sync": sync, "ttft": first_sec,
            "decode": tokens.len() as f64 / decode, "nll": scores, "top": top,
            "tokens": tokens, "text": String::from_utf8_lossy(&text)
        });
        println!("{row}");
        receipts.push(row);
        fs::write(
            output.join(format!("{name}.ids.json")),
            serde_json::to_vec(prompt.as_slice())?,
        )?;
        fs::write(
            output.join("media.json"),
            serde_json::to_vec_pretty(&receipts)?,
        )?;
    }
    // Same placeholder IDs. Replaying identical pixels must match, changed pixels must not.
    let read = |file| fs::read(output.join(file));
    assert_eq!(read("screen.ids.json")?, read("changed.ids.json")?);
    assert_eq!(read("screen.first.bin")?, read("repeat.first.bin")?);
    assert_eq!(read("screen.final.bin")?, read("repeat.final.bin")?);
    assert_ne!(read("screen.first.bin")?, read("changed.first.bin")?);
    Ok(())
}
