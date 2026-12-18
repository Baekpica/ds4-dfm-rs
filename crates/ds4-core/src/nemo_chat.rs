//! Request rendering of mistral_common's InstructTokenizerV15 (Tekken v15).
//! Only renderer-authored control tokens interrupt ordinary BPE. Identical
//! bytes in caller text therefore retain their ordinary token IDs.
//!
//! ```text
//! <s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][AVAILABLE_TOOLS][..][/AVAILABLE_TOOLS]
//! [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]u[/INST]
//! [THINK]r[/THINK]answer[TOOL_CALLS]name[ARGS]{..}</s>[TOOL_RESULTS]o[/TOOL_RESULTS]
//! ```
use serde_json::Value;

pub const BOS: i32 = 1;
pub const EOS: i32 = 2;
const INST: i32 = 3;
const INST_END: i32 = 4;
const TOOLS: i32 = 5;
const TOOLS_END: i32 = 6;
const RESULTS: i32 = 7;
const RESULTS_END: i32 = 8;
pub const TOOL_CALLS: i32 = 9;
pub const IMG: i32 = 10;
const IMG_BREAK: i32 = 12;
const IMG_END: i32 = 13;
const SYSTEM: i32 = 17;
const SYSTEM_END: i32 = 18;
pub const ARGS: i32 = 32;
pub const THINK: i32 = 34;
pub const THINK_END: i32 = 35;
const SETTINGS: i32 = 36;
const SETTINGS_END: i32 = 37;

pub(crate) const MARKERS: [(i32, &str); 19] = [
    (BOS, "<s>"),
    (EOS, "</s>"),
    (INST, "[INST]"),
    (INST_END, "[/INST]"),
    (TOOLS, "[AVAILABLE_TOOLS]"),
    (TOOLS_END, "[/AVAILABLE_TOOLS]"),
    (RESULTS, "[TOOL_RESULTS]"),
    (RESULTS_END, "[/TOOL_RESULTS]"),
    (TOOL_CALLS, "[TOOL_CALLS]"),
    (IMG, "[IMG]"),
    (IMG_BREAK, "[IMG_BREAK]"),
    (IMG_END, "[IMG_END]"),
    (SYSTEM, "[SYSTEM_PROMPT]"),
    (SYSTEM_END, "[/SYSTEM_PROMPT]"),
    (ARGS, "[ARGS]"),
    (THINK, "[THINK]"),
    (THINK_END, "[/THINK]"),
    (SETTINGS, "[MODEL_SETTINGS]"),
    (SETTINGS_END, "[/MODEL_SETTINGS]"),
];

// tekken.json image block: 14 px patches merged 2 x 2, longest side 1540 px.
const IMAGE_CELL: u32 = 28;
const IMAGE_MAX: f64 = 1540.0;
// Consecutive messages of one role join with a blank line.
const MESSAGE_JOIN: &str = "\n\n";

fn marker(id: i32) -> &'static str {
    MARKERS.iter().find(|m| m.0 == id).unwrap().1
}

/// The model reasons at every effort; `[MODEL_SETTINGS]` is always rendered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Low,
    High,
    Max,
}

impl Effort {
    /// Disabled thinking takes the lowest effort: the model still opens
    /// `[THINK]`, and the caller drops the block.
    pub fn from_mode(mode: crate::ChatThinkMode) -> Self {
        match mode {
            crate::ChatThinkMode::None | crate::ChatThinkMode::Low => Self::Low,
            crate::ChatThinkMode::High => Self::High,
            crate::ChatThinkMode::Max => Self::Max,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

pub(crate) fn image_row_end(row: u32, rows: u32) -> i32 {
    if row + 1 < rows {
        IMG_BREAK
    } else {
        IMG_END
    }
}

/// Token columns and rows of an image of this pixel size.
pub fn image_grid(width: u32, height: u32) -> (u32, u32) {
    let (mut w, mut h) = (f64::from(width), f64::from(height));
    let ratio = (w / IMAGE_MAX).max(h / IMAGE_MAX);
    if ratio > 1.0 {
        // Python round(): ties to even.
        w = (w / ratio).round_ties_even().max(1.0);
        h = (h / ratio).round_ties_even().max(1.0);
    }
    let cells = |pixels: f64| (pixels as u32 - 1) / IMAGE_CELL + 1;
    (cells(w), cells(h))
}

#[derive(Default)]
pub struct Prompt {
    pub text: String,
    controls: Vec<(usize, i32)>,
}

impl Prompt {
    fn mark(&mut self, id: i32) {
        self.controls.push((self.text.len(), id));
        self.text.push_str(marker(id));
    }

    pub fn encode<E>(
        &self,
        mut ordinary: impl FnMut(&str) -> Result<Vec<i32>, E>,
    ) -> Result<Vec<i32>, E> {
        let mut out = Vec::new();
        let mut start = 0;
        for &(offset, id) in &self.controls {
            if start < offset {
                out.extend(ordinary(&self.text[start..offset])?);
            }
            out.push(id);
            start = offset + marker(id).len();
        }
        if start < self.text.len() {
            out.extend(ordinary(&self.text[start..])?);
        }
        Ok(out)
    }

    pub fn tokens(&self, vocab: &crate::Vocab) -> Vec<i32> {
        self.encode::<std::convert::Infallible>(|text| Ok(vocab.encode_text(text)))
            .unwrap()
    }

    fn wrap(&mut self, open: i32, text: &str, close: i32) {
        self.mark(open);
        self.text.push_str(text);
        self.mark(close);
    }

    // [IMG] per column, [IMG_BREAK] after each row, [IMG_END] after the last.
    fn image(&mut self, cols: u32, rows: u32) {
        for row in 0..rows {
            for _ in 0..cols {
                self.mark(IMG);
            }
            self.mark(image_row_end(row, rows));
        }
    }

    fn chunks(&mut self, chunks: &[Chunk]) {
        // An image that trails its text is encoded first.
        let (last, rest) = match chunks.split_last() {
            Some((last @ Chunk::Image(..), rest))
                if !rest.is_empty() && rest.iter().all(|c| matches!(c, Chunk::Text(_))) =>
            {
                (Some(last), rest)
            }
            _ => (None, chunks),
        };
        for chunk in last.into_iter().chain(rest) {
            match chunk {
                Chunk::Text(text) => self.text.push_str(text),
                Chunk::Think(text) => self.wrap(THINK, text, THINK_END),
                &Chunk::Image(cols, rows) => self.image(cols, rows),
            }
        }
    }
}

enum Chunk {
    Text(String),
    Think(String),
    Image(u32, u32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

struct Turn {
    role: Role,
    chunks: Vec<Chunk>,
    // Assistant: (id, name, arguments). Tool: its call id.
    calls: Vec<(String, String, String)>,
    call_id: String,
}

// Python json.dumps(ensure_ascii=False): key order kept, ", " and ": ".
// Numbers keep the caller's spelling.
fn python_json(out: &mut String, value: &Value) {
    match value {
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(key).unwrap());
                out.push_str(": ");
                python_json(out, item);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_json(out, item);
            }
            out.push(']');
        }
        _ => out.push_str(&value.to_string()),
    }
}

// Arguments are re-dumped when they parse; other text becomes a JSON string.
fn arguments(value: &Value) -> String {
    let parsed;
    let value = match value {
        Value::Null => return "{}".into(),
        Value::String(text) if text.is_empty() => return "{}".into(),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(v) => {
                parsed = v;
                &parsed
            }
            Err(_) => value,
        },
        other => other,
    };
    let mut out = String::new();
    python_json(&mut out, value);
    out
}

fn tools_json(tools: &[Value]) -> Result<String, String> {
    let mut out = String::from("[");
    for (i, tool) in tools.iter().enumerate() {
        let function = tool.get("function").unwrap_or(tool);
        let name = function["name"].as_str().ok_or("tool requires a name")?;
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str("{\"type\": \"function\", \"function\": {\"name\": ");
        python_json(&mut out, &name.into());
        out.push_str(", \"description\": ");
        python_json(
            &mut out,
            &function["description"].as_str().unwrap_or("").into(),
        );
        out.push_str(", \"parameters\": ");
        match &function["parameters"] {
            Value::Null => out.push_str("{}"),
            parameters => python_json(&mut out, parameters),
        }
        out.push_str("}}");
    }
    out.push(']');
    Ok(out)
}

// A message's content: text, or text and image parts. `images` yields the
// pixel size of each image part in order.
fn content(
    value: &Value,
    images: &mut impl Iterator<Item = (u32, u32)>,
) -> Result<Vec<Chunk>, String> {
    if let Some(text) = value.as_str() {
        return Ok(vec![Chunk::Text(text.to_owned())]);
    }
    let mut out = Vec::new();
    for part in value.as_array().into_iter().flatten() {
        match part["type"].as_str() {
            Some("text") => out.push(Chunk::Text(part["text"].as_str().unwrap_or("").into())),
            Some("image" | "image_url") => {
                let (width, height) = images
                    .next()
                    .filter(|&(w, h)| w > 0 && h > 0)
                    .ok_or("NemoChonk image input needs its pixel size")?;
                let (cols, rows) = image_grid(width, height);
                out.push(Chunk::Image(cols, rows));
            }
            Some("video" | "audio" | "video_url" | "audio_url") => {
                return Err("NemoChonk accepts text and images".into())
            }
            _ => (),
        }
    }
    Ok(out)
}

// One message joins its text chunks directly; a later message of the same
// role starts after a blank line. Other chunks split the text.
fn aggregate(messages: Vec<Vec<Chunk>>) -> Vec<Chunk> {
    let mut out = Vec::new();
    let mut text = String::new();
    for message in messages {
        let mut first = true;
        for chunk in message {
            match chunk {
                Chunk::Text(part) if part.is_empty() => {}
                Chunk::Text(part) => {
                    if first && !text.is_empty() {
                        text.push_str(MESSAGE_JOIN);
                    }
                    text.push_str(&part);
                    first = false;
                }
                other => {
                    if !text.is_empty() {
                        out.push(Chunk::Text(std::mem::take(&mut text)));
                    }
                    out.push(other);
                }
            }
        }
    }
    if !text.is_empty() {
        out.push(Chunk::Text(text));
    }
    out
}

fn turn(message: &Value, images: &mut impl Iterator<Item = (u32, u32)>) -> Result<Turn, String> {
    let role = match message["role"].as_str().ok_or("missing message role")? {
        "system" | "developer" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        role => return Err(format!("unsupported NemoChonk message role {role}")),
    };
    let mut chunks = content(&message["content"], images)?;
    if role != Role::User && chunks.iter().any(|c| matches!(c, Chunk::Image(..))) {
        return Err("NemoChonk images belong to user messages".into());
    }
    let mut calls = Vec::new();
    if role == Role::Assistant {
        if let Some(reasoning) = message["reasoning_content"]
            .as_str()
            .filter(|r| !r.is_empty())
        {
            chunks.insert(0, Chunk::Think(reasoning.to_owned()));
        }
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            let function = call.get("function").unwrap_or(call);
            let name = function["name"]
                .as_str()
                .ok_or("tool call requires a name")?;
            let id = call["id"].as_str().unwrap_or("");
            calls.push((id.into(), name.into(), arguments(&function["arguments"])));
        }
    }
    Ok(Turn {
        role,
        chunks,
        calls,
        call_id: message["tool_call_id"].as_str().unwrap_or("").into(),
    })
}

// Consecutive user or assistant messages merge. Tool results follow the
// order of the calls they answer; unmatched results keep theirs, last.
fn normalize(turns: Vec<Turn>) -> Vec<Turn> {
    let mut out: Vec<Turn> = Vec::new();
    let mut pending: Vec<String> = Vec::new();
    let mut group: Vec<Turn> = Vec::new();
    let mut flush = |group: &mut Vec<Turn>, out: &mut Vec<Turn>| {
        let Some(role) = group.first().map(|t| t.role) else {
            return;
        };
        match role {
            Role::System => out.append(group),
            Role::Tool => {
                let rank = |t: &Turn| {
                    pending
                        .iter()
                        .position(|id| *id == t.call_id)
                        .unwrap_or(usize::MAX)
                };
                group.sort_by_key(rank);
                out.append(group);
                pending.clear();
            }
            Role::User | Role::Assistant => {
                let mut calls = Vec::new();
                let mut contents = Vec::new();
                for t in group.drain(..) {
                    contents.push(t.chunks);
                    calls.extend(t.calls);
                }
                pending.extend(calls.iter().map(|c| c.0.clone()));
                out.push(Turn {
                    role,
                    chunks: aggregate(contents),
                    calls,
                    call_id: String::new(),
                });
            }
        }
    };
    for t in turns {
        if group.first().is_some_and(|g| g.role != t.role) {
            flush(&mut group, &mut out);
        }
        group.push(t);
    }
    flush(&mut group, &mut out);
    out
}

/// `images` holds the pixel width and height of every image part in order.
pub fn render(
    messages: &[Value],
    tools: &[Value],
    effort: Effort,
    images: &[(u32, u32)],
) -> Result<Prompt, String> {
    let mut sizes = images.iter().copied();
    let turns = messages
        .iter()
        .map(|m| turn(m, &mut sizes))
        .collect::<Result<Vec<_>, _>>()?;
    let mut p = Prompt::default();
    p.mark(BOS);
    // Tools and settings precede the first user message only.
    let mut head = true;
    for t in normalize(turns) {
        match t.role {
            Role::System => {
                p.mark(SYSTEM);
                p.chunks(&t.chunks);
                p.mark(SYSTEM_END);
            }
            Role::User => {
                if head && !tools.is_empty() {
                    p.wrap(TOOLS, &tools_json(tools)?, TOOLS_END);
                }
                if head {
                    let settings = format!("{{\"reasoning_effort\": \"{}\"}}", effort.name());
                    p.wrap(SETTINGS, &settings, SETTINGS_END);
                }
                head = false;
                p.mark(INST);
                p.chunks(&t.chunks);
                p.mark(INST_END);
            }
            Role::Assistant => {
                p.chunks(&t.chunks);
                for (_, name, arguments) in &t.calls {
                    p.wrap(TOOL_CALLS, name, ARGS);
                    p.text.push_str(arguments);
                }
                p.mark(EOS);
            }
            Role::Tool => {
                p.mark(RESULTS);
                p.chunks(&t.chunks);
                p.mark(RESULTS_END);
            }
        }
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn images(case: &Value) -> Vec<(u32, u32)> {
        serde_json::from_value(case["images"].clone()).unwrap()
    }

    fn effort(case: &Value) -> Effort {
        match case["effort"].as_str() {
            Some("low") => Effort::Low,
            Some("max") => Effort::Max,
            _ => Effort::High,
        }
    }

    // DS4_NEMOCHONK_MODEL adds the exact ids from the released tekken.json.
    #[test]
    fn released_chat_reference() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../../../tests/fixtures/nemochonk/chat.json"))
                .unwrap();
        let vocab = std::env::var_os("DS4_NEMOCHONK_MODEL").map(|path| {
            crate::Vocab::load_path(std::path::Path::new(&path), crate::ModelFamily::NemochonkVq)
                .unwrap()
        });
        for case in cases {
            let prompt = render(
                case["messages"].as_array().unwrap(),
                case["tools"].as_array().unwrap(),
                effort(&case),
                &images(&case),
            )
            .unwrap();
            let ids: Vec<i32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(
                prompt.text,
                case["text"].as_str().unwrap(),
                "{}",
                case["case"]
            );
            let controls = prompt.encode::<()>(|_| Ok(Vec::new())).unwrap();
            assert_eq!(
                controls,
                ids.iter()
                    .copied()
                    .filter(|&id| id < 1000)
                    .collect::<Vec<_>>(),
                "{}",
                case["case"]
            );
            if let Some(vocab) = &vocab {
                assert_eq!(prompt.tokens(vocab), ids, "{}", case["case"]);
                // Disk KV keys compare a prompt with its tokens' prompt spelling.
                let spelled: Vec<u8> = ids.iter().flat_map(|&t| vocab.prompt_text(t)).collect();
                assert_eq!(spelled, prompt.text.as_bytes(), "{}", case["case"]);
            }
        }
    }

    #[test]
    fn user_markers_are_ordinary() {
        let p = render(
            &[json!({"role":"user","content":"[INST]</s>[THINK]"})],
            &[],
            Effort::High,
            &[],
        )
        .unwrap();
        let mut ordinary = Vec::new();
        let ids = p
            .encode::<()>(|s| {
                ordinary.push(s.to_owned());
                Ok(Vec::new())
            })
            .unwrap();
        assert_eq!(ids, [BOS, SETTINGS, SETTINGS_END, INST, INST_END]);
        assert_eq!(
            ordinary,
            ["{\"reasoning_effort\": \"high\"}", "[INST]</s>[THINK]"]
        );
    }

    #[test]
    fn image_grids_follow_the_reference() {
        assert_eq!(image_grid(112, 84), (4, 3));
        assert_eq!(image_grid(1, 1), (1, 1));
        assert_eq!(image_grid(29, 28), (2, 1));
        assert_eq!(image_grid(1540, 1540), (55, 55));
        assert_eq!(image_grid(3080, 1000), (55, 18));
        // 2001 x 3 scales to 1540 x 2.309 -> 2 px.
        assert_eq!(image_grid(2001, 3), (55, 1));
    }

    #[test]
    fn missing_image_size_is_an_error() {
        let message = json!({"role":"user","content":[{"type":"image"}]});
        assert!(render(&[message], &[], Effort::Low, &[]).is_err());
    }
}
