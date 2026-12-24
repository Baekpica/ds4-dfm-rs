//! INTELLECT-4 chat format: the training renderer as vLLM ports it
//! (`vllm/renderers/intellect4_encoding.py` at 641c85ec). The model ships no
//! Jinja template. Only renderer-authored tags take their token; the same
//! bytes in caller text stay ordinary text.
//!
//! ```text
//! BOS <environment>
//!   <system><metadata>{"depth": 128}</metadata>
//!     <tool><name>f</name><content>{definition}</content></tool>
//!     <content>system text</content></system>
//!   <user><content>question</content></user>
//! </environment>
//! reasoning <user><content>answer</content></user>
//!   <tool><name>f</name><content>
//!     <arg><name>k</name><content>v</content></arg></content></tool>
//! <return>
//! ```
//!
//! A tag is spelled `<｜name｜>`, nothing separates the tags, and the agent
//! turn is implicit: the prompt ends at `</｜environment｜>`.
use serde_json::{Map, Value};

const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const BOS_ID: i32 = 0;
const TAG_BASE: usize = 128_000;
/// Open and close tags in `Tag` order, then the stop token.
const TAGS: [&str; 17] = [
    "<｜environment｜>",
    "</｜environment｜>",
    "<｜system｜>",
    "</｜system｜>",
    "<｜user｜>",
    "</｜user｜>",
    "<｜tool｜>",
    "</｜tool｜>",
    "<｜name｜>",
    "</｜name｜>",
    "<｜content｜>",
    "</｜content｜>",
    "<｜metadata｜>",
    "</｜metadata｜>",
    "<｜arg｜>",
    "</｜arg｜>",
    RETURN,
];
pub(crate) const RETURN: &str = "<｜return｜>";
/// What opens a question, and what the model's turn follows.
pub(crate) const TURNS: [&str; 2] = ["<｜user｜>", "</｜environment｜>"];

#[derive(Clone, Copy)]
enum Tag {
    Environment,
    System,
    User,
    Tool,
    Name,
    Content,
    Metadata,
    Arg,
}

/// DeepSeek V4 Flash keeps placeholder tokens at the ids INTELLECT-4 gives
/// its tags, so the vocabulary tells the two apart.
pub(crate) fn owns_vocab(tokens: &[&[u8]]) -> bool {
    tokens
        .get(TAG_BASE..TAG_BASE + TAGS.len())
        .is_some_and(|ids| ids.iter().zip(TAGS).all(|(id, tag)| *id == tag.as_bytes()))
}

/// The control token spelled where rendered text starts.
pub(crate) fn control_at(text: &[u8]) -> Option<(i32, usize)> {
    if text.starts_with(BOS.as_bytes()) {
        return Some((BOS_ID, BOS.len()));
    }
    let index = TAGS
        .iter()
        .position(|tag| text.starts_with(tag.as_bytes()))?;
    Some(((TAG_BASE + index) as i32, TAGS[index].len()))
}

/// The tags among a prompt's tokens. A caller may spell one in ordinary
/// tokens, so equal text is the same prompt only where these agree.
pub fn tags(tokens: &[i32]) -> impl Iterator<Item = i32> + '_ {
    let ids = TAG_BASE as i32..(TAG_BASE + TAGS.len()) as i32;
    tokens
        .iter()
        .copied()
        .filter(move |id| *id == BOS_ID || ids.contains(id))
}

/// The trained depth budgets. The model always reasons: disabled thinking
/// takes the lowest.
pub fn depth(mode: crate::ChatThinkMode) -> u32 {
    match mode {
        crate::ChatThinkMode::None | crate::ChatThinkMode::Low => 16,
        crate::ChatThinkMode::High => 32,
        crate::ChatThinkMode::Max => 128,
    }
}

#[derive(Default)]
pub struct Prompt {
    pub text: String,
    // (offset, spelling, id) of each renderer-authored token.
    controls: Vec<(usize, &'static str, i32)>,
}

impl Prompt {
    fn mark(&mut self, spelling: &'static str, id: i32) {
        self.controls.push((self.text.len(), spelling, id));
        self.text.push_str(spelling);
    }

    fn tag(&mut self, index: usize) {
        self.mark(TAGS[index], (TAG_BASE + index) as i32);
    }

    fn open(&mut self, tag: Tag) {
        self.tag(2 * tag as usize);
    }

    fn close(&mut self, tag: Tag) {
        self.tag(2 * tag as usize + 1);
    }

    fn field(&mut self, tag: Tag, text: &str) {
        self.open(tag);
        self.text.push_str(text);
        self.close(tag);
    }

    pub fn encode<E>(
        &self,
        mut ordinary: impl FnMut(&str) -> Result<Vec<i32>, E>,
    ) -> Result<Vec<i32>, E> {
        let mut out = Vec::new();
        let mut start = 0;
        for &(offset, spelling, id) in &self.controls {
            if start < offset {
                out.extend(ordinary(&self.text[start..offset])?);
            }
            out.push(id);
            start = offset + spelling.len();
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

    // The first system item also holds the depth and the tools. `message` is
    // None when the conversation opens without one.
    fn system(
        &mut self,
        message: Option<&Value>,
        tools: &[Value],
        depth: u32,
    ) -> Result<(), String> {
        self.open(Tag::System);
        self.field(Tag::Metadata, &format!("{{\"depth\": {depth}}}"));
        for tool in tools {
            let function = tool.get("function").unwrap_or(tool);
            let name = function["name"].as_str().ok_or("tool requires a name")?;
            self.open(Tag::Tool);
            self.field(Tag::Name, name);
            self.field(Tag::Content, &definition(function));
            self.close(Tag::Tool);
        }
        if let Some(message) = message {
            self.field(Tag::Content, &text_content(&message["content"])?);
        }
        self.close(Tag::System);
        Ok(())
    }

    fn assistant(&mut self, message: &Value) -> Result<(), String> {
        let reasoning = ["reasoning_content", "reasoning"]
            .iter()
            .find_map(|key| message[*key].as_str().filter(|text| !text.is_empty()));
        self.text.push_str(reasoning.unwrap_or(""));
        let content = text_content(&message["content"])?;
        if !content.is_empty() {
            self.open(Tag::User);
            self.field(Tag::Content, &content);
            self.close(Tag::User);
        }
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            self.open(Tag::Tool);
            self.field(
                Tag::Name,
                call_name(call).ok_or("tool call requires a name")?,
            );
            self.open(Tag::Content);
            for (key, value) in arguments(call)? {
                self.open(Tag::Arg);
                self.field(Tag::Name, &key);
                self.field(Tag::Content, &argument_text(&value));
                self.close(Tag::Arg);
            }
            self.close(Tag::Content);
            self.close(Tag::Tool);
        }
        self.tag(TAGS.len() - 1);
        Ok(())
    }
}

fn call_name(call: &Value) -> Option<&str> {
    call.get("function").unwrap_or(call)["name"].as_str()
}

fn arguments(call: &Value) -> Result<Map<String, Value>, String> {
    let value = &call.get("function").unwrap_or(call)["arguments"];
    let value = match value {
        Value::Null => return Ok(Map::new()),
        Value::String(text) if text.is_empty() => return Ok(Map::new()),
        Value::String(text) => serde_json::from_str(text).map_err(|e| e.to_string())?,
        other => other.clone(),
    };
    match value {
        Value::Object(map) => Ok(map),
        _ => Err("tool call arguments must be a JSON object".into()),
    }
}

// A string argument renders raw, so it never needs escaping.
fn argument_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => {
            let mut out = String::new();
            python_json(&mut out, other);
            out
        }
    }
}

// The fields vLLM's request model declares, in its order; unset ones are
// left out.
fn definition(function: &Value) -> String {
    const FIELDS: [&str; 4] = ["description", "parameters", "strict", "defer_loading"];
    let kept: Map<String, Value> = FIELDS
        .iter()
        .filter_map(|key| Some((key.to_string(), function.get(key)?.clone())))
        .filter(|(_, value)| !value.is_null())
        .collect();
    argument_text(&Value::Object(kept))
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

fn text_content(value: &Value) -> Result<String, String> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_owned());
    }
    let mut out = String::new();
    for part in value.as_array().into_iter().flatten() {
        match part["type"].as_str() {
            Some("text" | "input_text" | "output_text") => {
                out.push_str(part["text"].as_str().unwrap_or(""));
            }
            _ => return Err("INTELLECT-4 accepts text only".into()),
        }
    }
    Ok(out)
}

fn is_system(message: &Value) -> bool {
    matches!(message["role"].as_str(), Some("system" | "developer"))
}

/// The name of the tool behind one output: its own, else the call its id
/// matches in the closest earlier turn with calls (clients may number ids per
/// turn), else that turn's call at the output's position.
fn tool_name<'a>(message: &'a Value, calls: &'a [Value], position: usize) -> Option<&'a str> {
    if let Some(name) = message["name"].as_str().filter(|name| !name.is_empty()) {
        return Some(name);
    }
    let id = message["tool_call_id"].as_str().filter(|id| !id.is_empty());
    let call = calls
        .iter()
        .find(|call| id.is_some() && call["id"].as_str() == id)
        .or_else(|| calls.get(position))?;
    call_name(call)
}

pub fn render(messages: &[Value], tools: &[Value], depth: u32) -> Result<Prompt, String> {
    let first = messages
        .first()
        .ok_or("INTELLECT-4 chat requires messages")?;
    let mut p = Prompt::default();
    p.mark(BOS, BOS_ID);
    let mut inside = !is_system(first);
    if inside {
        p.open(Tag::Environment);
        p.system(None, tools, depth)?;
    }

    let mut calls: &[Value] = &[];
    let mut position = 0;
    for (i, message) in messages.iter().enumerate() {
        let role = message["role"].as_str().ok_or("missing message role")?;
        if role == "assistant" {
            if inside {
                p.close(Tag::Environment);
                inside = false;
            }
            p.assistant(message)?;
            // Reasoning may stand in its own turn between a call and its output.
            let made = message["tool_calls"].as_array().filter(|c| !c.is_empty());
            if let Some(made) = made {
                calls = made;
                position = 0;
            }
            continue;
        }

        if !inside {
            p.open(Tag::Environment);
            inside = true;
        }
        if i == 0 && is_system(message) {
            p.system(Some(message), tools, depth)?;
            continue;
        }

        let (tag, name) = match role {
            "system" | "developer" => (Tag::System, message["name"].as_str()),
            "user" => (Tag::User, message["name"].as_str()),
            "tool" | "function" => {
                let name = tool_name(message, calls, position)
                    .ok_or("a tool result needs the name of its tool or a matching call id")?;
                position += 1;
                (Tag::Tool, Some(name))
            }
            _ => return Err(format!("unsupported INTELLECT-4 message role {role}")),
        };
        p.open(tag);
        if let Some(name) = name.filter(|name| !name.is_empty()) {
            p.field(Tag::Name, name);
        }
        p.field(Tag::Content, &text_content(&message["content"])?);
        p.close(tag);
    }
    if inside {
        p.close(Tag::Environment);
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn marked(p: &Prompt) -> Vec<i32> {
        p.encode::<()>(|_| Ok(Vec::new())).unwrap()
    }

    // Prompts and ids of vLLM's intellect4_encoding.py over the release
    // tokenizer. DS4_INTELLECT4_MODEL adds the ordinary-text ids.
    #[test]
    fn released_chat_reference() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../../../tests/fixtures/intellect4/chat.json"))
                .unwrap();
        let vocab = std::env::var_os("DS4_INTELLECT4_MODEL").map(|path| {
            crate::Vocab::load_path(std::path::Path::new(&path), crate::ModelFamily::DeepSeek4)
                .unwrap()
        });
        for case in cases {
            let prompt = render(
                case["messages"].as_array().unwrap(),
                case["tools"].as_array().unwrap(),
                case["depth"].as_u64().unwrap() as u32,
            )
            .unwrap();
            let ids: Vec<i32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(
                prompt.text,
                case["text"].as_str().unwrap(),
                "{}",
                case["case"]
            );
            let tags = ids.iter().copied().filter(|&id| id == 0 || id >= 128_000);
            assert_eq!(
                marked(&prompt),
                tags.collect::<Vec<_>>(),
                "{}",
                case["case"]
            );
            if let Some(vocab) = &vocab {
                assert_eq!(prompt.tokens(vocab), ids, "{}", case["case"]);
            }
        }
    }

    #[test]
    fn rejects_what_the_format_cannot_hold() {
        let user = json!({"role":"user","content":"x"});
        for messages in [
            vec![],
            vec![json!({"role":"critic","content":"x"})],
            vec![user.clone(), json!({"role":"tool","content":"y"})],
            vec![json!({"role":"user","content":[{"type":"image"}]})],
        ] {
            assert!(render(&messages, &[], 128).is_err());
        }
        assert!(render(&[user], &[json!({"function":{}})], 128).is_err());
    }

    #[test]
    fn history_extends_the_prompt_and_the_reply() {
        let user = json!({"role":"user","content":"hi"});
        let reply = json!({"role":"assistant","reasoning_content":"r","content":"a"});
        let first = render(std::slice::from_ref(&user), &[], 128).unwrap().text;
        let next = render(&[user.clone(), reply, user], &[], 128).unwrap().text;
        let turn = "r<｜user｜><｜content｜>a</｜content｜></｜user｜><｜return｜>";
        assert!(next.starts_with(&format!("{first}{turn}<｜environment｜><｜user｜>")));
    }

    #[test]
    fn placeholder_vocabulary_is_not_intellect4() {
        let mut tokens: Vec<&[u8]> = vec![b"x"; TAG_BASE];
        assert!(!owns_vocab(&tokens));
        tokens.extend(TAGS.iter().map(|tag| tag.as_bytes()));
        assert!(owns_vocab(&tokens));
        tokens[TAG_BASE] = "<｜place▁holder▁no▁0｜>".as_bytes();
        assert!(!owns_vocab(&tokens));
    }
}
