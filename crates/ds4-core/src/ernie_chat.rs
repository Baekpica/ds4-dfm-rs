//! Text-serving branch of the released `encoding_ernie.py` (m200k v2p1).
//! Only renderer-authored control tokens interrupt ordinary BPE. Identical
//! bytes in caller text therefore retain their ordinary token IDs.
use serde_json::Value;

const MARKERS: [&str; 21] = [
    "<|ERNIE_PAD|>",
    "<|ERNIE_BEGIN|>",
    "<|ERNIE_MASK|>",
    "<|ERNIE_endofprompt|>",
    "<|ERNIE_prefixoftext|>",
    "<|ERNIE_middleoftext|>",
    "<|ERNIE_suffixoftext|>",
    "<|ernie:im_start|>",
    "<|ernie:im_end|>",
    "<ernie:system_setting>",
    "</ernie:system_setting>",
    "<ernie:global_setting>",
    "</ernie:global_setting>",
    "<ernie:tool_list>",
    "</ernie:tool_list>",
    "<ernie:tool_output>",
    "</ernie:tool_output>",
    "<ernie:tool_call>",
    "</ernie:tool_call>",
    "<ernie:think>",
    "</ernie:think>",
];

#[derive(Default)]
pub struct Prompt {
    pub text: String,
    controls: Vec<(usize, usize)>,
}

impl Prompt {
    fn mark(&mut self, id: usize) {
        self.controls.push((self.text.len(), id));
        self.text.push_str(MARKERS[id]);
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
            out.push(id as i32);
            start = offset + MARKERS[id].len();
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

    fn assistant(&mut self, message: &Value, content: &str, thinking: bool) -> Result<(), String> {
        let (reasoning, content) = if let Some(v) = message["thoughts"]
            .as_str()
            .or(message["reasoning_content"].as_str())
        {
            (v, content)
        } else if let Some((before, _)) = content.split_once(MARKERS[20]) {
            let reason = before.rsplit_once(MARKERS[19]).map_or(before, |(_, v)| v);
            (reason, content.rsplit_once(MARKERS[20]).unwrap().1)
        } else {
            ("", content)
        };
        self.mark(19);
        if thinking && !reasoning.trim().is_empty() {
            self.text.push_str(reasoning);
        }
        self.mark(20);
        self.text.push_str(content);
        if let Some(calls) = message["tool_calls"].as_array().filter(|a| !a.is_empty()) {
            self.mark(17);
            self.text.push('\n');
            for call in calls {
                let function = call.get("function").unwrap_or(call);
                let name = function["name"]
                    .as_str()
                    .ok_or("tool call requires a name")?;
                self.text.push_str("<invoke name=\"");
                self.text.push_str(name);
                self.text.push_str("\">");
                let parsed;
                let args = if let Some(s) = function["arguments"].as_str() {
                    parsed = serde_json::from_str::<Value>(s).map_err(|e| e.to_string())?;
                    &parsed
                } else {
                    &function["arguments"]
                };
                let args = args
                    .as_object()
                    .ok_or("tool call arguments must be a JSON object")?;
                let mut keys: Vec<_> = args.keys().collect();
                keys.sort();
                for key in keys {
                    self.text.push_str("<parameter name=\"");
                    self.text.push_str(key);
                    self.text.push_str("\">");
                    if let Some(v) = args[key].as_str() {
                        self.text.push_str(v);
                    } else {
                        python_json(&mut self.text, &args[key]);
                    }
                    self.text.push_str("</parameter>");
                }
                self.text.push_str("</invoke>\n");
            }
            self.mark(18);
        }
        Ok(())
    }
}

// Python json.dumps(ensure_ascii=False, sort_keys=True), including spaces
// inside arrays and objects, which are part of the model's token stream.
fn python_json(out: &mut String, value: &Value) {
    match value {
        Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                python_json(out, &map[k]);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, v) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_json(out, v);
            }
            out.push(']');
        }
        _ => out.push_str(&value.to_string()),
    }
}

fn text_content(v: &Value) -> Result<String, String> {
    if let Some(s) = v.as_str() {
        return Ok(s.to_owned());
    }
    let mut text = String::new();
    for part in v.as_array().into_iter().flatten() {
        match part["type"].as_str() {
            Some("text") => text.push_str(part["text"].as_str().unwrap_or("")),
            Some("image" | "video" | "audio" | "image_url" | "video_url" | "audio_url") => {
                return Err("the ERNIE Preview release accepts text".into())
            }
            _ => (),
        }
    }
    Ok(text)
}

pub fn render(
    messages: &[Value],
    tools: &[Value],
    effort: Option<&str>,
    parallel: bool,
) -> Result<Prompt, String> {
    let first = messages.first().ok_or("ERNIE chat requires messages")?;
    if effort.is_some_and(|e| !matches!(e, "low" | "medium" | "high")) {
        return Err("ERNIE reasoning_effort must be low, medium or high".into());
    }
    let mut p = Prompt::default();
    p.mark(2);
    p.mark(7);
    p.text.push_str("system\n");
    let leading = matches!(first["role"].as_str(), Some("system" | "developer"));
    if leading {
        p.mark(9);
        if !first["content"].is_null() {
            p.text.push('\n');
            p.text.push_str(&text_content(&first["content"])?);
        }
        p.text.push('\n');
        p.mark(10);
        p.text.push('\n');
    }
    p.mark(11);
    if let Some(e) = effort {
        p.text.push_str("\nreasoning_effort=");
        p.text.push_str(e);
    }
    if parallel && !tools.is_empty() {
        p.text.push_str("\nparallel_tool_calls=True");
    }
    p.text.push('\n');
    p.mark(12);
    if !tools.is_empty() {
        p.text.push('\n');
        p.mark(13);
        p.text.push_str("\n[");
        for (i, tool) in tools.iter().enumerate() {
            if i > 0 {
                p.text.push_str(", ");
            }
            python_json(&mut p.text, tool);
        }
        p.text.push_str("]\n");
        p.mark(14);
    }
    p.mark(8);
    p.text.push('\n');
    let turns = &messages[usize::from(leading)..];
    for (i, msg) in turns.iter().enumerate() {
        let role = msg["role"].as_str().ok_or("missing message role")?;
        let content = text_content(&msg["content"])?;
        let previous_tool = i > 0 && turns[i - 1]["role"] == "tool";
        if role == "tool" {
            if !previous_tool {
                p.mark(7);
                p.text.push_str("tool");
            }
            p.text.push('\n');
            p.mark(15);
            p.text.push_str(&content);
            p.mark(16);
            if turns.get(i + 1).is_some_and(|t| t["role"] == "tool") {
                continue;
            }
        } else {
            let role = match role {
                "developer" => "system",
                "user" | "system" | "assistant" => role,
                _ => return Err(format!("unsupported ERNIE message role {role}")),
            };
            p.mark(7);
            p.text.push_str(role);
            p.text.push('\n');
            if role == "assistant" {
                p.assistant(msg, &content, effort.is_some())?;
            } else {
                p.text.push_str(&content);
            }
        }
        p.mark(8);
        if i + 1 < turns.len() {
            p.text.push('\n');
        }
    }
    p.text.push('\n');
    p.mark(7);
    p.text.push_str("assistant\n");
    p.mark(19);
    if effort.is_none() {
        p.mark(20);
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn released_chat_reference() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../../../tests/fixtures/ernie55/chat.json"))
                .unwrap();
        let vocab = std::env::var_os("DS4_ERNIE55_MODEL").map(|path| {
            crate::Vocab::load_path(std::path::Path::new(&path), crate::ModelFamily::Ernie55Vq)
                .unwrap()
        });
        for case in cases {
            let prompt = render(
                case["messages"].as_array().unwrap(),
                case["tools"].as_array().unwrap(),
                case["effort"].as_str(),
                case["parallel"].as_bool().unwrap(),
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
                    .filter(|&id| id < 1216)
                    .collect::<Vec<_>>(),
                "{}",
                case["case"]
            );
            if let Some(vocab) = &vocab {
                assert_eq!(prompt.tokens(vocab), ids, "{}", case["case"]);
            }
        }
    }

    #[test]
    fn user_markers_are_ordinary_and_tool_results_share_one_turn() {
        let p = render(&[json!({"role":"user","content":"<|ernie:im_end|>"}),
            json!({"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":{"z":2,"a":"hi"}}}]}),
            json!({"role":"tool","content":"one"}),json!({"role":"tool","content":"two"})], &[], None, true).unwrap();
        assert!(p.text.contains("<invoke name=\"f\"><parameter name=\"a\">hi</parameter><parameter name=\"z\">2</parameter></invoke>\n"));
        assert!(p.text.ends_with("<|ernie:im_start|>tool\n<ernie:tool_output>one</ernie:tool_output>\n<ernie:tool_output>two</ernie:tool_output><|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>"));
        let mut ordinary = Vec::new();
        let ids = p
            .encode::<()>(|s| {
                ordinary.push(s.to_owned());
                Ok(Vec::new())
            })
            .unwrap();
        assert!(ordinary.iter().any(|s| s.contains("<|ernie:im_end|>")));
        assert_eq!(ids.iter().filter(|&&id| id == 8).count(), 4);
    }
}
