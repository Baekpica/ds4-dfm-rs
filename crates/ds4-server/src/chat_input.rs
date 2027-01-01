//! API normalization for the shared template adapter. This module carries
//! structured messages and tool values; model Jinja owns input grammar.

use ds4_core::chat_template::{ChatOptions, Template};
use ds4_core::{ChatThinkMode, LiteralSpan, Variant};
use serde_json::{json, Value};

use crate::generate::GenerateError;
use crate::parse::{ChatMsg, ChatPart, ParsedRequest};
use crate::route::{Api, ReqKind, ThinkMode};

pub(crate) fn renders_history(model_id: i32, template: Option<&Template>) -> bool {
    template.is_some()
        || model_id == Variant::Ernie55FlashPreviewVq as i32
        || model_id == Variant::NemochonkFlashVq as i32
        || model_id == Variant::Intellect4 as i32
}

/// Whether tokens that spell a prompt may stand for its own. A template may
/// rewrite earlier turns, so there the prompt's tokens decide. INTELLECT-4
/// repeats a turn byte for byte, however the model split its words.
#[cfg(any(feature = "native", test))]
pub(crate) fn same_prompt(
    model_id: i32,
    template: Option<&Template>,
    held: &[i32],
    prompt: &[i32],
) -> bool {
    use ds4_core::intellect4_chat::tags;

    if model_id == Variant::Intellect4 as i32 {
        return tags(held).eq(tags(prompt));
    }
    !renders_history(model_id, template) || held == prompt
}

/// The tokens that continue `held` to a prompt's end, if the prompt starts
/// with them: its own, or INTELLECT-4's in the split the model sampled.
#[cfg(any(feature = "native", test))]
pub(crate) fn continued(
    model_id: i32,
    held: &[i32],
    text: &[u8],
    prompt: &[i32],
    spell: impl Fn(i32) -> Vec<u8>,
    encode: impl Fn(&[u8]) -> Vec<i32>,
) -> Option<Vec<i32>> {
    if prompt.len() > held.len() && prompt.starts_with(held) {
        return Some(prompt.to_vec());
    }
    if model_id != Variant::Intellect4 as i32 {
        return None;
    }

    let mut rest = text;
    for &token in held {
        rest = rest.strip_prefix(spell(token).as_slice())?;
    }
    let mut tokens = held.to_vec();
    tokens.extend(encode(rest));
    (!rest.is_empty() && same_prompt(model_id, None, &tokens, prompt)).then_some(tokens)
}

fn nemo_prompt(parsed: &ParsedRequest) -> Result<ds4_core::nemo_chat::Prompt, GenerateError> {
    use ds4_core::nemo_chat::Effort;

    // The model reasons at every effort; disabled thinking takes the lowest.
    let effort = match parsed.think_mode {
        ThinkMode::None | ThinkMode::Low => Effort::Low,
        ThinkMode::High => Effort::High,
        ThinkMode::Max => Effort::Max,
    };
    let sizes = parsed
        .images
        .iter()
        .map(|img| ds4_core::nemo_image_size(&img.data))
        .collect::<Result<Vec<_>, _>>()
        .map_err(input_error)?;
    ds4_core::nemo_chat::render(&messages(parsed)?, &tools(parsed)?, effort, &sizes)
        .map_err(input_error)
}

fn intellect4_prompt(
    parsed: &ParsedRequest,
) -> Result<ds4_core::intellect4_chat::Prompt, GenerateError> {
    let depth = ds4_core::intellect4_chat::depth(chat_mode(parsed.think_mode));
    ds4_core::intellect4_chat::render(&messages(parsed)?, &tools(parsed)?, depth)
        .map_err(input_error)
}

fn chat_mode(mode: ThinkMode) -> ChatThinkMode {
    match mode {
        ThinkMode::None => ChatThinkMode::None,
        ThinkMode::Low => ChatThinkMode::Low,
        ThinkMode::High => ChatThinkMode::High,
        ThinkMode::Max => ChatThinkMode::Max,
    }
}

fn ernie_prompt(parsed: &ParsedRequest) -> Result<ds4_core::ernie_chat::Prompt, GenerateError> {
    let effort = if parsed.think_mode == ThinkMode::None {
        None
    } else {
        Some(parsed.effort.name.unwrap_or("high"))
    };
    ds4_core::ernie_chat::render(
        &messages(parsed)?,
        &tools(parsed)?,
        effort,
        parsed.parallel_tool_calls,
    )
    .map_err(input_error)
}

/// The V4.1 DSML prompt and its caller spans.  The renderer is the family's
/// input grammar (no chat template ships), and its tokenizer owns <｜System｜>.
fn v41_prompt(parsed: &ParsedRequest) -> Result<(Vec<u8>, Vec<LiteralSpan>), GenerateError> {
    let head = crate::render::dsml_head(
        Variant::DeepSeek41Flash as i32,
        crate::render::DSML_SYSTEM_TOKEN,
    )
    .with_effort(parsed.effort.head_budget());
    Ok(crate::render::render_dsml_spans(
        &parsed.messages,
        &parsed.tool_schemas,
        parsed.think_mode,
        parsed.tool_choice,
        head,
    )?)
}

pub(crate) fn render_model(
    template: Option<&Template>,
    model_id: i32,
    parsed: &ParsedRequest,
    system_token: &str,
) -> Result<Vec<u8>, GenerateError> {
    if model_id == Variant::Ernie55FlashPreviewVq as i32 && parsed.kind == ReqKind::Chat {
        return Ok(ernie_prompt(parsed)?.text.into_bytes());
    }
    if model_id == Variant::NemochonkFlashVq as i32 && parsed.kind == ReqKind::Chat {
        return Ok(nemo_prompt(parsed)?.text.into_bytes());
    }
    if model_id == Variant::Intellect4 as i32 {
        return match parsed.kind {
            ReqKind::Chat => Ok(intellect4_prompt(parsed)?.text.into_bytes()),
            ReqKind::Completion => Ok(parsed.prompt_text.clone().unwrap_or_default().into_bytes()),
        };
    }
    if let Some(template) = template {
        return render(template, model_id, parsed);
    }
    // The C-rendered DSML families ship no chat template — the engine's own
    // renderer is their input grammar (server_parse_chat.c:205) — so the base
    // V4 family (Flash) and V4.1 (DeepSeek41Flash) take render_prompt directly.
    if model_id == Variant::Flash as i32
        || model_id == Variant::DeepSeek41Flash as i32
        || parsed.kind == ReqKind::Completion
    {
        return crate::generate::render_prompt_ex(
            parsed,
            model_id,
            crate::render::dsml_head(model_id, system_token)
                .with_effort(parsed.effort.head_budget()),
        );
    }
    Err(input_error(
        "missing chat_template.jinja or tokenizer.chat_template",
    ))
}

pub fn render(
    template: &Template,
    model_id: i32,
    parsed: &ParsedRequest,
) -> Result<Vec<u8>, GenerateError> {
    if parsed.kind == ReqKind::Completion {
        return Ok(parsed.prompt_text.clone().unwrap_or_default().into_bytes());
    }
    let mut messages = messages(parsed)?;
    if model_id != ds4_core::Variant::IQuestQ1 as i32
        && model_id != ds4_core::Variant::Hy4FlashMxq as i32
        && model_id != ds4_core::Variant::Hy41FlashVq as i32
    {
        // IQuest and Hy4 preserve the developer role in the source template.
        for message in &mut messages {
            if message["role"] == "developer" {
                message["role"] = "system".into();
            }
        }
    }
    prepare_image_text(model_id, &mut messages);
    let mut tools = tools(parsed)?;
    let ling_media = ds4_core::ling32_media::serves(model_id);
    if ling_media {
        messages
            .iter_mut()
            .chain(&mut tools)
            .for_each(escape_ling32);
    }
    let mode = chat_mode(parsed.think_mode);
    let options = ChatOptions::new(model_id, mode).with_name(parsed.effort.name);
    let text = template
        .render_chat(&messages, &tools, options)
        .map_err(input_error)?;
    if ling_media {
        return Ok(ds4_core::ling32_media::escape_rendered(&text).into_bytes());
    }
    Ok(text.into_bytes())
}

// The processor of Ling-3.2 and 3.3 escapes its media markers in every
// conversation and tool string, so user text never becomes a media token.
fn escape_ling32(value: &mut Value) {
    match value {
        Value::String(text) => *text = ds4_core::ling32_media::escape(text),
        Value::Array(items) => items.iter_mut().for_each(escape_ling32),
        Value::Object(map) => map.values_mut().for_each(escape_ling32),
        _ => {}
    }
}

fn tools(parsed: &ParsedRequest) -> Result<Vec<Value>, GenerateError> {
    serde_json::Deserializer::from_str(&parsed.tool_schemas)
        .into_iter::<Value>()
        .map(|value| {
            value.map(|function| {
                let function = match function {
                    Value::Object(fields) => Value::Object(
                        fields
                            .into_iter()
                            // Responses puts the tool discriminator beside the
                            // function fields; Jinja receives a nested function.
                            .filter(|(key, _)| parsed.api != Api::Responses || key != "type")
                            .map(|(key, value)| {
                                (
                                    if key == "input_schema" {
                                        "parameters".into()
                                    } else {
                                        key
                                    },
                                    value,
                                )
                            })
                            .collect(),
                    ),
                    other => other,
                };
                json!({"type":"function", "function":function})
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(input_error)
}

// The text view feeds logging and prefix hints. The token view preserves
// renderer-owned control IDs even when the same bytes occur in user content.
pub(crate) fn encode_request(
    model_id: i32,
    parsed: &ParsedRequest,
    render: impl FnOnce() -> Result<Vec<u8>, GenerateError>,
    mut ordinary: impl FnMut(&str) -> Result<Vec<i32>, GenerateError>,
    rendered: impl FnOnce(&[u8], &[LiteralSpan]) -> Result<Vec<i32>, GenerateError>,
) -> Result<(Vec<u8>, Vec<i32>), GenerateError> {
    if model_id == Variant::Ernie55FlashPreviewVq as i32 && parsed.kind == ReqKind::Chat {
        let p = ernie_prompt(parsed)?;
        let ids = p.encode(ordinary)?;
        return Ok((p.text.into_bytes(), ids));
    }
    if model_id == Variant::NemochonkFlashVq as i32 && parsed.kind == ReqKind::Chat {
        let p = nemo_prompt(parsed)?;
        let ids = p.encode(ordinary)?;
        return Ok((p.text.into_bytes(), ids));
    }
    if model_id == Variant::Intellect4 as i32 && parsed.kind == ReqKind::Chat {
        let p = intellect4_prompt(parsed)?;
        let ids = p.encode(ordinary)?;
        return Ok((p.text.into_bytes(), ids));
    }
    if model_id == Variant::DeepSeek41Flash as i32 && parsed.kind == ReqKind::Chat {
        let (prompt, spans) = v41_prompt(parsed)?;
        let ids = rendered(&prompt, &spans)?;
        return Ok((prompt, ids));
    }
    let prompt = render()?;
    let ids = if parsed.kind == ReqKind::Completion {
        let mut ids = ordinary(std::str::from_utf8(&prompt).unwrap_or(""))?;
        if model_id == Variant::Ernie55FlashPreviewVq as i32 {
            ids.insert(0, 2);
        }
        if model_id == Variant::NemochonkFlashVq as i32 {
            ids.insert(0, ds4_core::nemo_chat::BOS);
        }
        if model_id == Variant::Intellect4 as i32 {
            ids.insert(0, ds4_core::intellect4_chat::BOS_ID);
        }
        ids
    } else {
        rendered(&prompt, &[])?
    };
    Ok((prompt, ids))
}

fn prepare_image_text(model_id: i32, messages: &mut [Value]) {
    use crate::render::{
        syntax_for_model_id, ModelSyntax, GLM_IMAGE, GLM_VISION_END, GLM_VISION_START,
    };

    if syntax_for_model_id(model_id) != ModelSyntax::Glm53 {
        return;
    }
    // GLM's text template does not consume media arrays. The image processor
    // supplies placeholders; native preparation later expands their token spans.
    for message in messages {
        let Some(parts) = message["content"].as_array() else {
            continue;
        };
        let mut text = String::new();
        for part in parts {
            if part["type"] == "image" {
                text.push_str(GLM_VISION_START);
                text.push_str(GLM_IMAGE);
                text.push_str(GLM_VISION_END);
            } else if let Some(value) = part["text"].as_str() {
                text.push_str(value);
            }
        }
        message["content"] = text.into();
    }
}

pub(crate) fn messages(parsed: &ParsedRequest) -> Result<Vec<Value>, GenerateError> {
    let mut out = Vec::new();
    // Anthropic's system field is top-level; the legacy parser stores it last.
    let ordered: Vec<_> = if parsed.api == Api::Anthropic {
        parsed
            .messages
            .iter()
            .filter(|m| m.role == "system")
            .chain(parsed.messages.iter().filter(|m| m.role != "system"))
            .collect()
    } else {
        parsed.messages.iter().collect()
    };
    for msg in ordered {
        if !msg
            .parts
            .iter()
            .any(|p| matches!(p, ChatPart::ToolResult { .. }))
        {
            out.push(message(msg, &msg.parts, &msg.content)?);
            continue;
        }
        let mut parts = Vec::new();
        for part in &msg.parts {
            if let ChatPart::ToolResult { id, content } = part {
                if !parts.is_empty() {
                    out.push(message(msg, &parts, "")?);
                    parts.clear();
                }
                out.push(json!({"role":"tool", "tool_call_id":id, "content":content}));
            } else {
                parts.push(part.clone());
            }
        }
        if !parts.is_empty() {
            out.push(message(msg, &parts, "")?);
        }
    }
    Ok(out)
}

fn message(msg: &ChatMsg, parts: &[ChatPart], fallback: &str) -> Result<Value, GenerateError> {
    let role = &msg.role;
    let mut out = json!({"role":role, "content":content(parts, fallback)});
    if !msg.name.is_empty() {
        out["name"] = msg.name.clone().into();
    }
    if !msg.reasoning.is_empty() {
        out["reasoning_content"] = msg.reasoning.clone().into();
    }
    if !msg.tool_call_id.is_empty() && role == "tool" {
        out["tool_call_id"] = msg.tool_call_id.clone().into();
    }
    if !msg.calls.is_empty() {
        let calls = msg.calls.iter().map(|call| {
            let arguments: Value = serde_json::from_str(if call.arguments.is_empty() { "{}" } else { &call.arguments }).map_err(input_error)?;
            if !arguments.is_object() {
                return Err(input_error("tool call arguments must be a JSON object"));
            }
            Ok(json!({"id":call.id, "type":"function", "function":{"name":call.name,"arguments":arguments}}))
        }).collect::<Result<Vec<_>, GenerateError>>()?;
        out["tool_calls"] = calls.into();
    }
    Ok(out)
}

fn content(parts: &[ChatPart], fallback: &str) -> Value {
    if parts.is_empty() {
        return fallback.into();
    }
    if !parts.iter().any(|p| {
        matches!(
            p,
            ChatPart::Image(_) | ChatPart::Audio(_) | ChatPart::Video(_)
        )
    }) {
        return parts
            .iter()
            .filter_map(|part| match part {
                ChatPart::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>()
            .into();
    }
    parts
        .iter()
        .filter_map(|part| match part {
            ChatPart::Text(text) => Some(json!({"type":"text", "text":text})),
            ChatPart::Image(_) => Some(json!({"type":"image"})),
            ChatPart::Audio(_) => Some(json!({"type":"audio"})),
            ChatPart::Video(_) => Some(json!({"type":"video"})),
            ChatPart::ToolResult { .. } => None,
        })
        .collect::<Vec<_>>()
        .into()
}

fn input_error(error: impl std::fmt::Display) -> GenerateError {
    GenerateError::Engine(format!("chat input: {error}"))
}

#[cfg(test)]
#[path = "chat_history_test.rs"]
mod history_tests;

#[cfg(test)]
mod video_input {
    use super::messages;
    use crate::parse::{parse_chat_request, ParseEnv};

    #[test]
    fn video_part_is_a_video_block() {
        let body = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAAGZ0eXAAAAAAAAAAAA=="}}]}]}"#;
        let parsed = parse_chat_request(&ParseEnv::default(), body).unwrap();
        let rendered = messages(&parsed).unwrap();
        assert_eq!(rendered[0]["content"][0]["type"], "text");
        assert_eq!(rendered[0]["content"][1]["type"], "video");
    }
}

/// One retained tool frontier. The registry owns liveness/TTL; this owns the
/// structured context needed when a client sends only tool results.
#[derive(Clone, Debug)]
pub(crate) struct History {
    request: ParsedRequest,
    calls: Vec<String>,
}

impl History {
    pub(crate) fn capture(
        mut request: ParsedRequest,
        generated: &crate::tools::ParsedGenerated,
    ) -> Self {
        let calls = generated.calls.iter().map(|call| call.id.clone()).collect();
        request.messages.push(ChatMsg {
            role: "assistant".into(),
            content: String::from_utf8_lossy(&generated.content).into_owned(),
            reasoning: String::from_utf8_lossy(&generated.reasoning).into_owned(),
            calls: generated.calls.clone(),
            raw_dsml: generated.raw_dsml.clone(),
            raw_tool_text: generated.raw_tool_text.clone(),
            ..ChatMsg::default()
        });
        Self { request, calls }
    }

    pub(crate) fn matches(&self, parsed: &ParsedRequest) -> bool {
        parsed.api == self.request.api
            && !parsed.live_call_ids.is_empty()
            && parsed
                .live_call_ids
                .iter()
                .all(|id| self.calls.contains(id))
    }

    pub(crate) fn restore(&self, parsed: &mut ParsedRequest) -> Result<bool, GenerateError> {
        if parsed.live_call_ids.is_empty() {
            return Ok(false);
        }
        if !self.matches(parsed) {
            return Err(input_error(
                "tool continuation does not match retained chat history",
            ));
        }
        let has_call = parsed
            .messages
            .iter()
            .any(|msg| msg.calls.iter().any(|call| self.calls.contains(&call.id)));
        if has_call {
            // Full caller history is authoritative, including edits. Fill only
            // reasoning omitted by a protocol that refers to our live frontier.
            if let Some(saved) = self.request.messages.last() {
                for msg in &mut parsed.messages {
                    if msg.reasoning.is_empty()
                        && msg.calls.iter().any(|call| self.calls.contains(&call.id))
                    {
                        msg.reasoning.clone_from(&saved.reasoning);
                    }
                }
            }
        } else {
            let mut history = self.request.messages.clone();
            let mut tail = parsed.messages.clone();
            let current_system: Vec<_> = tail
                .iter()
                .filter(|m| m.role == "system" || m.role == "developer")
                .cloned()
                .collect();
            if !current_system.is_empty() {
                history.retain(|m| m.role != "system" && m.role != "developer");
                history.splice(0..0, current_system);
            }
            tail.retain(|m| m.role != "system" && m.role != "developer");
            for msg in &mut tail {
                for part in &mut msg.parts {
                    match part {
                        ChatPart::Image(index) => *index += self.request.images.len(),
                        ChatPart::Audio(index) => *index += self.request.audios.len(),
                        ChatPart::Video(index) => *index += self.request.videos.len(),
                        _ => {}
                    }
                }
            }
            history.extend(tail);
            parsed.messages = history;
            parsed
                .images
                .splice(0..0, self.request.images.iter().cloned());
            parsed
                .audios
                .splice(0..0, self.request.audios.iter().cloned());
            parsed
                .videos
                .splice(0..0, self.request.videos.iter().cloned());
        }
        if parsed.tool_schemas.is_empty() && parsed.tool_choice != crate::parse::ToolChoice::None {
            parsed.tool_schemas.clone_from(&self.request.tool_schemas);
            parsed.tool_orders.clone_from(&self.request.tool_orders);
            parsed.has_tools = !parsed.tool_schemas.is_empty();
        }
        Ok(true)
    }
}
