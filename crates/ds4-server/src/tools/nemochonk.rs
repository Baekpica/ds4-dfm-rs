//! `[THINK]reasoning[/THINK]answer`, then `[TOOL_CALLS]name[ARGS]{json}` per
//! call. A call ends at the next `[TOOL_CALLS]` or with the generation.
use super::{find_substr, tool_schema_orders_find, ParsedGenerated};
use crate::parse::{ToolCall, ToolSchemaOrder};
use serde_json::Value;

pub(crate) const THINK: &str = "[THINK]";
pub(crate) const THINK_END: &str = "[/THINK]";
pub(crate) const START: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";

/// (answer, reasoning). The model opens the block itself, so text without
/// the opener is all answer and an unclosed block is all reasoning.
pub(super) fn split(text: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let Some(body) = text.strip_prefix(THINK.as_bytes()) else {
        return (text.to_vec(), Vec::new());
    };
    match find_substr(body, THINK_END.as_bytes()) {
        Some(at) => (body[at + THINK_END.len()..].to_vec(), body[..at].to_vec()),
        None => (Vec::new(), body.to_vec()),
    }
}

/// The call after a `[TOOL_CALLS]` and its length up to the next one.
pub(crate) fn call(tail: &[u8], orders: &[ToolSchemaOrder]) -> Option<(usize, ToolCall)> {
    let tail = std::str::from_utf8(tail).ok()?;
    let (name, rest) = tail.split_once(ARGS)?;
    let name = name.trim();
    let known = orders.is_empty() || tool_schema_orders_find(orders, name).is_some();
    if name.is_empty() || name.contains('[') || !known {
        return None;
    }

    // The JSON value sets the end: a marker spelled inside a string is an argument.
    let mut values = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
    if !values.next()?.ok()?.is_object() {
        return None;
    }
    let (json, after) = rest.split_at(values.byte_offset());
    let after = after.trim_start();
    if !after.is_empty() && !after.starts_with(START) {
        return None;
    }

    let call = ToolCall {
        name: name.into(),
        arguments: json.trim().into(),
        ..Default::default()
    };
    Some((tail.len() - after.len(), call))
}

pub(super) fn parse(text: &[u8], orders: &[ToolSchemaOrder]) -> ParsedGenerated {
    let (body, reasoning) = split(text);
    let mut out = ParsedGenerated {
        reasoning,
        ok: true,
        ..Default::default()
    };
    let at = find_substr(&body, START.as_bytes()).unwrap_or(body.len());
    out.content.extend_from_slice(&body[..at]);

    // Each block starts at a marker; a malformed one leaves the answer as text.
    let mut block = &body[at..];
    while !block.is_empty() {
        let Some((used, call)) = call(&block[START.len()..], orders) else {
            return ParsedGenerated {
                reasoning: out.reasoning,
                content: body,
                ..Default::default()
            };
        };
        let used = START.len() + used;
        out.raw_tool_text
            .push_str(&String::from_utf8_lossy(&block[..used]));
        out.calls.push(call);
        block = &block[used..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(name: &str) -> ToolSchemaOrder {
        ToolSchemaOrder {
            name: name.into(),
            ..Default::default()
        }
    }

    #[test]
    fn splits_reasoning_answer_and_calls() {
        let orders = [order("get_weather"), order("get_time")];
        let out = parse(
            "[THINK]check both[/THINK]One moment.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"부산\"}\
             [TOOL_CALLS]get_time[ARGS]{}"
                .as_bytes(),
            &orders,
        );
        assert!(out.ok);
        assert_eq!(out.reasoning, b"check both");
        assert_eq!(out.content, b"One moment.");
        assert_eq!(out.calls.len(), 2);
        assert_eq!(out.calls[0].name, "get_weather");
        assert_eq!(out.calls[0].arguments, "{\"city\": \"부산\"}");
        assert_eq!(out.calls[1].arguments, "{}");
    }

    #[test]
    fn answer_without_a_block_is_content() {
        let out = parse(b"The tags are [THINK] and [/THINK].", &[]);
        assert!(out.ok && out.reasoning.is_empty());
        assert_eq!(out.content, b"The tags are [THINK] and [/THINK].");

        let out = parse(b"[THINK]cut off", &[]);
        assert!(out.ok && out.content.is_empty());
        assert_eq!(out.reasoning, b"cut off");
    }

    #[test]
    fn marker_inside_an_argument_is_text() {
        let text = b"[THINK]t[/THINK][TOOL_CALLS]write[ARGS]{\"text\": \"[TOOL_CALLS]x[ARGS]{}\"}";
        let out = parse(text, &[order("write")]);
        assert!(out.ok);
        assert_eq!(out.calls.len(), 1);
        assert_eq!(
            out.calls[0].arguments,
            "{\"text\": \"[TOOL_CALLS]x[ARGS]{}\"}"
        );
    }

    #[test]
    fn malformed_calls_stay_content() {
        for bad in [
            "[TOOL_CALLS]f[ARGS]{\"a\": ",
            "[TOOL_CALLS]f[ARGS][1]",
            "[TOOL_CALLS]f[ARGS]{} trailing",
            "[TOOL_CALLS]f{}",
            "[TOOL_CALLS]unknown[ARGS]{}",
            "[TOOL_CALLS][ARGS]{}",
            "[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]",
        ] {
            let text = format!("[THINK]t[/THINK]answer{bad}");
            let out = parse(text.as_bytes(), &[order("f")]);
            assert!(!out.ok && out.calls.is_empty(), "{bad}");
            assert_eq!(out.reasoning, b"t");
            assert_eq!(out.content, format!("answer{bad}").as_bytes(), "{bad}");
        }
    }
}
