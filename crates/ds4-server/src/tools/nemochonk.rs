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

/// The first marker has been consumed. A malformed suffix invalidates every call.
pub(crate) fn terminal_group(block: &[u8], orders: &[ToolSchemaOrder]) -> Option<Vec<ToolCall>> {
    let mut tail = std::str::from_utf8(block).ok()?;
    let mut calls = Vec::new();
    loop {
        let (name, rest) = tail.split_once(ARGS)?;
        let name = name.trim();
        let known = orders.is_empty() || tool_schema_orders_find(orders, name).is_some();
        if name.is_empty() || name.contains('[') || !known {
            return None;
        }

        // A marker inside a JSON string belongs to the argument.
        let mut values = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        if !values.next()?.ok()?.is_object() {
            return None;
        }
        let (json, after) = rest.split_at(values.byte_offset());
        calls.push(ToolCall {
            name: name.into(),
            arguments: json.trim().into(),
            ..Default::default()
        });

        let after = after.trim_start();
        if after.is_empty() {
            return Some(calls);
        }
        tail = after.strip_prefix(START)?;
    }
}

pub(super) fn parse(text: &[u8], orders: &[ToolSchemaOrder]) -> ParsedGenerated {
    let (body, reasoning) = split(text);
    let mut out = ParsedGenerated {
        reasoning,
        ok: true,
        ..Default::default()
    };
    let Some(at) = find_substr(&body, START.as_bytes()) else {
        out.content = body;
        return out;
    };
    if let Some(calls) = terminal_group(&body[at + START.len()..], orders) {
        out.content.extend_from_slice(&body[..at]);
        out.raw_tool_text = String::from_utf8_lossy(&body[at..]).into_owned();
        out.calls = calls;
    } else {
        out.ok = false;
        out.content = body;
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
