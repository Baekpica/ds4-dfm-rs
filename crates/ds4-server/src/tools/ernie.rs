//! The Preview decoder's invoke/parameter envelope. A string parameter is
//! verbatim, so JSON-looking strings keep their type from the offered schema.
use super::{
    find_substr, split_reasoning_response, tool_schema_order_prop_type,
    tool_schema_order_prop_type_first, tool_schema_orders_find, ParsedGenerated,
};
use crate::parse::{ToolCall, ToolSchemaOrder};
use crate::stream::ChatFormat;
use serde_json::{Map, Value};

pub(crate) const START: &str = "<ernie:tool_call>";
pub(crate) const END: &str = "</ernie:tool_call>";

fn named_tag<'a>(text: &'a str, tag: &str) -> Option<(&'a str, &'a str)> {
    let tail = text.strip_prefix(tag)?;
    let attr = tail.trim_start();
    if attr.len() == tail.len() {
        return None;
    }
    let (name, next) = attr.strip_prefix("name=\"")?.split_once("\">")?;
    (!name.is_empty() && !name.contains('"')).then_some((name, next))
}

fn value(raw: &str, typ: Option<&str>) -> Option<Value> {
    let parsed = serde_json::from_str::<Value>(raw)
        .ok()
        .filter(|v| !v.is_string());
    match typ {
        Some("string") => Some(raw.into()),
        Some("integer") => parsed.filter(|v| v.is_i64() || v.is_u64()),
        Some("number") => parsed.filter(Value::is_number),
        Some("boolean") => parsed.filter(Value::is_boolean),
        Some("null") => parsed.filter(Value::is_null),
        Some("array") => parsed.filter(Value::is_array),
        Some("object") => parsed.filter(Value::is_object),
        _ => parsed.is_none().then(|| raw.into()),
    }
}

pub(crate) fn group(bytes: &[u8], orders: &[ToolSchemaOrder]) -> Option<Vec<ToolCall>> {
    let mut tail = std::str::from_utf8(bytes).ok()?.trim();
    let mut calls = Vec::new();
    while !tail.is_empty() {
        let (name, rest) = named_tag(tail, "<invoke")?;
        let order = tool_schema_orders_find(orders, name);
        if !orders.is_empty() && order.is_none() {
            return None;
        }
        let mut args = Map::new();
        tail = rest.trim_start();
        while !tail.starts_with("</invoke>") {
            let (key, rest) = named_tag(tail, "<parameter")?;
            let (raw, next) = rest.split_once("</parameter>")?;
            let typ = tool_schema_order_prop_type(order, key)
                .filter(|t| !t.is_empty())
                .or_else(|| tool_schema_order_prop_type_first(order, key));
            if args.insert(key.to_owned(), value(raw, typ)?).is_some() {
                return None;
            }
            tail = next.trim_start();
        }
        tail = tail.strip_prefix("</invoke>")?.trim_start();
        calls.push(ToolCall {
            name: name.into(),
            arguments: Value::Object(args).to_string(),
            ..Default::default()
        });
    }
    (!calls.is_empty()).then_some(calls)
}

pub(super) fn parse(text: &[u8], thinking: bool, orders: &[ToolSchemaOrder]) -> ParsedGenerated {
    let (body, reasoning) = split_reasoning_response(text, ChatFormat::Ernie, thinking);
    let mut out = ParsedGenerated {
        reasoning,
        ok: true,
        ..Default::default()
    };
    let Some(at) = find_substr(&body, START.as_bytes()) else {
        out.content = body;
        return out;
    };
    out.content.extend_from_slice(&body[..at]);
    let block = &body[at + START.len()..];
    if let Some(calls) = block
        .strip_suffix(END.as_bytes())
        .and_then(|v| group(v, orders))
    {
        out.calls = calls;
        out.raw_tool_text = String::from_utf8_lossy(&body[at..]).into_owned();
    } else {
        out.ok = false;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_strings_and_numbers_distinct() {
        let order = ToolSchemaOrder {
            name: "f".into(),
            prop: vec!["x".into(), "y".into()],
            prop_type: vec!["integer".into(), "string".into()],
            ..Default::default()
        };
        let call = br#"<invoke name="f"><parameter name="x">42</parameter><parameter name="y">42</parameter></invoke>"#;
        assert_eq!(
            group(call, &[order]).unwrap()[0].arguments,
            r#"{"x":42,"y":"42"}"#
        );
        assert!(group(call, &[]).is_none());
    }
}
