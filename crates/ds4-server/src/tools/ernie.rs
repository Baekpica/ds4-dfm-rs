//! The Preview decoder's invoke/parameter envelope. A string parameter is
//! verbatim, so JSON-looking strings keep their type from the offered schema.
use super::{
    find_substr, split_reasoning_response, tool_schema_order_prop_type, tool_schema_orders_find,
    ParsedGenerated,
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

fn value(raw: &str, key: &str, order: Option<&ToolSchemaOrder>) -> Option<Value> {
    let scalar = tool_schema_order_prop_type(order, key).filter(|t| !t.is_empty());
    let members = order.and_then(|s| s.prop_type_lists.iter().find(|(name, _)| name == key));
    let allows = |kind: &str| match (scalar, members) {
        (Some(ty), _) => ty == kind,
        (_, Some((_, types))) => types.iter().any(|ty| ty == kind),
        _ => true,
    };
    let candidate = serde_json::from_str::<Value>(raw).ok().filter(|v| match v {
        Value::Number(n) => {
            allows("number")
                || (allows("integer")
                    && (n.is_i64()
                        || n.is_u64()
                        || n.as_f64()
                            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)))
        }
        Value::Bool(_) => allows("boolean"),
        Value::Null => allows("null"),
        Value::Array(_) => allows("array"),
        Value::Object(_) => allows("object"),
        Value::String(_) => false, // Quotation marks belong to the verbatim string.
    });
    match (allows("string"), candidate) {
        (true, None) => Some(raw.into()),
        (false, parsed) => parsed,
        (true, Some(_)) => None,
    }
}

fn group(bytes: &[u8], orders: &[ToolSchemaOrder]) -> Option<Vec<ToolCall>> {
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
            if args
                .insert(key.to_owned(), value(raw, key, order)?)
                .is_some()
            {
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

pub(crate) fn terminal_group(
    block: &[u8],
    orders: &[ToolSchemaOrder],
) -> Option<(usize, Vec<ToolCall>)> {
    let end = find_substr(block, END.as_bytes())?;
    let used = end + END.len();
    if !std::str::from_utf8(&block[used..]).ok()?.trim().is_empty() {
        return None;
    }
    Some((used, group(&block[..end], orders)?))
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
    if let Some((used, calls)) = terminal_group(block, orders) {
        out.calls = calls;
        out.raw_tool_text =
            String::from_utf8_lossy(&body[at..at + START.len() + used]).into_owned();
    } else {
        out.content.extend_from_slice(&body[at..]);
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
    #[test]
    fn nullable_and_ambiguous_type_lists_follow_the_offered_schema() {
        let req = crate::parse::parse_chat_request(
            &Default::default(),
            r#"{
            "messages":[{"role":"user","content":"test"}],"tools":[{"type":"function",
            "function":{"name":"f","parameters":{"type":"object","properties":{
            "n":{"type":["integer","null"]},"mixed":{"type":["integer","string"]}}}}}]}"#,
        )
        .unwrap();
        for (key, raw, expected) in [
            ("n", "null", Some("null")),
            ("n", "42", Some("42")),
            ("mixed", "42", None),
            ("mixed", "abc", Some(r#""abc""#)),
        ] {
            let body =
                format!(r#"<invoke name="f"><parameter name="{key}">{raw}</parameter></invoke>"#);
            let args = group(body.as_bytes(), &req.tool_orders)
                .map(|r| serde_json::from_str::<Value>(&r[0].arguments).unwrap()[key].to_string());
            assert_eq!(args.as_deref(), expected);
        }
    }
}
