//! INTELLECT-4 output, read as vLLM's `parser/intellect4.py` (641c85ec) does.
//! Untagged text is reasoning, the content of a user block is the answer and
//! a tool block is a call, in any order and number:
//!
//! ```text
//! reasoning <user><content>answer</content></user>
//!   <tool><name>f</name><content>
//!     <arg><name>key</name><content>value</content></arg></content></tool>
//! ```
//!
//! A tag is spelled `<｜name｜>` and nothing separates the tags. The server
//! reads text, so a tag spelled in ordinary tokens counts as the tag.
use super::gemma4::channels::{Kind, Span};
use super::{find_substr, ParsedGenerated};
use crate::parse::{ToolCall, ToolSchemaOrder};
use crate::stream::utf8_stream_safe_len;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const USER: &str = "<｜user｜>";
pub(crate) const USER_END: &str = "</｜user｜>";
pub(crate) const TOOL: &str = "<｜tool｜>";
pub(crate) const TOOL_END: &str = "</｜tool｜>";
/// What a required call starts with.
pub(crate) const FORCED_CALL: &str = "<｜tool｜><｜name｜>";
const NAME: &str = "<｜name｜>";
const NAME_END: &str = "</｜name｜>";
const FIELD: &str = "<｜content｜>";
const FIELD_END: &str = "</｜content｜>";
const ARG: &str = "<｜arg｜>";
const ARG_START: &str = "<｜arg｜><｜name｜>";
const KEY_END: &str = "</｜name｜><｜content｜>";
const VALUE_END: &str = "</｜content｜></｜arg｜>";

/// Distinct `$ref`s followed for one value; a deeper schema admits any type.
const MAX_REFS: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    #[default]
    Reasoning,
    // In a user block outside its content: an optional name, never published.
    Header,
    Message,
    Call,
}

type Marks = [(&'static str, State)];

impl State {
    // What the text is, and the tags that end it.
    fn grammar(self) -> (Option<Kind>, &'static Marks) {
        match self {
            State::Reasoning => (
                Some(Kind::Thought),
                &[(USER, State::Header), (TOOL, State::Call)],
            ),
            State::Header => (
                None,
                &[(FIELD, State::Message), (USER_END, State::Reasoning)],
            ),
            State::Message => (
                Some(Kind::Text),
                &[(FIELD_END, State::Header), (USER_END, State::Reasoning)],
            ),
            State::Call => (Some(Kind::Call), &[(TOOL_END, State::Reasoning)]),
        }
    }
}

// The bytes at the end of `text` that could begin a tag.
fn held(text: &[u8], marks: &Marks) -> usize {
    marks
        .iter()
        .filter_map(|(tag, _)| {
            (1..tag.len().min(text.len() + 1))
                .rev()
                .find(|&n| text.ends_with(&tag.as_bytes()[..n]))
        })
        .max()
        .unwrap_or(0)
}

/// Splits append-only output into spans; a call comes whole.
#[derive(Clone, Debug, Default)]
pub(crate) struct Scanner {
    pos: usize,
    // No closing tag begins before here: a long call is searched once.
    seen: usize,
    state: State,
    // The block has published text, so its end is worth reporting.
    open: bool,
    /// Where the first call opened, and whether any call has closed.
    pub(crate) call_start: Option<usize>,
    pub(crate) call_closed: bool,
}

impl Scanner {
    /// The last byte of `len` is reasoning. A turn opens with it; after a
    /// block it starts with its text, so a finished reply is not reasoning.
    pub(crate) fn reasoning(&self, len: usize) -> bool {
        self.state == State::Reasoning && !self.call_due(len)
    }

    /// Where a call that has not closed begins.
    pub(crate) fn open_call(&self) -> Option<usize> {
        (self.state == State::Call).then(|| self.pos - TOOL.len())
    }

    /// A block closed or a call opened with the last byte of `len`: where a
    /// required call goes on.
    pub(crate) fn call_due(&self, len: usize) -> bool {
        len > 0
            && self.pos == len
            && !self.open
            && matches!(self.state, State::Reasoning | State::Call)
    }

    pub(crate) fn advance(&mut self, raw: &[u8], final_: bool) -> Option<Span> {
        while self.pos < raw.len() {
            let (kind, marks) = self.state.grammar();
            let from = self.seen.clamp(self.pos, raw.len());
            let rest = &raw[from..];
            let next = marks
                .iter()
                .filter_map(|&(tag, state)| {
                    find_substr(rest, tag.as_bytes()).map(|at| (from + at, tag, state))
                })
                .min_by_key(|next| next.0);

            if next.is_none() && !final_ && matches!(kind, None | Some(Kind::Call)) {
                self.seen = raw.len() - held(rest, marks);
                return None;
            }
            let end = match next {
                Some((at, ..)) => at,
                None if final_ => raw.len(),
                None => raw.len() - held(rest, marks),
            };
            let end = utf8_stream_safe_len(raw, self.pos, end, final_);
            let body = self.pos..end;
            let closed = next.is_some();
            let publish = !body.is_empty() || (closed && self.open);

            if let Some((at, tag, state)) = next {
                if state == State::Call {
                    self.call_start.get_or_insert(at);
                }
                self.call_closed |= self.state == State::Call;
                self.pos = at + tag.len();
                self.state = state;
                self.open = false;
            } else {
                self.pos = end;
                self.open |= publish;
            }
            if let Some(kind) = kind.filter(|_| publish) {
                return Some(Span { kind, body, closed });
            }
            if !closed {
                return None;
            }
        }
        None
    }
}

/// `recovered` marks a last call its generation did not close.
pub(super) fn parse(text: &[u8], orders: &[ToolSchemaOrder]) -> ParsedGenerated {
    let mut out = ParsedGenerated {
        ok: true,
        ..Default::default()
    };
    let mut scanner = Scanner::default();
    while let Some(span) = scanner.advance(text, true) {
        let body = &text[span.body];
        match span.kind {
            Kind::Thought => out.reasoning.extend_from_slice(body),
            Kind::Text => out.content.extend_from_slice(body),
            Kind::Call => {
                if let Some(call) = call(&String::from_utf8_lossy(body), orders) {
                    out.calls.push(call);
                    out.recovered = !span.closed;
                }
            }
        }
    }
    out
}

// `<name>N</name><content>arguments</content>`, cut anywhere by the turn's
// end. A call without a name is dropped.
fn call(body: &str, orders: &[ToolSchemaOrder]) -> Option<ToolCall> {
    let (_, named) = body.split_once(NAME)?;
    let (name, rest) = named.split_once(NAME_END).unwrap_or((named, ""));
    if name.is_empty() {
        return None;
    }

    let schema = super::tool_schema_orders_find(orders, name)
        .and_then(|order| serde_json::from_str::<Value>(&order.parameters).ok())
        .unwrap_or_default();
    let mut args = Map::new();
    let mut rest = rest.split_once(FIELD).map_or("", |(_, args)| args);
    while let Some((_, arg)) = rest.split_once(ARG_START) {
        // A cut argument is left out.
        let Some((key, value)) = arg.split_once(KEY_END) else {
            break;
        };
        let Some(end) = value_end(value) else {
            break;
        };
        let property = schema["properties"]
            .get(key)
            .unwrap_or(&schema["additionalProperties"]);
        let types = admitted(property, &schema, &mut BTreeMap::new());
        args.insert(key.into(), typed(&value[..end], types.as_ref()));
        rest = &value[end + VALUE_END.len()..];
    }
    Some(ToolCall {
        name: name.into(),
        arguments: Value::Object(args).to_string(),
        ..Default::default()
    })
}

// A value may spell its own closing tags: they end it only before the next
// argument or the end of the body.
fn value_end(text: &str) -> Option<usize> {
    text.match_indices(VALUE_END).map(|(at, _)| at).find(|at| {
        let next = text[at + VALUE_END.len()..].trim_start();
        let end = next.strip_prefix(FIELD_END).unwrap_or(next);
        next.starts_with(ARG) || end.trim_start().is_empty()
    })
}

type Types<'a> = BTreeSet<&'a str>;

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.to_string().contains(['.', 'e', 'E']) => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

// JSON types a schema admits through unions and local references; None admits
// any. `refs` keeps each reference's answer, which also ends a cycle.
fn admitted<'a>(
    schema: &'a Value,
    root: &'a Value,
    refs: &mut BTreeMap<&'a str, Option<Types<'a>>>,
) -> Option<Types<'a>> {
    let mut found: Vec<Types> = Vec::new();
    match &schema["type"] {
        Value::String(ty) => found.push([ty.as_str()].into()),
        Value::Array(types) => found.push(types.iter().filter_map(Value::as_str).collect()),
        _ => {}
    }
    if let Some(value) = schema.get("const") {
        found.push([json_type(value)].into());
    }
    if let Some(values) = schema["enum"].as_array() {
        found.push(values.iter().map(json_type).collect());
    }
    if let Some(path) = schema["$ref"].as_str() {
        if !refs.contains_key(path) && refs.len() < MAX_REFS {
            refs.insert(path, None);
            let target = path.strip_prefix('#').and_then(|p| root.pointer(p));
            let types = target.and_then(|target| admitted(target, root, refs));
            refs.insert(path, types);
        }
        found.extend(refs.get(path).cloned().flatten());
    }
    for key in ["anyOf", "oneOf"] {
        let Some(branches) = schema[key].as_array().filter(|b| !b.is_empty()) else {
            continue;
        };
        let union: Option<Vec<Types>> = branches
            .iter()
            .map(|branch| admitted(branch, root, refs))
            .collect();
        found.extend(union.map(|types| types.into_iter().flatten().collect()));
    }
    for part in schema["allOf"].as_array().into_iter().flatten() {
        found.extend(admitted(part, root, refs));
    }
    for types in &mut found {
        // An integer is also a number.
        if types.contains("number") {
            types.insert("integer");
        }
    }
    found.into_iter().reduce(|a, b| &a & &b)
}

// The JSON a value spells. Where the schema admits a string, the text stays
// unless it spells another admitted type.
fn typed(raw: &str, types: Option<&Types>) -> Value {
    let admits = |value: &Value| {
        types.is_none_or(|types| {
            !types.contains("string") || (!value.is_string() && types.contains(json_type(value)))
        })
    };
    serde_json::from_str(raw)
        .ok()
        .filter(admits)
        .unwrap_or_else(|| raw.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn message(text: &str) -> String {
        format!("{USER}{FIELD}{text}{FIELD_END}{USER_END}")
    }

    fn call_text(name: &str, args: &[(&str, &str)], gap: &str) -> String {
        let args: String = args
            .iter()
            .map(|(key, value)| format!("{gap}{ARG_START}{key}{KEY_END}{value}{VALUE_END}"))
            .collect();
        format!("{TOOL}{NAME}{name}{NAME_END}{FIELD}{args}{gap}{FIELD_END}{TOOL_END}")
    }

    fn order(name: &str, parameters: Value) -> ToolSchemaOrder {
        ToolSchemaOrder {
            name: name.into(),
            parameters: parameters.to_string(),
            ..Default::default()
        }
    }

    fn weather() -> Vec<ToolSchemaOrder> {
        vec![order(
            "get_weather",
            json!({"properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "units": {"type": ["string", "null"]},
            }}),
        )]
    }

    // (reasoning, content, calls), checked against the spans of every split.
    fn read(raw: &str, orders: &[ToolSchemaOrder]) -> (String, String, Vec<(String, Value)>) {
        let text = |bytes: &[u8]| String::from_utf8(bytes.to_vec()).unwrap();
        let out = parse(raw.as_bytes(), orders);
        let want = (text(&out.reasoning), text(&out.content));
        for split in 0..=raw.len() {
            let mut scanner = Scanner::default();
            let (mut reasoning, mut content) = (Vec::new(), Vec::new());
            for (cut, last) in [(split, false), (raw.len(), true)] {
                while let Some(span) = scanner.advance(&raw.as_bytes()[..cut], last) {
                    let body = &raw.as_bytes()[span.body];
                    match span.kind {
                        Kind::Thought => reasoning.extend_from_slice(body),
                        Kind::Text => content.extend_from_slice(body),
                        Kind::Call => {}
                    }
                }
            }
            assert_eq!((text(&reasoning), text(&content)), want, "split {split}");
        }
        let calls = out
            .calls
            .iter()
            .map(|c| (c.name.clone(), serde_json::from_str(&c.arguments).unwrap()))
            .collect();
        (want.0, want.1, calls)
    }

    // The cases of vLLM's tests/parser/engine/test_intellect4.py.
    #[test]
    fn blocks_of_the_reference_parser() {
        let one = |name: &str, args: Value| vec![(name.to_owned(), args)];
        let args = [
            ("city", "Paris"),
            ("days", "2"),
            ("units", "null"),
            ("extra", "7"),
        ];
        for (raw, reasoning, content, calls) in [
            (
                format!(
                    "확인할게.{}{}",
                    message("네."),
                    call_text("get_weather", &args, "")
                ),
                "확인할게.",
                "네.",
                one(
                    "get_weather",
                    json!({"city": "Paris", "days": 2, "units": null, "extra": 7}),
                ),
            ),
            ("just thinking".into(), "just thinking", "", vec![]),
            (
                format!("r{USER}{NAME}bot{NAME_END}{FIELD}hi{FIELD_END}{USER_END}"),
                "r",
                "hi",
                vec![],
            ),
            (
                format!(
                    "a{}c{}{}e",
                    message("b"),
                    call_text("get_weather", &[], ""),
                    message("d")
                ),
                "ace",
                "bd",
                one("get_weather", json!({})),
            ),
            (
                format!(
                    "think \n{}{}",
                    message(" spaced \n"),
                    call_text("get_weather", &[("city", " x ")], " \n\t")
                ),
                "think \n",
                " spaced \n",
                one("get_weather", json!({"city": " x "})),
            ),
            (format!("{USER}{FIELD}cut off"), "", "cut off", vec![]),
            (format!("r{USER}"), "r", "", vec![]),
            (
                format!("{TOOL}{FIELD}{FIELD_END}{TOOL_END}"),
                "",
                "",
                vec![],
            ),
        ] {
            assert_eq!(
                read(&raw, &weather()),
                (reasoning.into(), content.into(), calls),
                "{raw}"
            );
        }
    }

    #[test]
    fn arguments_of_the_reference_parser() {
        let calls = |raw: &str| parse(raw.as_bytes(), &weather());
        // Cut inside the last value: the complete arguments remain.
        let whole = call_text("get_weather", &[("city", "P"), ("days", "2")], "");
        let cut = &whole[..whole.rfind(VALUE_END).unwrap()];
        let out = calls(cut);
        assert!(out.recovered);
        assert_eq!(out.calls[0].arguments, r#"{"city":"P"}"#);
        assert!(!calls(&whole).recovered);
        assert_eq!(calls(&format!("{TOOL}{NAME}f")).calls[0].arguments, "{}");
        // Keys and nested members keep the model's order.
        let out = calls(&call_text(
            "f",
            &[("z", r#"{"b":1,"a":2.50}"#), ("a", "x")],
            "",
        ));
        assert_eq!(out.calls[0].arguments, r#"{"z":{"b":1,"a":2.50},"a":"x"}"#);
        // Closing tags inside a value end it only before another argument.
        let spelled = format!("see {VALUE_END} here");
        let out = calls(&call_text("get_weather", &[("city", &spelled)], ""));
        assert_eq!(
            serde_json::from_str::<Value>(&out.calls[0].arguments).unwrap(),
            json!({"city": spelled})
        );
        let next = format!("x{VALUE_END}{ARG_START}days{KEY_END}9");
        let out = calls(&call_text("get_weather", &[("city", &next)], ""));
        assert_eq!(out.calls[0].arguments, r#"{"city":"x","days":9}"#);
    }

    #[test]
    fn values_follow_the_schema() {
        let filter = json!({"type": "object", "properties": {"limit": {"type": "integer"}}});
        let defs = json!({
            "Filter": filter, "Ref": {"$ref": "#/$defs/Filter"}, "Level": {"enum": [1, 2]},
            "To": {"type": "string"}, "Loop": {"$ref": "#/$defs/Loop"}
        });
        let optional = |name: &str| json!({"anyOf": [{"$ref": name}, {"type": "null"}]});
        let either = json!({"anyOf": [{"type": "string"}, {"type": "array"}]});
        for (schema, raw, want) in [
            (
                json!({"$ref": "#/$defs/Ref"}),
                r#"{"limit": 3}"#,
                json!({"limit": 3}),
            ),
            (json!({"$ref": "#/$defs/Loop"}), "2", json!(2)),
            (json!({"$ref": "#/$defs/To"}), "2", json!("2")),
            (optional("#/$defs/Level"), "2", json!(2)),
            (optional("#/$defs/Level"), "null", json!(null)),
            (optional("#/$defs/To"), "null", json!(null)),
            (either.clone(), "2024", json!("2024")),
            (either, r#"["a"]"#, json!(["a"])),
            (json!({"type": "number"}), "NaN", json!("NaN")),
            (json!({"type": ["string", "integer"]}), "2.0", json!("2.0")),
            (json!({"type": ["string", "number"]}), "2", json!(2)),
            (json!({"type": "string"}), r#""q""#, json!(r#""q""#)),
            (json!({}), r#"{"a": 1}"#, json!({"a": 1})),
            (json!({}), "hello", json!("hello")),
            (json!(true), "7", json!(7)),
        ] {
            let orders = [order(
                "go",
                json!({"$defs": defs, "properties": {"to": schema}}),
            )];
            let out = parse(call_text("go", &[("to", raw)], "").as_bytes(), &orders);
            let args: Value = serde_json::from_str(&out.calls[0].arguments).unwrap();
            assert_eq!(args["to"], want, "{raw}");
        }
        let extra = json!({"additionalProperties": {"type": "string"}});
        let out = parse(
            call_text("go", &[("any", "5")], "").as_bytes(),
            &[order("go", extra)],
        );
        assert_eq!(out.calls[0].arguments, r#"{"any":"5"}"#);
    }

    // Each definition names the next one twice, and the chain is longer than
    // the walk follows: without the memo and its bound this never returns.
    #[test]
    fn hostile_references_stay_bounded() {
        let defs: Map<String, Value> = (0..5000)
            .map(|i| {
                let next = json!({"$ref": format!("#/$defs/{}", i + 1)});
                (i.to_string(), json!({"anyOf": [next, next]}))
            })
            .collect();
        let schema = json!({"$defs": defs, "properties": {"to": {"$ref": "#/$defs/0"}}});
        let out = parse(
            call_text("go", &[("to", "5")], "").as_bytes(),
            &[order("go", schema)],
        );
        assert_eq!(out.calls[0].arguments, r#"{"to":5}"#);
    }
}
