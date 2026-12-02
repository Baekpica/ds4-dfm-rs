//! Xing writes string parameter values verbatim and other values as JSON.
use super::{find_substr, iquest, split_reasoning_response, ParsedGenerated};
use crate::parse::{ToolCall, ToolSchemaOrder};
use crate::render::{GLM_TOOL_CALL_END, GLM_TOOL_CALL_START};
use crate::stream::ChatFormat;

const PARAM: [&str; 4] = [
    "<param_key>",
    "</param_key>",
    "<param_value>",
    "</param_value>",
];

// A literal closing call tag inside a string parameter belongs to the client.
pub(crate) fn call_end(body: &[u8]) -> Option<usize> {
    let mut p = 0;
    while let Some(off) = body[p..].iter().position(|&b| b == b'<') {
        p += off;
        let tail = &body[p..];
        if tail.starts_with(GLM_TOOL_CALL_END.as_bytes()) {
            return Some(p);
        }
        if let Some(value) = tail.strip_prefix(PARAM[2].as_bytes()) {
            p += PARAM[2].len() + find_substr(value, PARAM[3].as_bytes())? + PARAM[3].len();
        } else {
            p += 1;
        }
    }
    None
}

pub(crate) fn call_body(body: &[u8], orders: &[ToolSchemaOrder]) -> Option<ToolCall> {
    let (call, _) = iquest::read_call(std::str::from_utf8(body).ok()?, orders, PARAM, "")?;
    (!call.name.contains(['<', '>'])).then_some(call)
}

pub(super) fn parse(text: &[u8], thinking: bool, orders: &[ToolSchemaOrder]) -> ParsedGenerated {
    let (body, reasoning) = split_reasoning_response(text, ChatFormat::Xing41, thinking);
    let mut out = ParsedGenerated {
        reasoning,
        ok: true,
        ..Default::default()
    };
    let mut tail = body.as_slice();
    while let Some(at) = find_substr(tail, GLM_TOOL_CALL_START.as_bytes()) {
        out.content.extend_from_slice(&tail[..at]);
        let block = &tail[at..];
        let first = &block[GLM_TOOL_CALL_START.len()..];
        let Some((end, call)) =
            call_end(first).and_then(|at| call_body(&first[..at], orders).map(|call| (at, call)))
        else {
            out.ok = false;
            out.content.extend_from_slice(block);
            return out;
        };
        let used = GLM_TOOL_CALL_START.len() + end + GLM_TOOL_CALL_END.len();
        out.raw_tool_text
            .push_str(&String::from_utf8_lossy(&block[..used]));
        out.calls.push(call);
        tail = &block[used..];
    }
    out.content.extend_from_slice(tail);
    out
}
