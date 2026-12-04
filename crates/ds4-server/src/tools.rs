//! Generated-message tool parse + serial semantic accumulator from
//! `ds4_server.c` at v0.6.5-dfm. DSML greedy / required-prefix sampling
//! and corrective retry (`retry`) are host-owned.

use crate::dsml::{
    dsml_decode_state_is_syntax, DsmlDecodeState, DsmlDecodeTracker, SampleOverride, SamplePolicy,
    ToolSyntax,
};
use crate::json::{json_escape_bytes, json_minify_raw_value, json_raw_value, json_string, Json};
use crate::parse::{ToolCall, ToolSchemaOrder};
use crate::render::{
    syntax_for_model_id, ModelSyntax, GLM_TOOL_CALL_END, GLM_TOOL_CALL_START, QWEN_TOOL_CALL_END,
    QWEN_TOOL_CALL_START, SOLAR_THINK_END, SOLAR_THINK_START, SOLAR_TOOL_ARG_END,
    SOLAR_TOOL_ARG_START, SOLAR_TOOL_ARG_VALUE, SOLAR_TOOL_CALLS, SOLAR_TOOL_CALL_END,
};

pub(crate) mod beam;
pub(crate) mod ernie;
pub(crate) mod gemma4;
pub(crate) mod hy4;
pub(crate) mod iquest;
pub(crate) mod minimax;
pub(crate) mod xing41;
use crate::stream::{think_end, think_start, ChatFormat};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read as _;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DSML_TOOL_CALLS_START: &str = "<｜DSML｜tool_calls>";
pub const DSML_TOOL_CALLS_END: &str = "</｜DSML｜tool_calls>";
pub const DSML_INVOKE_START: &str = "<｜DSML｜invoke";
pub const DSML_INVOKE_END: &str = "</｜DSML｜invoke>";
pub const DSML_PARAM_START: &str = "<｜DSML｜parameter";
pub const DSML_PARAM_END: &str = "</｜DSML｜parameter>";
pub const DSML_TOOL_CALLS_START_SHORT: &str = "<DSML｜tool_calls>";
pub const DSML_TOOL_CALLS_END_SHORT: &str = "</DSML｜tool_calls>";
pub const DSML_INVOKE_START_SHORT: &str = "<DSML｜invoke";
pub const DSML_INVOKE_END_SHORT: &str = "</DSML｜invoke>";
pub const DSML_PARAM_START_SHORT: &str = "<DSML｜parameter";
pub const DSML_PARAM_END_SHORT: &str = "</DSML｜parameter>";
/// The official V4.1 encoding.py spelling (the tokenizer generation that
/// carries <｜System｜>): the block name and the tag names all open with a space --
/// `<｜ calls>`, `<｜ invoke`, `<｜ parameter` (engine server_types.h
/// DS4_TOOL_CALLS_START_SPACED, 4294136).  String values are written raw in
/// this generation and are NOT entity-unescaped on the way back
/// (server_dsml_stream.c dsml_value_unescape; only the render-side `&lt;`
/// guard before the closing tag is restored).
pub const DSML_TOOL_CALLS_START_SPACED: &str = "<｜DSML｜ calls>";
pub const DSML_TOOL_CALLS_END_SPACED: &str = "</｜DSML｜ calls>";
pub const DSML_INVOKE_START_SPACED: &str = "<｜DSML｜ invoke";
pub const DSML_INVOKE_END_SPACED: &str = "</｜DSML｜ invoke>";
pub const DSML_PARAM_START_SPACED: &str = "<｜DSML｜ parameter";
pub const DSML_PARAM_END_SPACED: &str = "</｜DSML｜ parameter>";

#[derive(Debug, Clone, Default)]
pub struct ParsedGenerated {
    pub content: Vec<u8>,
    pub reasoning: Vec<u8>,
    pub calls: Vec<ToolCall>,
    pub raw_dsml: String,
    pub raw_tool_text: String,
    pub ok: bool,
    pub recovered: bool,
}

fn is_c_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn find_substr(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn find_last_substr(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len())
        .enumerate()
        .rev()
        .find(|(_, w)| *w == needle)
        .map(|(i, _)| i)
}

fn skip_ws(s: &[u8], mut i: usize) -> usize {
    while i < s.len() && is_c_space(s[i]) {
        i += 1;
    }
    i
}

fn trim_tool_separator_ws(raw: &[u8], start: usize, mut limit: usize) -> usize {
    while limit > start && is_c_space(raw[limit - 1]) {
        limit -= 1;
    }
    limit
}

fn trim_ascii_span(s: &[u8]) -> &[u8] {
    let mut a = 0;
    let mut b = s.len();
    while a < b && is_c_space(s[a]) {
        a += 1;
    }
    while b > a && is_c_space(s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

pub(crate) fn dsml_unescape_text(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if s[i] != b'&' {
            out.push(s[i]);
            i += 1;
            continue;
        }
        if s[i..].starts_with(b"&amp;") {
            out.push(b'&');
            i += 5;
        } else if s[i..].starts_with(b"&lt;") {
            out.push(b'<');
            i += 4;
        } else if s[i..].starts_with(b"&gt;") {
            out.push(b'>');
            i += 4;
        } else if s[i..].starts_with(b"&quot;") {
            out.push(b'"');
            i += 6;
        } else if s[i..].starts_with(b"&apos;") {
            out.push(b'\'');
            i += 6;
        } else {
            out.push(b'&');
            i += 1;
        }
    }
    out
}

pub(crate) fn dsml_attr(tag: &[u8], name: &str) -> Option<Vec<u8>> {
    let mut pat = name.as_bytes().to_vec();
    pat.extend_from_slice(b"=\"");
    let p = find_substr(tag, &pat)?;
    let start = p + pat.len();
    let rel = tag[start..].iter().position(|&c| c == b'"')?;
    Some(dsml_unescape_text(&tag[start..start + rel]))
}

fn tool_call_json_args_add(args: &mut Vec<u8>, name: &[u8], value: &[u8], is_string: bool) {
    if !args.is_empty() {
        args.extend_from_slice(b", ");
    }
    args.extend(json_escape_bytes(name));
    args.extend_from_slice(b": ");
    if is_string {
        args.extend(json_escape_bytes(value));
    } else {
        let min = json_minify_raw_value(&String::from_utf8_lossy(value));
        if min.is_empty() {
            args.extend_from_slice(b"null");
        } else {
            args.extend_from_slice(min.as_bytes());
        }
    }
}

fn split_reasoning_content(text: &[u8], n: usize, format: ChatFormat) -> (Vec<u8>, Vec<u8>) {
    let s = &text[..n.min(text.len())];
    let start = think_start(format).as_bytes();
    let end = think_end(format).as_bytes();
    let body = if s.starts_with(start) {
        &s[start.len()..]
    } else {
        s
    };
    if let Some(i) = find_substr(body, end) {
        (body[i + end.len()..].to_vec(), body[..i].to_vec())
    } else {
        (s.to_vec(), Vec::new())
    }
}

fn unterminated_reasoning(text: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let body = if text.starts_with(b"<think>") {
        &text[7..]
    } else {
        text
    };
    (Vec::new(), body.to_vec())
}

fn unterminated_reasoning_before_tool(text: &[u8], mut prefix_len: usize) -> (Vec<u8>, Vec<u8>) {
    prefix_len = prefix_len.min(text.len());
    let (body, plen) = if prefix_len >= 7 && text.starts_with(b"<think>") {
        (&text[7..], prefix_len - 7)
    } else {
        (text, prefix_len)
    };
    (Vec::new(), body[..plen.min(body.len())].to_vec())
}

fn dsml_parse_leaf_param(
    s: &[u8],
    i: &mut usize,
    param_start: &[u8],
    param_end: &[u8],
    out: &mut Vec<u8>,
) -> bool {
    if !s[*i..].starts_with(param_start) {
        return false;
    }
    let Some(gt) = s[*i..].iter().position(|&c| c == b'>') else {
        return false;
    };
    let tag_end = *i + gt;
    let tag = &s[*i..=tag_end];
    let Some(name) = dsml_attr(tag, "name") else {
        return false;
    };
    let is_string_attr = dsml_attr(tag, "string");
    let value_start = tag_end + 1;
    let Some(rel) = find_substr(&s[value_start..], param_end) else {
        return false;
    };
    let raw = &s[value_start..value_start + rel];
    let is_string = is_string_attr
        .as_deref()
        .map(|v| v == b"true")
        .unwrap_or(true);
    let value = if is_string {
        dsml_unescape_text(raw)
    } else {
        raw.to_vec()
    };
    tool_call_json_args_add(out, &name, &value, is_string);
    *i = value_start + rel + param_end.len();
    true
}

fn dsml_parse_nested_params_object(
    s: &[u8],
    i: &mut usize,
    param_start: &[u8],
    param_end: &[u8],
) -> Option<Vec<u8>> {
    let mut members = Vec::new();
    let mut any = false;
    loop {
        *i = skip_ws(s, *i);
        if !s[*i..].starts_with(param_start) {
            break;
        }
        if !dsml_parse_leaf_param(s, i, param_start, param_end, &mut members) {
            return None;
        }
        any = true;
    }
    if !any {
        return None;
    }
    let mut out = vec![b'{'];
    out.extend_from_slice(&members);
    out.push(b'}');
    Some(out)
}

#[derive(Clone, Copy)]
struct DsmlStyle {
    tool_calls_start: &'static [u8],
    tool_calls_end: &'static [u8],
    invoke_start: &'static [u8],
    invoke_end: &'static [u8],
    param_start: &'static [u8],
    param_end: &'static [u8],
    /// The old generations write `&`/`<` in string values as XML entities and
    /// the parse reverses them; the official spaced generation writes values
    /// raw (engine server_dsml_stream.c dsml_value_unescape, 4294136).
    entity_values: bool,
}

/// The engine's four spellings in its table's order (server_dsml_stream.c:5,
/// dsml_syntaxes): long, short, plain, spaced.  Only the spaced generation
/// differs on values (entity_values = false).
const DSML_STYLES: [DsmlStyle; 4] = [
    DsmlStyle {
        tool_calls_start: DSML_TOOL_CALLS_START.as_bytes(),
        tool_calls_end: DSML_TOOL_CALLS_END.as_bytes(),
        invoke_start: DSML_INVOKE_START.as_bytes(),
        invoke_end: DSML_INVOKE_END.as_bytes(),
        param_start: DSML_PARAM_START.as_bytes(),
        param_end: DSML_PARAM_END.as_bytes(),
        entity_values: true,
    },
    DsmlStyle {
        tool_calls_start: DSML_TOOL_CALLS_START_SHORT.as_bytes(),
        tool_calls_end: DSML_TOOL_CALLS_END_SHORT.as_bytes(),
        invoke_start: DSML_INVOKE_START_SHORT.as_bytes(),
        invoke_end: DSML_INVOKE_END_SHORT.as_bytes(),
        param_start: DSML_PARAM_START_SHORT.as_bytes(),
        param_end: DSML_PARAM_END_SHORT.as_bytes(),
        entity_values: true,
    },
    DsmlStyle {
        tool_calls_start: b"<tool_calls>",
        tool_calls_end: b"</tool_calls>",
        invoke_start: b"<invoke",
        invoke_end: b"</invoke>",
        param_start: b"<parameter",
        param_end: b"</parameter>",
        entity_values: true,
    },
    DsmlStyle {
        tool_calls_start: DSML_TOOL_CALLS_START_SPACED.as_bytes(),
        tool_calls_end: DSML_TOOL_CALLS_END_SPACED.as_bytes(),
        invoke_start: DSML_INVOKE_START_SPACED.as_bytes(),
        invoke_end: DSML_INVOKE_END_SPACED.as_bytes(),
        param_start: DSML_PARAM_START_SPACED.as_bytes(),
        param_end: DSML_PARAM_END_SPACED.as_bytes(),
        entity_values: false,
    },
];

/// The engine's `find_tool_block` (server_dsml_parse.c:66-82): among all four
/// spellings take the earliest occurrence; the first pass only accepts a block
/// preceded by "\n\n" (the template's separator) and returns the separator's
/// position, the second accepts a bare marker -- prose quoting a tag mid-text
/// must not steal the real tool block.
fn dsml_find_block(search: &[u8], need_sep: bool) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (si, sty) in DSML_STYLES.iter().enumerate() {
        let mut from = 0;
        while let Some(rel) = find_substr(&search[from..], sty.tool_calls_start) {
            let pos = from + rel;
            if need_sep && !(pos >= 2 && &search[pos - 2..pos] == b"\n\n") {
                from = pos + 1;
                continue;
            }
            let at = if need_sep { pos - 2 } else { pos };
            if best.map_or(true, |(b, _)| at < b) {
                best = Some((at, si));
            }
            break;
        }
    }
    best
}

/// The engine's `dsml_value_unescape` (server_dsml_stream.c:37-53): the old
/// generations reverse full XML entities; the spaced generation writes values
/// raw and restores only the `&lt;` the renderer adds before a closing tag
/// inside a value, so a value that genuinely contains "&lt;" keeps it.
pub(crate) fn dsml_value_unescape_syntax(
    entity_values: bool,
    param_end: &[u8],
    s: &[u8],
) -> Vec<u8> {
    if entity_values {
        return dsml_unescape_text(s);
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if s[i..].starts_with(b"&lt;") && s[i + 4..].starts_with(&param_end[1..]) {
            out.push(b'<');
            i += 4;
        } else {
            out.push(s[i]);
            i += 1;
        }
    }
    out
}

fn parse_dsml_generated(text: &[u8], require_thinking_closed: bool) -> Option<ParsedGenerated> {
    let mut tool_search = 0usize;
    if require_thinking_closed {
        match find_last_substr(text, b"</think>") {
            None => {
                let (content, reasoning) = unterminated_reasoning(text);
                return Some(ParsedGenerated {
                    content,
                    reasoning,
                    ok: true,
                    ..Default::default()
                });
            }
            Some(i) => tool_search = i + 8,
        }
    }
    let search = &text[tool_search..];
    let Some((rel, style_idx)) =
        dsml_find_block(search, true).or_else(|| dsml_find_block(search, false))
    else {
        let (content, reasoning) = split_reasoning_content(text, text.len(), ChatFormat::DeepSeek);
        return Some(ParsedGenerated {
            content,
            reasoning,
            ok: true,
            ..Default::default()
        });
    };
    let start = tool_search + rel;
    let content_len = trim_tool_separator_ws(text, 0, start);
    let sty = DSML_STYLES[style_idx];
    let Some(p0) = find_substr(&text[start..], sty.tool_calls_start) else {
        return None;
    };
    let mut p = start + p0 + sty.tool_calls_start.len();
    let mut calls = Vec::new();
    loop {
        p = skip_ws(text, p);
        if text[p..].starts_with(sty.tool_calls_end) {
            let raw_end = p + sty.tool_calls_end.len();
            let (content, reasoning) =
                split_reasoning_content(text, content_len, ChatFormat::DeepSeek);
            return Some(ParsedGenerated {
                content,
                reasoning,
                calls,
                raw_dsml: String::from_utf8_lossy(&text[start..raw_end]).into_owned(),
                ok: true,
                ..Default::default()
            });
        }
        if !text[p..].starts_with(sty.invoke_start) {
            return None;
        }
        let Some(gt) = text[p..].iter().position(|&c| c == b'>') else {
            return None;
        };
        let tag = &text[p..=p + gt];
        let Some(name) = dsml_attr(tag, "name") else {
            return None;
        };
        p = p + gt + 1;
        let mut args = Vec::new();
        loop {
            p = skip_ws(text, p);
            if text[p..].starts_with(sty.invoke_end) {
                p += sty.invoke_end.len();
                break;
            }
            if !text[p..].starts_with(sty.param_start) {
                return None;
            }
            let Some(gt) = text[p..].iter().position(|&c| c == b'>') else {
                return None;
            };
            let tag = &text[p..=p + gt];
            let Some(param_name) = dsml_attr(tag, "name") else {
                return None;
            };
            let param_is_string = dsml_attr(tag, "string");
            let value_start = p + gt + 1;
            let after_ws = skip_ws(text, value_start);
            if param_is_string.is_none() && text[after_ws..].starts_with(sty.param_start) {
                let mut nested_p = value_start;
                let Some(nested) = dsml_parse_nested_params_object(
                    text,
                    &mut nested_p,
                    sty.param_start,
                    sty.param_end,
                ) else {
                    return None;
                };
                tool_call_json_args_add(&mut args, &param_name, &nested, false);
                p = skip_ws(text, nested_p);
                if text[p..].starts_with(sty.param_end) {
                    p += sty.param_end.len();
                }
                continue;
            }
            let Some(rel) = find_substr(&text[value_start..], sty.param_end) else {
                return None;
            };
            let raw = &text[value_start..value_start + rel];
            let is_string = param_is_string
                .as_deref()
                .map(|v| v == b"true")
                .unwrap_or(true);
            let value = if is_string {
                dsml_value_unescape_syntax(sty.entity_values, sty.param_end, raw)
            } else {
                raw.to_vec()
            };
            tool_call_json_args_add(&mut args, &param_name, &value, is_string);
            p = value_start + rel + sty.param_end.len();
        }
        let mut wrapped = vec![b'{'];
        wrapped.extend_from_slice(&args);
        wrapped.push(b'}');
        calls.push(ToolCall {
            name: String::from_utf8_lossy(&name).into_owned(),
            arguments: String::from_utf8_lossy(&wrapped).into_owned(),
            ..Default::default()
        });
    }
}

/// Collapse every decorated DSML spelling to the plain tag set, keeping a
/// per-byte map back into the original text.
///
/// The V4.1 artifact decorates the wrapper and invoke opens with U+FF5C
/// (｜, EF BD 9C) but leaves the parameter tags plain inside the same block
/// (measured 2026-10-10; docs/architecture/proposals/deepseek41-port-plan.md 6.23), so the strict
/// one-style parse rejects a call the model considers complete.  The six
/// replacements mirror the tool shim's `normalize`
/// (`~/youngai/tool-shim/shim.py:53-58`), written against this artifact's
/// live output on 2026-10-07.
fn dsml_normalize(text: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let pats: [(&[u8], &[u8]); 8] = [
        // The official spaced spelling folds onto the plain one -- `<\u{ff5c} calls>`
        // -> `<calls>` (engine server_types.h DS4_*_SPACED); the bar+space pair
        // never appears in the old generations, so the order is unambiguous.
        (b"<\xef\xbd\x9cDSML\xef\xbd\x9c ", b"<"),
        (b"</\xef\xbd\x9cDSML\xef\xbd\x9c ", b"</"),
        (b"<\xef\xbd\x9cDSML\xef\xbd\x9c", b"<"),
        (b"</\xef\xbd\x9cDSML\xef\xbd\x9c", b"</"),
        (b"<DSML\xef\xbd\x9c", b"<"),
        (b"</DSML\xef\xbd\x9c", b"</"),
        (b"<\xef\xbd\x9c", b"<"),
        (b"</\xef\xbd\x9c", b"</"),
    ];
    let mut out = Vec::with_capacity(text.len());
    let mut map = Vec::with_capacity(text.len());
    let mut i = 0;
    'outer: while i < text.len() {
        for (pat, rep) in pats {
            if text[i..].starts_with(pat) {
                for &b in rep {
                    out.push(b);
                    map.push(i);
                }
                i += pat.len();
                continue 'outer;
            }
        }
        out.push(text[i]);
        map.push(i);
        i += 1;
    }
    (out, map)
}

/// The model sometimes prefixes names with `$`; the shim strips it
/// (shim.py:132, :185) along with surrounding whitespace.
fn dsml_clean_name(raw: &[u8]) -> String {
    String::from_utf8_lossy(raw)
        .trim()
        .trim_start_matches('$')
        .to_string()
}

/// Tolerant DSML scan for the V4.1 route (docs/architecture/proposals/deepseek41-port-plan.md 6.23).
///
/// Mirrors the tool shim's scanner (`~/youngai/tool-shim/shim.py:44-190`),
/// built against this artifact's live output: normalize the decorated
/// spellings, key the scan on `<invoke>`, tolerate a missing closer or a
/// bare `<parameter name=...>`, skip undeclared tool names, and coerce each
/// value to the type the request's schema declares (the model regularly
/// emits a number as a quoted string).  Runs only as a fallback when the
/// strict style match found no calls, so every other family's bytes stay
/// identical; returns None when no calls can be reconstructed.
pub fn parse_dsml_tolerant(
    text: &[u8],
    orders: &[ToolSchemaOrder],
    require_thinking_closed: bool,
) -> Option<ParsedGenerated> {
    let (norm, map) = dsml_normalize(text);
    // With thinking enabled the engine searches for a block only after the
    // LAST think close: DSML inside reasoning is model text, never
    // executable (server_dsml_parse.c:291-316), and a missing close means
    // no tool search at all.  Mirror parse_dsml_generated's scope.
    let search_from = if require_thinking_closed {
        let end = think_end(ChatFormat::DeepSeek).as_bytes();
        let last = find_last_substr(&norm, end)?;
        last + end.len()
    } else {
        0
    };
    let start = [
        find_substr(&norm[search_from..], b"<tool_calls").map(|r| search_from + r),
        find_substr(&norm[search_from..], b"<calls>").map(|r| search_from + r),
        find_substr(&norm[search_from..], b"<invoke").map(|r| search_from + r),
    ]
    .into_iter()
    .flatten()
    .min();
    // No wrapper or invoke anywhere: the artifact's tool-name-root shape is
    // the only remaining candidate (dsml_tolerant_tool_root_scan).
    let Some(start) = start else {
        return dsml_tolerant_tool_root_scan(text, &norm, &map, orders, search_from);
    };
    let mut p = start;
    if norm[p..].starts_with(b"<tool_calls") || norm[p..].starts_with(b"<calls") {
        let gt = norm[p..].iter().position(|&c| c == b'>')?;
        p += gt + 1;
    }
    let mut calls = Vec::new();
    loop {
        p = skip_ws(&norm, p);
        if p >= norm.len()
            || norm[p..].starts_with(b"</tool_calls")
            || norm[p..].starts_with(b"</calls")
        {
            break;
        }
        if !norm[p..].starts_with(b"<invoke") {
            let Some(rel) = find_substr(&norm[p..], b"<invoke") else {
                break;
            };
            p += rel;
        }
        let Some(gt) = norm[p..].iter().position(|&c| c == b'>') else {
            break;
        };
        let tag = &norm[p..=p + gt];
        let Some(raw_name) = dsml_attr(tag, "name") else {
            break;
        };
        let name = dsml_clean_name(&raw_name);
        p += gt + 1;
        let mut args = Vec::new();
        let mut complete = true;
        loop {
            p = skip_ws(&norm, p);
            if p >= norm.len()
                || norm[p..].starts_with(b"</invoke")
                || norm[p..].starts_with(b"<invoke")
                || norm[p..].starts_with(b"</tool_calls")
                || norm[p..].starts_with(b"</calls")
            {
                break;
            }
            if !norm[p..].starts_with(b"<parameter") {
                if !dsml_tolerant_child_param(&norm, &mut p, &name, orders, &mut args) {
                    break; // stray bytes end the invoke body; keep what parsed
                }
                continue;
            }
            if !dsml_tolerant_param(&norm, &mut p, &name, orders, &mut args) {
                complete = false;
                break;
            }
        }
        if norm[p..].starts_with(b"</invoke") {
            if let Some(gt) = norm[p..].iter().position(|&c| c == b'>') {
                p += gt + 1;
            }
        }
        if !complete {
            break; // a truncated argument: drop this call and stop
        }
        // An undeclared name is skipped, declared siblings survive (the
        // shim's `allowed` check).
        let declared =
            orders.is_empty() || orders.iter().any(|o| o.name == name || o.wire_name == name);
        if !declared {
            continue;
        }
        let mut wrapped = vec![b'{'];
        wrapped.extend_from_slice(&args);
        wrapped.push(b'}');
        calls.push(ToolCall {
            name,
            arguments: String::from_utf8_lossy(&wrapped).into_owned(),
            ..Default::default()
        });
    }
    if calls.is_empty() {
        return None;
    }
    // The reference's raw span ends at the closing wrapper
    // (`ds4_server.c:6218-6219`: `raw_block_end = p + strlen(tool_calls_end)`),
    // and exact replay re-emits these bytes verbatim, so a span that stopped at
    // the last invocation would put an unclosed tool block back in the prompt.
    // This scan leaves `p` ON the close marker; step over it.
    if norm[p..].starts_with(b"</tool_calls") || norm[p..].starts_with(b"</calls") {
        if let Some(gt) = norm[p..].iter().position(|&c| c == b'>') {
            p += gt + 1;
        }
    }
    let orig_start = map[start];
    let content_len = trim_tool_separator_ws(text, 0, orig_start);
    let (content, reasoning) = split_reasoning_content(text, content_len, ChatFormat::DeepSeek);
    let orig_end = if p < norm.len() { map[p] } else { text.len() };
    Some(ParsedGenerated {
        content,
        reasoning,
        calls,
        raw_dsml: String::from_utf8_lossy(&text[orig_start..orig_end.max(orig_start)]).into_owned(),
        ok: true,
        ..Default::default()
    })
}

/// The artifact's tool-name-root shape (Spark session 01a13136, 2026-10-12,
/// bytes captured from the open-grok transcript): the call opens with the
/// TOOL NAME as the root element and the parameters as plain children --
/// `<search_tool>\n<query>..</query>\n<limit>8</limit>\n</search_tool>` --
/// with no wrapper and no invoke anywhere.  The engine keys every arm on
/// the wrapper/invoke opens (server_dsml_parse.c find_tool_block) and the
/// shim's scanner on the same starts (shim.py:492-494), so the whole block
/// falls back to assistant text and the calls never run.  Extension of the
/// same recovery (plan 6.23, the named deviation): a root is bound only
/// when its tag names a tool the request's schema declares, every child
/// goes through the bare-child binding (declared property, matching close,
/// schema coercion), and the close must match the root; every other shape
/// keeps the pre-existing behavior.  The root tag body may also carry the
/// single stray quote the served turn of 2026-10-18 shows (`<read_file">`,
/// open-grok session 01a14f5d); see the body check below for the measurement.
fn dsml_tolerant_tool_root_scan(
    text: &[u8],
    norm: &[u8],
    map: &[usize],
    orders: &[ToolSchemaOrder],
    from: usize,
) -> Option<ParsedGenerated> {
    let mut calls = Vec::new();
    let mut p = from;
    let mut first = None;
    let mut last = 0;
    while p < norm.len() {
        // The earliest declared-tool root tag from here wins; a tag naming
        // no declared tool is model text and stays untouched.
        let mut best: Option<(usize, &ToolSchemaOrder, &str, usize)> = None;
        for o in orders {
            for n in [o.name.as_str(), o.wire_name.as_str()] {
                if n.is_empty() {
                    continue;
                }
                let mut open = Vec::with_capacity(n.len() + 1);
                open.extend_from_slice(b"<");
                open.extend_from_slice(n.as_bytes());
                let Some(rel) = find_substr(&norm[p..], &open) else {
                    continue;
                };
                let at = p + rel;
                let Some(gt) = norm[at + open.len()..].iter().position(|&c| c == b'>') else {
                    continue;
                };
                // The tag body is empty (`<name>`) or one stray quote
                // (`<name">`): the artifact keeps the closing quote of the
                // `name="` attribute the reference's own prompt teaches
                // (ds4_server.c:2580-2589) while dropping the attribute name,
                // and its closes carry the decorated DS41 forms
                // (ds4_server.c:679-683).  Measured 2026-10-18 on the served
                // Spark turn (open-grok session 01a14f5d): with that one byte
                // present the scan recovered nothing and no tool ran; removed,
                // both turns recover four calls each.  Any other body is not
                // this rule's shape.
                let body = &norm[at + open.len()..at + open.len() + gt];
                let stray_quote: &[u8] = b"\"";
                if !body.is_empty() && body != stray_quote {
                    continue;
                }
                if best.as_ref().map_or(true, |(b, _, _, _)| at < *b) {
                    best = Some((at, o, n, at + open.len() + gt + 1));
                }
            }
        }
        let Some((at, o, n, tag_end)) = best else {
            break;
        };
        let mut q = tag_end;
        let mut args = Vec::new();
        loop {
            q = skip_ws(norm, q);
            if q >= norm.len() || norm[q..].starts_with(b"</") {
                break;
            }
            if !dsml_tolerant_child_param(norm, &mut q, &o.name, orders, &mut args) {
                break;
            }
        }
        let mut close = Vec::with_capacity(n.len() + 3);
        close.extend_from_slice(b"</");
        close.extend_from_slice(n.as_bytes());
        close.push(b'>');
        if !norm[q..].starts_with(&close) {
            // No matching close: not a complete call; the bytes stay model
            // text and the scan resumes after this tag.
            p = at + 1;
            continue;
        }
        q += close.len();
        if first.is_none() {
            first = Some(at);
        }
        last = q;
        let mut wrapped = vec![b'{'];
        wrapped.extend_from_slice(&args);
        wrapped.push(b'}');
        calls.push(ToolCall {
            name: o.name.clone(),
            arguments: String::from_utf8_lossy(&wrapped).into_owned(),
            ..Default::default()
        });
        p = q;
    }
    if calls.is_empty() {
        return None;
    }
    let orig_start = map[first?];
    let content_len = trim_tool_separator_ws(text, 0, orig_start);
    let (content, reasoning) = split_reasoning_content(text, content_len, ChatFormat::DeepSeek);
    let orig_end = if last < norm.len() {
        map[last]
    } else {
        text.len()
    };
    Some(ParsedGenerated {
        content,
        reasoning,
        calls,
        raw_dsml: String::from_utf8_lossy(&text[orig_start..orig_end.max(orig_start)]).into_owned(),
        ok: true,
        ..Default::default()
    })
}

/// One `<parameter>` of the tolerant scan, with the shim's coercion rules.
/// The value goes through the declared schema type first (integer, number,
/// boolean, object, array); a string= hint or a plain string is the
/// fallback.  Nested trees keep the strict parser's rule: no string
/// attribute and the value starts with a nested `<parameter`.
fn dsml_tolerant_param(
    norm: &[u8],
    p: &mut usize,
    tool: &str,
    orders: &[ToolSchemaOrder],
    out: &mut Vec<u8>,
) -> bool {
    let Some(gt) = norm[*p..].iter().position(|&c| c == b'>') else {
        return false;
    };
    let tag = &norm[*p..=*p + gt];
    let Some(raw_name) = dsml_attr(tag, "name") else {
        return false;
    };
    let pname = dsml_clean_name(&raw_name);
    let string_attr = dsml_attr(tag, "string");
    let value_start = *p + gt + 1;

    let after_ws = skip_ws(norm, value_start);
    if string_attr.is_none() && norm[after_ws..].starts_with(b"<parameter") {
        let mut np = after_ws;
        if let Some(obj) =
            dsml_parse_nested_params_object(norm, &mut np, b"<parameter", b"</parameter>")
        {
            np = skip_ws(norm, np);
            if norm[np..].starts_with(b"</parameter>") {
                np += b"</parameter>".len();
            }
            *p = np;
            tool_call_json_args_add(out, pname.as_bytes(), &obj, false);
            return true;
        }
    }

    let (raw, next) = match find_substr(&norm[value_start..], b"</parameter>") {
        Some(rel) => (
            &norm[value_start..value_start + rel],
            value_start + rel + b"</parameter>".len(),
        ),
        None => {
            // Missing closer: the value runs to the end of the invoke body
            // (the shim's lookahead: </invoke>|<invoke|</tool_calls>|EOF).
            // A body that ends at EOF may be a truncated stream rather than
            // a model omission; drop the call instead of serving half an
            // argument.
            let end = [
                b"</invoke" as &[u8],
                b"<invoke",
                b"</tool_calls",
                b"</calls",
            ]
            .iter()
            .filter_map(|m| find_substr(&norm[value_start..], m))
            .min()
            .map(|rel| value_start + rel)
            .unwrap_or(norm.len());
            if end == norm.len() {
                return false;
            }
            (&norm[value_start..end], end)
        }
    };
    *p = next;
    let unescaped = dsml_unescape_text(raw);
    let value = trim_ascii_span(&unescaped);
    let declared = tool_schema_order_prop_type(tool_schema_orders_find(orders, tool), &pname);
    let coerced = dsml_coerce_declared(declared, value);
    if let Some(v) = coerced {
        tool_call_json_args_add(out, pname.as_bytes(), &v, false);
        return true;
    }
    let is_string = string_attr.as_deref().map(|v| v == b"true").unwrap_or(true);
    if is_string {
        tool_call_json_args_add(out, pname.as_bytes(), value, true);
    } else if let Some(min) = json_value_is_complete(&String::from_utf8_lossy(value)) {
        tool_call_json_args_add(out, pname.as_bytes(), min.as_bytes(), false);
    } else {
        // string="false" but not JSON: keep the text, never emit null.
        tool_call_json_args_add(out, pname.as_bytes(), value, true);
    }
    true
}

/// The declared schema type wins over the DSML string hint (the shim's
/// `coerce`, shim.py:79-111): a declared integer/number/boolean/object/array
/// value is re-emitted as JSON of that type; a declared string or an
/// unparseable value returns None and the caller keeps the raw text.
fn dsml_coerce_declared(declared: Option<&str>, value: &[u8]) -> Option<Vec<u8>> {
    match declared {
        Some("integer") => std::str::from_utf8(value)
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .map(|n| n.to_string().into_bytes()),
        Some("number") => std::str::from_utf8(value)
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|f| f.is_finite())
            .map(|f| f.to_string().into_bytes()),
        Some("boolean") if value == b"true" || value == b"false" => Some(value.to_vec()),
        Some("object") | Some("array") => {
            json_value_is_complete(&String::from_utf8_lossy(value)).map(|min| min.into_bytes())
        }
        _ => None,
    }
}

/// One bare child element of an invoke body (the model occasionally writes
/// `<city>Tokyo</city>` instead of the parameter spelling; Spark tool-call
/// gate requests 8/23, 2026-10-11).  The engine rejects the whole block on
/// the first non-parameter token (server_dsml_parse.c:365-369) and the
/// shim's scanner binds only parameter tags (shim.py:59-61), so binding a
/// child is an extension of the tolerant recovery (plan 6.23): it fires
/// only when the tag names a property the request's schema declares for
/// this tool, and the value is coerced like a parameter.  Any other child
/// keeps the pre-existing behavior (stray bytes end the invoke body).
fn dsml_tolerant_child_param(
    norm: &[u8],
    p: &mut usize,
    tool: &str,
    orders: &[ToolSchemaOrder],
    out: &mut Vec<u8>,
) -> bool {
    let rest = &norm[*p..];
    if !rest.starts_with(b"<") || rest.starts_with(b"</") {
        return false;
    }
    let Some(gt) = rest.iter().position(|&c| c == b'>') else {
        return false;
    };
    let tag = &rest[1..gt];
    // A bare child carries only its tag name; anything else is stray bytes.
    if tag.is_empty() || tag.iter().any(|&c| !c.is_ascii_alphanumeric() && c != b'_') {
        return false;
    }
    let pname = String::from_utf8_lossy(tag).into_owned();
    let Some(declared) = tool_schema_order_prop_type(tool_schema_orders_find(orders, tool), &pname)
    else {
        return false; // undeclared child: keep the pre-existing recovery
    };
    let mut close = Vec::with_capacity(tag.len() + 3);
    close.extend_from_slice(b"</");
    close.extend_from_slice(tag);
    close.push(b'>');
    let value_start = *p + gt + 1;
    let Some(rel) = find_substr(&norm[value_start..], &close) else {
        return false;
    };
    let raw = &norm[value_start..value_start + rel];
    if raw.contains(&b'<') {
        return false; // a nested tag is not a value this rule binds
    }
    *p = value_start + rel + close.len();
    let unescaped = dsml_unescape_text(raw);
    let value = trim_ascii_span(&unescaped);
    match dsml_coerce_declared(Some(declared), value) {
        Some(v) => tool_call_json_args_add(out, pname.as_bytes(), &v, false),
        None => tool_call_json_args_add(out, pname.as_bytes(), value, true),
    }
    true
}

fn parse_hermes_tool_call_json(json: &str) -> Option<ToolCall> {
    let mut p = Json::new(json);
    p.ws();
    if p.bump() != Some(b'{') {
        return None;
    }
    p.ws();
    let mut tc = ToolCall::default();
    while p.peek().is_some() && p.peek() != Some(b'}') {
        let key = json_string(&mut p)?;
        p.ws();
        if p.bump() != Some(b':') {
            return None;
        }
        if key == "name" {
            tc.name = json_string(&mut p)?;
        } else if key == "arguments" {
            tc.arguments = json_raw_value(&mut p)?;
        } else if key == "id" {
            tc.id = json_string(&mut p)?;
        } else if !crate::json::json_skip_value(&mut p) {
            return None;
        }
        p.ws();
        if p.peek() == Some(b',') {
            p.i += 1;
        }
        p.ws();
    }
    if p.bump() != Some(b'}') {
        return None;
    }
    p.ws();
    if p.peek().is_some() || tc.name.is_empty() {
        return None;
    }
    if tc.arguments.is_empty() {
        tc.arguments = "null".into();
    }
    Some(tc)
}

fn parse_hermes_generated(text: &[u8], require_thinking_closed: bool) -> Option<ParsedGenerated> {
    let tool_start = b"<tool_call>";
    let tool_end = b"</tool_call>";
    let mut tool_search = 0usize;
    let mut recovered = false;
    if require_thinking_closed {
        match find_last_substr(text, b"</think>") {
            None => {
                let candidate = find_substr(text, tool_start);
                if candidate.is_none()
                    || find_substr(&text[candidate.unwrap()..], tool_end).is_none()
                {
                    let (content, reasoning) = unterminated_reasoning(text);
                    return Some(ParsedGenerated {
                        content,
                        reasoning,
                        ok: true,
                        ..Default::default()
                    });
                }
                tool_search = candidate.unwrap();
                recovered = true;
            }
            Some(i) => tool_search = i + 8,
        }
    }
    let Some(rel) = find_substr(&text[tool_search..], tool_start) else {
        let (content, reasoning) = split_reasoning_content(text, text.len(), ChatFormat::DeepSeek);
        return Some(ParsedGenerated {
            content,
            reasoning,
            ok: true,
            ..Default::default()
        });
    };
    let start = tool_search + rel;
    let raw_block_start = if start > 0 && text[start - 1] == b'\n' {
        start - 1
    } else {
        start
    };
    let content_len = trim_tool_separator_ws(text, 0, raw_block_start);
    let mut p = start;
    let mut calls = Vec::new();
    loop {
        p = skip_ws(text, p);
        if !text[p..].starts_with(tool_start) {
            break;
        }
        p += tool_start.len();
        let Some(rel) = find_substr(&text[p..], tool_end) else {
            return None;
        };
        let json = String::from_utf8_lossy(&text[p..p + rel]).into_owned();
        calls.push(parse_hermes_tool_call_json(&json)?);
        p = p + rel + tool_end.len();
    }
    if calls.is_empty() {
        return None;
    }
    let (content, reasoning) = if recovered {
        unterminated_reasoning_before_tool(text, content_len)
    } else {
        split_reasoning_content(text, content_len, ChatFormat::DeepSeek)
    };
    Some(ParsedGenerated {
        content,
        reasoning,
        calls,
        raw_tool_text: String::from_utf8_lossy(&text[raw_block_start..p]).into_owned(),
        ok: true,
        ..Default::default()
    })
}

fn parse_dots3_invoke(body: &[u8]) -> Option<ToolCall> {
    let name_open = b"<invoke name=\"";
    let param_open = b"<parameter name=\"";
    let param_close = b"</parameter>";
    let p0 = find_substr(body, name_open)?;
    let name_s = p0 + name_open.len();
    let name_e = body[name_s..].iter().position(|&c| c == b'"')?;
    let mut tc = ToolCall {
        name: String::from_utf8_lossy(&body[name_s..name_s + name_e]).into_owned(),
        ..Default::default()
    };
    let mut p = name_s + name_e + 1;
    if p < body.len() && body[p] == b'>' {
        p += 1;
    }
    let mut args = vec![b'{'];
    let mut n_args = 0;
    loop {
        let Some(open) = find_substr(&body[p..], param_open) else {
            break;
        };
        let key_s = p + open + param_open.len();
        let Some(key_e) = body[key_s..].iter().position(|&c| c == b'"') else {
            break;
        };
        let mut value = key_s + key_e + 1;
        if value < body.len() && body[value] == b'>' {
            value += 1;
        }
        if value < body.len() && body[value] == b'\n' {
            value += 1;
        }
        let Some(close) = find_substr(&body[value..], param_close) else {
            break;
        };
        let mut value_end = value + close;
        if value_end > value && body[value_end - 1] == b'\n' {
            value_end -= 1;
        }
        if n_args > 0 {
            args.extend_from_slice(b", ");
        }
        args.extend(json_escape_bytes(&body[key_s..key_s + key_e]));
        args.extend_from_slice(b": ");
        let raw = &body[value..value_end];
        let raw_s = String::from_utf8_lossy(raw);
        let mut probe = Json::new(&raw_s);
        probe.ws();
        if let Some(v) = json_raw_value(&mut probe) {
            probe.ws();
            if probe.peek().is_none() {
                args.extend_from_slice(v.as_bytes());
            } else {
                args.extend(json_escape_bytes(raw));
            }
        } else {
            args.extend(json_escape_bytes(raw));
        }
        n_args += 1;
        p = value + close + param_close.len();
    }
    args.push(b'}');
    if tc.name.is_empty() {
        return None;
    }
    tc.arguments = String::from_utf8_lossy(&args).into_owned();
    Some(tc)
}

fn parse_dots3_generated(text: &[u8], require_thinking_closed: bool) -> Option<ParsedGenerated> {
    let tool_start = b"<dots_function_call>";
    let tool_end = b"</dots_function_call>";
    let mut tool_search = 0usize;
    let mut recovered = false;
    if require_thinking_closed {
        match find_last_substr(text, b"</think>") {
            None => {
                let candidate = find_substr(text, tool_start);
                if candidate.is_none()
                    || find_substr(&text[candidate.unwrap()..], tool_end).is_none()
                {
                    let (content, reasoning) = unterminated_reasoning(text);
                    return Some(ParsedGenerated {
                        content,
                        reasoning,
                        ok: true,
                        ..Default::default()
                    });
                }
                tool_search = candidate.unwrap();
                recovered = true;
            }
            Some(i) => tool_search = i + 8,
        }
    }
    let Some(rel) = find_substr(&text[tool_search..], tool_start) else {
        let (content, reasoning) = split_reasoning_content(text, text.len(), ChatFormat::DeepSeek);
        return Some(ParsedGenerated {
            content,
            reasoning,
            ok: true,
            ..Default::default()
        });
    };
    let start = tool_search + rel;
    let raw_block_start = if start > 0 && text[start - 1] == b'\n' {
        start - 1
    } else {
        start
    };
    let content_len = trim_tool_separator_ws(text, 0, raw_block_start);
    let mut p = start;
    let mut calls = Vec::new();
    loop {
        p = skip_ws(text, p);
        if !text[p..].starts_with(tool_start) {
            break;
        }
        p += tool_start.len();
        let Some(rel) = find_substr(&text[p..], tool_end) else {
            return None;
        };
        let close = p + rel;
        let mut invoke = p;
        while invoke < close {
            let Some(next) = find_substr(&text[invoke..close], b"<invoke name=\"") else {
                break;
            };
            let next = invoke + next;
            let invoke_end = find_substr(&text[next..close], b"</invoke>")
                .map(|i| next + i)
                .unwrap_or(close);
            calls.push(parse_dots3_invoke(&text[next..invoke_end])?);
            invoke = invoke_end;
        }
        p = close + tool_end.len();
    }
    if calls.is_empty() {
        return None;
    }
    let (content, reasoning) = if recovered {
        unterminated_reasoning_before_tool(text, content_len)
    } else {
        split_reasoning_content(text, content_len, ChatFormat::DeepSeek)
    };
    Some(ParsedGenerated {
        content,
        reasoning,
        calls,
        raw_tool_text: String::from_utf8_lossy(&text[raw_block_start..p]).into_owned(),
        ok: true,
        ..Default::default()
    })
}

fn json_value_is_complete(value: &str) -> Option<String> {
    let mut p = Json::new(value);
    p.ws();
    if p.peek().is_none() {
        return None;
    }
    let raw = json_raw_value(&mut p)?;
    p.ws();
    if p.peek().is_some() {
        return None;
    }
    Some(json_minify_raw_value(&raw))
}

fn solar_tool_arg_json_add(
    args: &mut Vec<u8>,
    name: &[u8],
    raw: &[u8],
    expected_type: Option<&str>,
) {
    let trimmed = trim_ascii_span(raw);
    if !args.is_empty() {
        args.extend_from_slice(b", ");
    }
    args.extend(json_escape_bytes(name));
    args.extend_from_slice(b": ");
    if expected_type == Some("string") {
        args.extend(json_escape_bytes(raw));
    } else if let Some(min) = json_value_is_complete(&String::from_utf8_lossy(trimmed)) {
        args.extend_from_slice(min.as_bytes());
    } else {
        args.extend(json_escape_bytes(raw));
    }
}

fn tool_schema_orders_find<'a>(
    orders: &'a [ToolSchemaOrder],
    name: &str,
) -> Option<&'a ToolSchemaOrder> {
    orders.iter().find(|o| o.name == name)
}

fn tool_schema_order_prop_type<'a>(
    order: Option<&'a ToolSchemaOrder>,
    name: &str,
) -> Option<&'a str> {
    let order = order?;
    order
        .prop
        .iter()
        .zip(order.prop_type.iter())
        .find(|(p, _)| p.as_str() == name)
        .map(|(_, t)| t.as_str())
}

/// The declared type when the client wrote it as a list (`Option<T>` under
/// schemars).  Empty entries mean the client declared nothing usable, so the
/// caller falls back to the reference's own rule for GLM: text.
fn tool_schema_order_prop_type_first<'a>(
    order: Option<&'a ToolSchemaOrder>,
    name: &str,
) -> Option<&'a str> {
    let order = order?;
    order
        .prop
        .iter()
        .zip(order.prop_type_first.iter())
        .find(|(p, _)| p.as_str() == name)
        .map(|(_, t)| t.as_str())
        .filter(|t| !t.is_empty())
}

fn parse_solar_generated(
    text: &[u8],
    require_thinking_closed: bool,
    orders: &[ToolSchemaOrder],
) -> Option<ParsedGenerated> {
    let think_end = SOLAR_THINK_END.as_bytes();
    let think_start = SOLAR_THINK_START.as_bytes();
    let mut tool_search = 0usize;
    if require_thinking_closed {
        match find_last_substr(text, think_end) {
            None => {
                let body = if text.starts_with(think_start) {
                    &text[think_start.len()..]
                } else {
                    text
                };
                return Some(ParsedGenerated {
                    content: Vec::new(),
                    reasoning: body.to_vec(),
                    ok: true,
                    ..Default::default()
                });
            }
            Some(i) => tool_search = i + think_end.len(),
        }
    }
    let Some(rel) = find_substr(&text[tool_search..], SOLAR_TOOL_CALLS.as_bytes()) else {
        let (content, reasoning) =
            split_reasoning_content(text, text.len(), ChatFormat::SolarOpen2);
        return Some(ParsedGenerated {
            content,
            reasoning,
            ok: true,
            ..Default::default()
        });
    };
    let start = tool_search + rel;
    let content_len = trim_tool_separator_ws(text, 0, start);
    let mut p = start;
    let mut raw_end = None;
    let mut calls = Vec::new();
    loop {
        if !text[p..].starts_with(SOLAR_TOOL_CALLS.as_bytes()) {
            return None;
        }
        p += SOLAR_TOOL_CALLS.len();
        let Some(nl) = text[p..].iter().position(|&c| c == b'\n') else {
            return None;
        };
        let name = trim_ascii_span(&text[p..p + nl]);
        if name.is_empty() {
            return None;
        }
        let name_s = String::from_utf8_lossy(name).into_owned();
        let order = tool_schema_orders_find(orders, &name_s);
        p = p + nl + 1;
        let mut args = Vec::new();
        let mut call_closed = false;
        while p < text.len() {
            while p < text.len() && (text[p] == b'\r' || text[p] == b'\n') {
                p += 1;
            }
            if text[p..].starts_with(SOLAR_TOOL_CALL_END.as_bytes()) {
                p += SOLAR_TOOL_CALL_END.len();
                raw_end = Some(p);
                call_closed = true;
                break;
            }
            if !text[p..].starts_with(SOLAR_TOOL_ARG_START.as_bytes()) {
                return None;
            }
            p += SOLAR_TOOL_ARG_START.len();
            let Some(vm) = find_substr(&text[p..], SOLAR_TOOL_ARG_VALUE.as_bytes()) else {
                return None;
            };
            let arg_name = trim_ascii_span(&text[p..p + vm]);
            p = p + vm + SOLAR_TOOL_ARG_VALUE.len();
            let Some(ae) = find_substr(&text[p..], SOLAR_TOOL_ARG_END.as_bytes()) else {
                return None;
            };
            if arg_name.is_empty() {
                return None;
            }
            let arg_name_s = String::from_utf8_lossy(arg_name).into_owned();
            solar_tool_arg_json_add(
                &mut args,
                arg_name,
                &text[p..p + ae],
                tool_schema_order_prop_type(order, &arg_name_s),
            );
            p = p + ae + SOLAR_TOOL_ARG_END.len();
        }
        if !call_closed {
            return None;
        }
        let mut wrapped = vec![b'{'];
        wrapped.extend_from_slice(&args);
        wrapped.push(b'}');
        calls.push(ToolCall {
            name: name_s,
            arguments: String::from_utf8_lossy(&wrapped).into_owned(),
            ..Default::default()
        });
        let next = skip_ws(text, p);
        if !text[next..].starts_with(SOLAR_TOOL_CALLS.as_bytes()) {
            break;
        }
        p = next;
    }
    if calls.is_empty() {
        return None;
    }
    let (content, reasoning) = split_reasoning_content(text, content_len, ChatFormat::SolarOpen2);
    Some(ParsedGenerated {
        content,
        reasoning,
        calls,
        raw_dsml: String::from_utf8_lossy(&text[start..raw_end.unwrap_or(p)]).into_owned(),
        ok: true,
        ..Default::default()
    })
}

fn parse_k2_generated(
    text: &[u8],
    require_thinking_closed: bool,
    orders: &[ToolSchemaOrder],
) -> Option<ParsedGenerated> {
    let think_end = crate::render::K2_THINK_END.as_bytes();
    let tool_block_start = crate::render::K2_TOOL_CALLS_START.as_bytes();
    let tool_block_end = crate::render::K2_TOOL_CALLS_END.as_bytes();
    let tool_start = crate::render::K2_TOOL_CALL_START.as_bytes();
    let tool_end = crate::render::K2_TOOL_CALL_END.as_bytes();
    let tool_search = if require_thinking_closed {
        match find_last_substr(text, think_end) {
            Some(i) => i + think_end.len(),
            None => {
                let (content, reasoning) =
                    split_reasoning_response(text, ChatFormat::K2Horizon, true);
                return Some(ParsedGenerated {
                    content,
                    reasoning,
                    ok: true,
                    ..Default::default()
                });
            }
        }
    } else {
        0
    };
    let Some(rel) = find_substr(&text[tool_search..], tool_block_start) else {
        let (content, reasoning) =
            split_reasoning_response(text, ChatFormat::K2Horizon, require_thinking_closed);
        return Some(ParsedGenerated {
            content,
            reasoning,
            ok: true,
            ..Default::default()
        });
    };
    let block_start = tool_search + rel;
    let content_len = trim_tool_separator_ws(text, 0, block_start);
    let mut p = block_start + tool_block_start.len();
    let mut calls = Vec::new();
    loop {
        p = skip_ws(text, p);
        if text[p..].starts_with(tool_block_end) {
            p += tool_block_end.len();
            break;
        }
        if !text[p..].starts_with(tool_start) {
            return None;
        }
        p += tool_start.len();
        let rel = find_substr(&text[p..], tool_end)?;
        let body = &text[p..p + rel];
        let trimmed = trim_ascii_span(body);
        if trimmed.starts_with(b"{") {
            calls.push(parse_hermes_tool_call_json(&String::from_utf8_lossy(
                trimmed,
            ))?);
        } else {
            let key_start = crate::render::K2_ARG_KEY_START.as_bytes();
            let key_end = crate::render::K2_ARG_KEY_END.as_bytes();
            let value_start = crate::render::K2_ARG_VALUE_START.as_bytes();
            let value_end = crate::render::K2_ARG_VALUE_END.as_bytes();
            let first_key = find_substr(body, key_start).unwrap_or(body.len());
            let name = dsml_unescape_text(trim_ascii_span(&body[..first_key]));
            if name.is_empty() {
                return None;
            }
            let name = String::from_utf8_lossy(&name).into_owned();
            let order = tool_schema_orders_find(orders, &name);
            let mut q = first_key;
            let mut args = Vec::new();
            while q < body.len() {
                q = skip_ws(body, q);
                if q == body.len() {
                    break;
                }
                if !body[q..].starts_with(key_start) {
                    return None;
                }
                q += key_start.len();
                let ke = q + find_substr(&body[q..], key_end)?;
                let key = dsml_unescape_text(trim_ascii_span(&body[q..ke]));
                if key.is_empty() {
                    return None;
                }
                q = skip_ws(body, ke + key_end.len());
                if !body[q..].starts_with(value_start) {
                    return None;
                }
                q += value_start.len();
                let ve = q + find_substr(&body[q..], value_end)?;
                let value = dsml_unescape_text(&body[q..ve]);
                let key_name = String::from_utf8_lossy(&key);
                solar_tool_arg_json_add(
                    &mut args,
                    &key,
                    &value,
                    tool_schema_order_prop_type(order, &key_name),
                );
                q = ve + value_end.len();
            }
            let mut arguments = vec![b'{'];
            arguments.extend(args);
            arguments.push(b'}');
            calls.push(ToolCall {
                name,
                arguments: String::from_utf8_lossy(&arguments).into_owned(),
                ..Default::default()
            });
        }
        p += rel + tool_end.len();
    }
    if calls.is_empty() {
        return None;
    }
    let (content, reasoning) = split_reasoning_content(text, content_len, ChatFormat::K2Horizon);
    Some(ParsedGenerated {
        content,
        reasoning,
        calls,
        raw_dsml: String::from_utf8_lossy(&text[block_start..p]).into_owned(),
        ok: true,
        ..Default::default()
    })
}

fn parse_qwen_generated(
    syntax: ModelSyntax,
    text: &[u8],
    require_thinking_closed: bool,
    orders: &[ToolSchemaOrder],
) -> Option<ParsedGenerated> {
    // Naive's generation prompt leaves thought unopened. Plain text and
    // immediate tools are valid; an emitted opening tag still needs closure.
    let require_thinking_closed = require_thinking_closed
        && (syntax != ModelSyntax::NaiveN05 || find_substr(text, b"<think>").is_some());
    let mut tool_search = 0usize;
    if require_thinking_closed {
        match find_last_substr(text, b"</think>") {
            None => {
                // The template may start a tool call without opening thought.
                if syntax != ModelSyntax::Mimo2
                    || !text.starts_with(QWEN_TOOL_CALL_START.as_bytes())
                {
                    let body = text.strip_prefix(b"<think>").unwrap_or(text);
                    return Some(ParsedGenerated {
                        content: Vec::new(),
                        reasoning: body.to_vec(),
                        ok: true,
                        ..Default::default()
                    });
                }
            }
            Some(i) => tool_search = i + "</think>".len(),
        }
    }
    let Some(rel) = find_substr(&text[tool_search..], QWEN_TOOL_CALL_START.as_bytes()) else {
        let (content, reasoning) = split_reasoning_content(text, text.len(), ChatFormat::Qwen4Exp);
        return Some(ParsedGenerated {
            content,
            reasoning,
            ok: true,
            ..Default::default()
        });
    };
    let start = tool_search + rel;
    let content_len = trim_tool_separator_ws(text, 0, start);
    let mut p = start;
    let mut raw_end = None;
    let mut calls = Vec::new();
    while text[p..].starts_with(QWEN_TOOL_CALL_START.as_bytes()) {
        p += QWEN_TOOL_CALL_START.len();
        p = skip_ws(text, p);
        if !text[p..].starts_with(b"<function=") {
            return None;
        }
        p += "<function=".len();
        let name_end = text[p..].iter().position(|&c| c == b'>')?;
        let name = trim_ascii_span(&text[p..p + name_end]);
        if name.is_empty() {
            return None;
        }
        let name_s = String::from_utf8_lossy(name).into_owned();
        let order = tool_schema_orders_find(orders, &name_s);
        p += name_end + 1;

        let mut args = Vec::new();
        let mut function_closed = false;
        while p < text.len() {
            p = skip_ws(text, p);
            if text[p..].starts_with(b"</function>") {
                p += "</function>".len();
                function_closed = true;
                break;
            }
            if !text[p..].starts_with(b"<parameter=") {
                return None;
            }
            p += "<parameter=".len();
            let arg_name_end = text[p..].iter().position(|&c| c == b'>')?;
            let arg_name = trim_ascii_span(&text[p..p + arg_name_end]);
            if arg_name.is_empty() {
                return None;
            }
            p += arg_name_end + 1;
            if syntax != ModelSyntax::NaiveN05 {
                if text.get(p) == Some(&b'\r') {
                    p += 1;
                }
                if text.get(p) == Some(&b'\n') {
                    p += 1;
                }
            }
            let arg_end = find_substr(&text[p..], b"</parameter>")?;
            let mut value_end = p + arg_end;
            if syntax != ModelSyntax::NaiveN05 {
                if value_end > p && text[value_end - 1] == b'\n' {
                    value_end -= 1;
                }
                if value_end > p && text[value_end - 1] == b'\r' {
                    value_end -= 1;
                }
            }
            let arg_name_s = String::from_utf8_lossy(arg_name).into_owned();
            solar_tool_arg_json_add(
                &mut args,
                arg_name,
                &text[p..value_end],
                tool_schema_order_prop_type(order, &arg_name_s),
            );
            p += arg_end + "</parameter>".len();
        }
        if !function_closed {
            return None;
        }
        p = skip_ws(text, p);
        if !text[p..].starts_with(QWEN_TOOL_CALL_END.as_bytes()) {
            return None;
        }
        p += QWEN_TOOL_CALL_END.len();
        raw_end = Some(p);

        let mut wrapped = vec![b'{'];
        wrapped.extend_from_slice(&args);
        wrapped.push(b'}');
        calls.push(ToolCall {
            name: name_s,
            arguments: String::from_utf8_lossy(&wrapped).into_owned(),
            ..Default::default()
        });
        let next = skip_ws(text, p);
        if !text[next..].starts_with(QWEN_TOOL_CALL_START.as_bytes()) {
            break;
        }
        p = next;
    }
    if calls.is_empty() {
        return None;
    }
    let (content, reasoning) = split_reasoning_content(text, content_len, ChatFormat::Qwen4Exp);
    Some(ParsedGenerated {
        content,
        reasoning,
        calls,
        raw_dsml: String::from_utf8_lossy(&text[start..raw_end.unwrap_or(p)]).into_owned(),
        ok: true,
        ..Default::default()
    })
}

/// The request's declared property type, normalised to the JSON Schema
/// spelling the GLM value typing works in.  A client declares Rust wire types
/// as readily as JSON Schema ones: open-grok's `search_tool` declares `limit`
/// as `u8` (crates/codegen/xai-grok-tools/src/implementations/
/// search_tool/types.rs:15), and a spelling the engine does not recognise used
/// to fall through to a JSON string, which the client then rejects --
/// `invalid type: string "3", expected u8` (Spark session 01a14a82,
/// 2026-10-17, search_tool rejected, the call looped).  None means "no
/// declared type the engine knows", and the caller keeps the value as text.
fn glm_declared_type(expected: Option<&str>) -> Option<&'static str> {
    Some(match expected?.trim() {
        "string" | "str" | "String" | "char" => "string",
        "integer" | "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64"
        | "isize" => "integer",
        "number" | "f32" | "f64" => "number",
        "boolean" | "bool" => "boolean",
        "array" => "array",
        "object" => "object",
        "null" => "null",
        _ => return None,
    })
}

fn glm_arg_type(raw: &[u8], expected: Option<&str>) -> bool {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(raw) else {
        return false;
    };
    match glm_declared_type(expected) {
        Some("number") => value.is_number(),
        Some("integer") => value.as_number().is_some_and(|n| n.is_i64() || n.is_u64()),
        Some("boolean") => value.is_boolean(),
        Some("array") => value.is_array(),
        Some("object") => value.is_object(),
        Some("null") => value.is_null(),
        _ => false,
    }
}

fn parse_glm_generated(
    syntax: ModelSyntax,
    text: &[u8],
    require_thinking_closed: bool,
    orders: &[ToolSchemaOrder],
) -> Option<ParsedGenerated> {
    const ARG_KEY_START: &[u8] = b"<arg_key>";
    const ARG_KEY_END: &[u8] = b"</arg_key>";
    const ARG_VALUE_START: &[u8] = b"<arg_value>";
    const ARG_VALUE_END: &[u8] = b"</arg_value>";
    let tool_start = GLM_TOOL_CALL_START.as_bytes();
    let tool_end = GLM_TOOL_CALL_END.as_bytes();

    let mut tool_search = 0usize;
    let mut recovered_unclosed_tool = false;
    if require_thinking_closed {
        if let Some(end) = find_last_substr(text, b"</think>") {
            tool_search = end + "</think>".len();
        } else if let Some(candidate) = find_substr(text, tool_start) {
            if find_substr(&text[candidate..], tool_end).is_none() {
                let (content, reasoning) = unterminated_reasoning(text);
                return Some(ParsedGenerated {
                    content,
                    reasoning,
                    ok: true,
                    ..Default::default()
                });
            }
            tool_search = candidate;
            recovered_unclosed_tool = true;
        } else {
            let (content, reasoning) = unterminated_reasoning(text);
            return Some(ParsedGenerated {
                content,
                reasoning,
                ok: true,
                ..Default::default()
            });
        }
    }

    let Some(rel) = find_substr(&text[tool_search..], tool_start) else {
        let (content, reasoning) = split_reasoning_content(text, text.len(), ChatFormat::DeepSeek);
        return Some(ParsedGenerated {
            content,
            reasoning,
            ok: true,
            ..Default::default()
        });
    };
    let start = tool_search + rel;
    let raw_start = if start >= 2 && &text[start - 2..start] == b"\n\n" {
        start - 2
    } else {
        start
    };
    let content_len = trim_tool_separator_ws(text, 0, raw_start);
    let mut p = start;
    let mut calls = Vec::new();

    loop {
        p = skip_ws(text, p);
        if !text[p..].starts_with(tool_start) {
            break;
        }
        p += tool_start.len();
        let close = p + find_substr(&text[p..], tool_end)?;
        let arg = find_substr(&text[p..close], ARG_KEY_START).map(|at| p + at);
        let name_end = arg.unwrap_or(close);
        let name = trim_ascii_span(&text[p..name_end]);
        if name.is_empty() {
            return None;
        }
        let name = String::from_utf8_lossy(name).into_owned();
        let order = tool_schema_orders_find(orders, &name);
        p = name_end;
        let mut args = Vec::new();

        loop {
            p = skip_ws(text, p);
            if text[p..].starts_with(tool_end) {
                p += tool_end.len();
                break;
            }
            if !text[p..].starts_with(ARG_KEY_START) {
                return None;
            }
            p += ARG_KEY_START.len();
            let key_end = p + find_substr(&text[p..], ARG_KEY_END)?;
            if key_end > close {
                return None;
            }
            let raw_key = trim_ascii_span(&text[p..key_end]);
            let key = if syntax == ModelSyntax::Glm53 {
                raw_key.to_vec()
            } else {
                dsml_unescape_text(raw_key)
            };
            if key.is_empty() {
                return None;
            }
            p = skip_ws(text, key_end + ARG_KEY_END.len());
            if !text[p..].starts_with(ARG_VALUE_START) {
                return None;
            }
            p += ARG_VALUE_START.len();
            let value_end = p + find_substr(&text[p..], ARG_VALUE_END)?;
            if value_end > close {
                return None;
            }
            let raw_value = &text[p..value_end];
            if syntax == ModelSyntax::Glm53 {
                // The embedded template writes strings verbatim and other
                // values as JSON (chat_template.jinja:50), so the text alone is
                // ambiguous and the request's declared type decides.  schemars
                // renders Option<T> as a type list ({"type":["integer","null"]}),
                // which the scalar reader cannot see, so the list's head is
                // consulted too.  With nothing declared the reference's GLM
                // rule stands: the value is text (ds4_server.c:6435).  Without
                // this, a numeric argument went out as a string and the client
                // rejected it ('invalid type: string "15", expected usize',
                // metasearch, session 01a14aaa, 2026-10-17).
                let name = String::from_utf8_lossy(&key);
                let expected = tool_schema_order_prop_type(order, &name)
                    .filter(|t| !t.is_empty())
                    .or_else(|| tool_schema_order_prop_type_first(order, &name));
                let is_string = !glm_arg_type(raw_value, expected);
                tool_call_json_args_add(&mut args, &key, raw_value, is_string);
            } else {
                let value = dsml_unescape_text(raw_value);
                tool_call_json_args_add(&mut args, &key, &value, true);
            }
            p = value_end + ARG_VALUE_END.len();
        }

        let mut arguments = vec![b'{'];
        arguments.extend(args);
        arguments.push(b'}');
        calls.push(ToolCall {
            name,
            arguments: String::from_utf8_lossy(&arguments).into_owned(),
            ..Default::default()
        });
        let next = skip_ws(text, p);
        if !text[next..].starts_with(tool_start) {
            p = next;
            break;
        }
        p = next;
    }
    if calls.is_empty() {
        return None;
    }
    let (content, reasoning) = if recovered_unclosed_tool {
        unterminated_reasoning_before_tool(text, content_len)
    } else {
        split_reasoning_content(text, content_len, ChatFormat::DeepSeek)
    };
    Some(ParsedGenerated {
        content,
        reasoning,
        calls,
        raw_dsml: if syntax == ModelSyntax::Glm53 {
            String::new()
        } else {
            String::from_utf8_lossy(&text[raw_start..p]).into_owned()
        },
        raw_tool_text: if syntax == ModelSyntax::Glm53 {
            String::from_utf8_lossy(&text[raw_start..p]).into_owned()
        } else {
            String::new()
        },
        ok: true,
        recovered: recovered_unclosed_tool,
    })
}

pub fn parse_generated_message(
    syntax: ModelSyntax,
    text: &[u8],
    require_thinking_closed: bool,
    format: ChatFormat,
    orders: &[ToolSchemaOrder],
) -> ParsedGenerated {
    let parsed = match syntax {
        ModelSyntax::Motif3 | ModelSyntax::Exaone | ModelSyntax::Axk2Vq => {
            parse_hermes_generated(text, require_thinking_closed)
        }
        ModelSyntax::Dots3 => parse_dots3_generated(text, require_thinking_closed),
        ModelSyntax::SolarOpen2 => parse_solar_generated(text, require_thinking_closed, orders),
        // Step shares this output XML, but renders input through its own Jinja.
        ModelSyntax::Qwen4Exp
        | ModelSyntax::Step37
        | ModelSyntax::Mimo2
        | ModelSyntax::Qwen35
        | ModelSyntax::NaiveN05 => {
            parse_qwen_generated(syntax, text, require_thinking_closed, orders)
        }
        ModelSyntax::K2Horizon => parse_k2_generated(text, require_thinking_closed, orders),
        // Ling emits GLM's tool XML, not Qwen's JSON envelope.
        ModelSyntax::Glm53 | ModelSyntax::Ling3Vl => {
            parse_glm_generated(syntax, text, require_thinking_closed, orders)
        }
        // Malformed tool envelopes must not become user-visible raw text.
        ModelSyntax::Inkling => return crate::render::inkling::parse(text).unwrap_or_default(),
        ModelSyntax::BeamVq => beam::parse(text, orders),
        ModelSyntax::Ernie => Some(ernie::parse(text, require_thinking_closed, orders)),
        ModelSyntax::Xing41 => Some(xing41::parse(text, require_thinking_closed, orders)),
        ModelSyntax::Hy4 => Some(hy4::parse(text, require_thinking_closed, orders)),
        ModelSyntax::IQuestQ1 => Some(iquest::parse(text, require_thinking_closed, orders)),
        ModelSyntax::MinimaxVq => Some(minimax::parse(text, require_thinking_closed, orders)),
        ModelSyntax::Gemma4 => Some(gemma4::parse(text, require_thinking_closed)),
        ModelSyntax::DeepSeek => {
            if format == ChatFormat::SolarOpen2 {
                parse_solar_generated(text, require_thinking_closed, orders)
            } else if format == ChatFormat::Qwen4Exp {
                parse_qwen_generated(syntax, text, require_thinking_closed, orders)
            } else if format == ChatFormat::K2Horizon {
                parse_k2_generated(text, require_thinking_closed, orders)
            } else {
                parse_dsml_generated(text, require_thinking_closed)
            }
        }
    };
    parsed.unwrap_or(ParsedGenerated {
        content: text.to_vec(),
        ok: false,
        ..Default::default()
    })
}

pub fn parse_generated_for_model_id(
    model_id: i32,
    text: &[u8],
    require_thinking_closed: bool,
    orders: &[ToolSchemaOrder],
) -> ParsedGenerated {
    let syntax = syntax_for_model_id(model_id);
    let format = crate::generate::chat_format_for_syntax(syntax);
    parse_generated_message(syntax, text, require_thinking_closed, format, orders)
}

fn split_reasoning_response(
    text: &[u8],
    format: ChatFormat,
    require_thinking_closed: bool,
) -> (Vec<u8>, Vec<u8>) {
    if format == ChatFormat::Gemma4 {
        return gemma4::visible(text, require_thinking_closed);
    }
    let end = think_end(format).as_bytes();
    if require_thinking_closed && find_last_substr(text, end).is_none() {
        let start = think_start(format).as_bytes();
        let body = if text.starts_with(start) {
            &text[start.len()..]
        } else {
            text
        };
        return (Vec::new(), body.to_vec());
    }
    split_reasoning_content(text, text.len(), format)
}

/// C `parse_generated_message_for_response_model`. No-tools never
/// extracts calls. Parse failure with a seen start becomes raw-text
/// fallback; finish becomes `stop` unless it was `length` or `error`.
pub fn parse_generated_for_response(
    syntax: ModelSyntax,
    text: &[u8],
    has_tools: bool,
    saw_tool_start: bool,
    require_thinking_closed: bool,
    format: ChatFormat,
    orders: &[ToolSchemaOrder],
    finish: &str,
) -> (ParsedGenerated, &'static str) {
    // Channel-framed output always parses its channels.
    if matches!(syntax, ModelSyntax::Inkling | ModelSyntax::BeamVq) {
        let mut parsed =
            parse_generated_message(syntax, text, require_thinking_closed, format, orders);
        if !has_tools {
            parsed.calls.clear();
        }
        if !parsed.ok {
            parsed.recovered = has_tools && saw_tool_start && finish != "error";
            return (
                parsed,
                if finish == "length" {
                    "length"
                } else {
                    "error"
                },
            );
        }
        return (parsed, intern_finish(finish));
    }
    if !has_tools {
        let (content, reasoning) = if syntax == ModelSyntax::IQuestQ1 {
            let (body, reasoning) = iquest::split(text, require_thinking_closed);
            (body.to_vec(), reasoning)
        } else {
            split_reasoning_response(text, format, require_thinking_closed)
        };
        return (
            ParsedGenerated {
                content,
                reasoning,
                ok: true,
                ..Default::default()
            },
            intern_finish(finish),
        );
    }
    let parsed = parse_generated_message(syntax, text, require_thinking_closed, format, orders);
    if parsed.ok {
        return (parsed, intern_finish(finish));
    }
    let recovered = has_tools && saw_tool_start && finish != "error";
    let out_finish = if recovered {
        if finish == "length" {
            "length"
        } else {
            "stop"
        }
    } else {
        intern_finish(finish)
    };
    // A malformed call still belongs to the answer channel. Falling back to
    // the entire generation would expose Gemma's thought channel as content.
    let (content, reasoning) = if matches!(
        syntax,
        ModelSyntax::Gemma4 | ModelSyntax::Hy4 | ModelSyntax::Ernie | ModelSyntax::Xing41
    ) {
        split_reasoning_response(text, format, require_thinking_closed)
    } else {
        (text.to_vec(), Vec::new())
    };
    (
        ParsedGenerated {
            content,
            reasoning,
            ok: false,
            recovered,
            ..Default::default()
        },
        out_finish,
    )
}

fn intern_finish(finish: &str) -> &'static str {
    match finish {
        "tool_calls" => "tool_calls",
        "length" => "length",
        "error" => "error",
        _ => "stop",
    }
}

/// The artifact's quoted tool root: the bare tool name with the residue of the
/// `name="` attribute the reference's own prompt teaches (`<read_file">`,
/// ds4_server.c:2580-2589), which the finish-level parse recovers in
/// dsml_tolerant_tool_root_scan.  The predicate is that function's, on
/// purpose: the tracker must recognise exactly the blocks the parse serves,
/// because a tag the parse ignores would leave the client without both the
/// markup and the calls.  A tag naming no declared tool is model text.
fn dsml_find_declared_tool_root(s: &[u8], orders: &[ToolSchemaOrder]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for o in orders {
        for n in [o.name.as_str(), o.wire_name.as_str()] {
            if n.is_empty() {
                continue;
            }

            let mut open = Vec::with_capacity(n.len() + 1);
            open.push(b'<');
            open.extend_from_slice(n.as_bytes());

            let mut from = 0;
            while let Some(rel) = find_substr(&s[from..], &open) {
                let body_start = from + rel + open.len();
                let Some(gt) = s[body_start..].iter().position(|&c| c == b'>') else {
                    break;
                };

                // Empty body or the one stray quote; any other body is not
                // this rule's shape (dsml_tolerant_tool_root_scan, tools.rs).
                let body = &s[body_start..body_start + gt];
                if body.is_empty() || body == b"\"" {
                    let at = from + rel;
                    if best.map_or(true, |b| at < b) {
                        best = Some(at);
                    }
                    break;
                }
                from = body_start;
            }
        }
    }
    best
}

pub fn find_tool_start(s: &[u8], format: ChatFormat, orders: &[ToolSchemaOrder]) -> Option<usize> {
    match format {
        ChatFormat::IQuestQ1 => find_substr(s, crate::render::IQUEST_TOOL_CALL_START.as_bytes()),
        ChatFormat::Ernie => find_substr(s, ernie::START.as_bytes()),
        ChatFormat::Hy4 => find_substr(s, hy4::START.as_bytes()),
        ChatFormat::SolarOpen2 => find_substr(s, SOLAR_TOOL_CALLS.as_bytes()),
        ChatFormat::Exaone => find_substr(s, b"<tool_call>"),
        ChatFormat::Qwen4Exp | ChatFormat::Xing41 => {
            find_substr(s, QWEN_TOOL_CALL_START.as_bytes())
        }
        ChatFormat::K2Horizon => find_substr(s, crate::render::K2_TOOL_CALLS_START.as_bytes()),
        ChatFormat::Inkling => find_substr(s, crate::render::inkling::INVOKE.as_bytes()),
        // `<|constrain|>` never occurs in prose; ` to=` may.
        ChatFormat::Beam => find_substr(s, beam::TOOL.as_bytes()),
        ChatFormat::Minimax => find_substr(s, minimax::TOOL_CALL_START.as_bytes()),
        ChatFormat::Gemma4 => find_substr(s, gemma4::CALL_OPEN.as_bytes()),
        ChatFormat::DeepSeek => {
            let cands = [
                DSML_TOOL_CALLS_START.as_bytes(),
                DSML_TOOL_CALLS_START_SHORT.as_bytes(),
                // The official spaced generation (the trained spelling for the
                // <｜System｜> tokenizer): `<｜ calls>` / `<｜ invoke`.
                DSML_TOOL_CALLS_START_SPACED.as_bytes(),
                DSML_INVOKE_START_SPACED.as_bytes(),
                b"<tool_calls>",
                b"<tool_call>",
                b"<dots_function_call>",
                // The V4.1 artifact sometimes drops the wrapper entirely and
                // opens straight with an invoke (observed 2026-10-11,
                // open-grok session 01a127cf), and the shim records a short
                // `<...calls>` wrapper (~/youngai/tool-shim/shim.py:44-48).
                // Without these the live stream never enters tool mode, so
                // the block streams as visible content while the
                // finish-level tolerant parse still serves the calls.
                DSML_INVOKE_START.as_bytes(),
                DSML_INVOKE_START_SHORT.as_bytes(),
                b"<invoke",
                b"<\xef\xbd\x9cDSML\xef\xbd\x9ccalls>",
                b"<DSML\xef\xbd\x9ccalls>",
                b"<calls>",
            ];
            // The earliest occurrence wins across both families: a quoted
            // root and a decorated wrapper can appear in one turn, and the
            // block starts where the first of them does.
            let marker = cands.iter().filter_map(|p| find_substr(s, p)).min();
            [marker, dsml_find_declared_tool_root(s, orders)]
                .into_iter()
                .flatten()
                .min()
        }
    }
}

pub fn find_tool_end(s: &[u8], format: ChatFormat) -> Option<usize> {
    match format {
        ChatFormat::IQuestQ1 => find_substr(s, crate::render::IQUEST_TOOL_CALL_END.as_bytes()),
        ChatFormat::Ernie => find_substr(s, ernie::END.as_bytes()),
        ChatFormat::Hy4 => find_substr(s, hy4::END.as_bytes()),
        ChatFormat::SolarOpen2 => find_substr(s, SOLAR_TOOL_CALL_END.as_bytes()),
        ChatFormat::Exaone => find_substr(s, b"</tool_call>"),
        ChatFormat::Qwen4Exp | ChatFormat::Xing41 => find_substr(s, QWEN_TOOL_CALL_END.as_bytes()),
        ChatFormat::K2Horizon => find_substr(s, crate::render::K2_TOOL_CALLS_END.as_bytes()),
        ChatFormat::Inkling => find_substr(s, crate::render::inkling::END.as_bytes()),
        ChatFormat::Beam => find_substr(s, beam::CALL.as_bytes()),
        ChatFormat::Minimax => find_substr(s, minimax::TOOL_CALL_END.as_bytes()),
        ChatFormat::Gemma4 => find_substr(s, gemma4::CALL_CLOSE.as_bytes()),
        ChatFormat::DeepSeek => {
            let cands = [
                DSML_TOOL_CALLS_END.as_bytes(),
                DSML_TOOL_CALLS_END_SHORT.as_bytes(),
                // The official spaced generation: the engine's
                // find_any_tool_end walks all four syntaxes
                // (server_dsml_parse.c:88-93).  Without the spaced close the
                // live stream never closed a spaced block, so the loop drew
                // one extra token (EOS) after the wrapper -- the engine stops
                // at the tag (chat gate, 2026-10-11).
                DSML_TOOL_CALLS_END_SPACED.as_bytes(),
                b"</tool_calls>",
                b"</tool_call>",
                b"</dots_function_call>",
            ];
            cands.iter().filter_map(|p| find_substr(s, p)).min()
        }
    }
}

#[allow(dead_code)]
pub fn observe_tool_markers(
    scan: &[u8],
    saw_start: &mut bool,
    saw_end: &mut bool,
    format: ChatFormat,
    orders: &[ToolSchemaOrder],
) -> (bool, bool) {
    let had_start = *saw_start;
    let start = find_tool_start(scan, format, orders);
    if start.is_some() {
        *saw_start = true;
    }
    let end_scan = if had_start { Some(0) } else { start };
    let end = end_scan.and_then(|off| find_tool_end(&scan[off..], format));
    if end.is_some() {
        *saw_end = true;
    }
    let entered = *saw_start && !had_start;
    let closed = *saw_end && end.is_some();
    // closed should be "became true this observe". Caller tracks old_end.
    (entered, closed)
}

struct ToolIdState {
    next: u128,
    blocked: HashMap<(u8, u128), usize>,
}

static TOOL_ID_STATE: OnceLock<Mutex<ToolIdState>> = OnceLock::new();

fn tool_id_seed() -> u128 {
    let mut bytes = [0u8; 16];
    if File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .is_ok()
    {
        return u128::from_le_bytes(bytes);
    }
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    time ^ u128::from(std::process::id())
}

fn tool_id_kind(prefix: &str) -> u8 {
    u8::from(prefix == "toolu_")
}

#[cfg(any(feature = "native", test))]
fn tool_id_key(id: &str) -> Option<(u8, u128)> {
    let (kind, hex) = if let Some(hex) = id.strip_prefix("call_") {
        (0, hex)
    } else if let Some(hex) = id.strip_prefix("toolu_") {
        (1, hex)
    } else {
        return None;
    };
    if hex.len() != 32 {
        return None;
    }
    Some((kind, u128::from_str_radix(hex, 16).ok()?))
}

fn mint_tool_id_from(state: &mut ToolIdState, prefix: &str) -> String {
    loop {
        let value = state.next;
        state.next = state.next.wrapping_add(1);
        if !state.blocked.contains_key(&(tool_id_kind(prefix), value)) {
            return format!("{prefix}{value:032x}");
        }
    }
}

pub(crate) fn mint_tool_id(prefix: &str) -> String {
    let state = TOOL_ID_STATE.get_or_init(|| {
        Mutex::new(ToolIdState {
            next: tool_id_seed(),
            blocked: HashMap::new(),
        })
    });
    mint_tool_id_from(
        &mut state.lock().unwrap_or_else(|error| error.into_inner()),
        prefix,
    )
}

#[cfg(any(feature = "native", test))]
pub(crate) fn reserve_tool_id(id: &str) {
    let Some(key) = tool_id_key(id) else {
        return;
    };
    let state = TOOL_ID_STATE.get_or_init(|| {
        Mutex::new(ToolIdState {
            next: tool_id_seed(),
            blocked: HashMap::new(),
        })
    });
    let mut state = state.lock().unwrap_or_else(|error| error.into_inner());
    *state.blocked.entry(key).or_default() += 1;
}

#[cfg(any(feature = "native", test))]
pub(crate) fn release_tool_id(id: &str) {
    let Some(key) = tool_id_key(id) else {
        return;
    };
    let Some(state) = TOOL_ID_STATE.get() else {
        return;
    };
    let mut state = state.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(refs) = state.blocked.get_mut(&key) {
        if *refs <= 1 {
            state.blocked.remove(&key);
        } else {
            *refs -= 1;
        }
    }
}

fn assign_tool_ids_with(
    calls: &mut [ToolCall],
    prefix: &str,
    mut mint: impl FnMut(&str) -> String,
) {
    let mut used: HashSet<String> = calls
        .iter()
        .filter(|call| !call.id.is_empty())
        .map(|call| call.id.clone())
        .collect();
    for tc in calls {
        while tc.id.is_empty() {
            let id = mint(prefix);
            if used.insert(id.clone()) {
                tc.id = id;
            }
        }
    }
}

pub fn assign_tool_ids(calls: &mut [ToolCall], prefix: &str) {
    assign_tool_ids_with(calls, prefix, mint_tool_id);
}

fn stop_list_find_from(stops: &[String], text: &[u8], from: usize) -> Option<(usize, usize)> {
    if stops.is_empty() || from > text.len() {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        let needle = s.as_bytes();
        if from + needle.len() > text.len() {
            continue;
        }
        if let Some(rel) = find_substr(&text[from..], needle) {
            let pos = from + rel;
            if best.map(|(p, _)| pos < p).unwrap_or(true) {
                best = Some((pos, needle.len()));
            }
        }
    }
    best
}

fn stop_list_max_len(stops: &[String]) -> usize {
    stops.iter().map(|s| s.len()).max().unwrap_or(0)
}

fn stop_list_stream_safe_len(stops: &[String], text_len: usize) -> usize {
    let max = stop_list_max_len(stops);
    if max <= 1 || text_len <= max - 1 {
        return if max <= 1 { text_len } else { 0 };
    }
    text_len - (max - 1)
}

fn tool_marker_stream_safe_len(text: &[u8], format: ChatFormat) -> usize {
    let marks: &[&[u8]] = match format {
        ChatFormat::IQuestQ1 => &[crate::render::IQUEST_TOOL_CALL_START.as_bytes()],
        ChatFormat::Ernie => &[ernie::START.as_bytes()],
        ChatFormat::Hy4 => &[hy4::START.as_bytes()],
        ChatFormat::SolarOpen2 => &[SOLAR_TOOL_CALLS.as_bytes()],
        ChatFormat::Exaone => &[b"<tool_call>"],
        ChatFormat::Qwen4Exp | ChatFormat::Xing41 => &[QWEN_TOOL_CALL_START.as_bytes()],
        ChatFormat::K2Horizon => &[crate::render::K2_TOOL_CALLS_START.as_bytes()],
        ChatFormat::Inkling => &[crate::render::inkling::INVOKE.as_bytes()],
        ChatFormat::Beam => &[beam::TOOL.as_bytes()],
        ChatFormat::Minimax => &[minimax::TOOL_CALL_START.as_bytes()],
        ChatFormat::Gemma4 => &[gemma4::CALL_OPEN.as_bytes()],
        ChatFormat::DeepSeek => &[
            DSML_TOOL_CALLS_START.as_bytes(),
            DSML_TOOL_CALLS_START_SHORT.as_bytes(),
            b"<tool_call>",
            b"<dots_function_call>",
        ],
    };
    if text.is_empty() {
        return 0;
    }
    let mut safe = text.len();
    for m in marks {
        if m.len() <= 1 {
            continue;
        }
        let mut k = (m.len() - 1).min(text.len());
        while k >= 1 {
            if text[text.len() - k..].starts_with(&m[..k]) {
                let pos = text.len() - k;
                if pos < safe {
                    safe = pos;
                }
                break;
            }
            k -= 1;
        }
    }
    safe
}

#[derive(Debug, Clone)]
pub struct SemAccum {
    pub text: Vec<u8>,
    pub track_tools: bool,
    cut_tool_syntax: bool,
    think_gates: bool,
    gemma: Option<gemma4::channels::TokenScan>,
    chat_format: ChatFormat,
    /// The request's declared tools: the start scan recognises the artifact's
    /// quoted root (`<read_file">`) only for a name some tool declares, the
    /// same predicate the finish-level tolerant parse applies
    /// (dsml_find_declared_tool_root).  Empty for a request with no tools.
    tool_orders: Vec<ToolSchemaOrder>,
    thinking_inside: bool,
    think_tail: Vec<u8>,
    stop_scan_from: usize,
    tool_scan_from: usize,
    tool_scan_waiting: bool,
    pub saw_tool_start: bool,
    pub saw_tool_end: bool,
    pub verdict: Option<&'static str>,
    pub matched_stop: Option<String>,
    pub completion: i32,
    pub reasoning_tokens: i32,
    pub dsml: DsmlDecodeTracker,
    required_tool_prefix_pos: i32,
}

#[derive(Debug, Clone, Default)]
pub struct SemFeed {
    pub emit_limit: usize,
    pub hit_stop: bool,
    pub tool_block_closed: bool,
    pub entered_tool_block: bool,
    pub tool_syntax_cut: bool,
}

impl SemAccum {
    pub fn init(
        kind_chat: bool,
        has_tools: bool,
        think_enabled: bool,
        format: ChatFormat,
        prompt: &[u8],
    ) -> Self {
        let mut a = Self {
            text: Vec::new(),
            track_tools: kind_chat && has_tools,
            cut_tool_syntax: kind_chat && !has_tools && format != ChatFormat::IQuestQ1,
            think_gates: think_enabled || matches!(format, ChatFormat::Inkling | ChatFormat::Beam),
            gemma: (format == ChatFormat::Gemma4).then(|| gemma4::channels::TokenScan::new(prompt)),
            chat_format: format,
            tool_orders: Vec::new(),
            thinking_inside: false,
            think_tail: Vec::new(),
            stop_scan_from: 0,
            tool_scan_from: 0,
            tool_scan_waiting: think_enabled,
            saw_tool_start: false,
            saw_tool_end: false,
            verdict: None,
            matched_stop: None,
            completion: 0,
            reasoning_tokens: 0,
            dsml: DsmlDecodeTracker::default(),
            required_tool_prefix_pos: 0,
        };
        if let Some(gemma) = &a.gemma {
            a.thinking_inside = gemma.scanner.thought;
        } else if !prompt.is_empty() {
            a.feed_thinking(prompt);
        } else if think_enabled && !matches!(format, ChatFormat::Inkling | ChatFormat::Minimax) {
            a.thinking_inside = true;
        }
        // Harmony opens every reply with its analysis message.
        if format == ChatFormat::Beam {
            a.thinking_inside = true;
        }
        a.tool_scan_waiting = a.think_gates && a.thinking_inside;
        a
    }

    /// Declare the request's tools after `init`, so the start scan can take
    /// the artifact's quoted root into tool mode.  Separate from `init` so the
    /// callers with no parse at hand (and the tapes) keep their signature.
    pub fn set_tool_orders(&mut self, orders: &[ToolSchemaOrder]) {
        self.tool_orders.clear();
        self.tool_orders.extend_from_slice(orders);
    }

    fn feed_thinking(&mut self, piece: &[u8]) {
        if self.chat_format == ChatFormat::Beam {
            // Analysis closes at `<|end|>` or a bare `<|start|>assistant`;
            // a call header's analysis channel (spaced) opens nothing.
            let (open, ends) = (
                beam::ANALYSIS.as_bytes(),
                [beam::END.as_bytes(), beam::ASSISTANT.as_bytes()],
            );
            let keep = beam::ASSISTANT.len().max(open.len());
            for &byte in piece {
                if self.think_tail.len() == keep {
                    self.think_tail.remove(0);
                }
                self.think_tail.push(byte);
                if self.think_tail.ends_with(open) {
                    self.thinking_inside = true;
                } else if ends.iter().any(|end| self.think_tail.ends_with(end)) {
                    self.thinking_inside = false;
                }
            }
            return;
        }
        // Inkling and MiniMax open their think span in the generation.
        if matches!(self.chat_format, ChatFormat::Inkling | ChatFormat::Minimax) {
            let start = think_start(self.chat_format).as_bytes();
            let end = think_end(self.chat_format).as_bytes();
            let keep = start.len().max(end.len());
            for &byte in piece {
                if self.think_tail.len() == keep {
                    self.think_tail.remove(0);
                }
                self.think_tail.push(byte);
                if self.think_tail.ends_with(start) {
                    self.thinking_inside = true;
                } else if self.think_tail.ends_with(end) {
                    self.thinking_inside = false;
                }
            }
            return;
        }
        for &c in piece {
            if self.think_tail.len() == 16 {
                self.think_tail.remove(0);
            }
            self.think_tail.push(c);
            if tail_ends_with(&self.think_tail, b"<think>")
                || tail_ends_with(&self.think_tail, SOLAR_THINK_START.as_bytes())
                || tail_ends_with(&self.think_tail, crate::render::K2_THINK_START.as_bytes())
            {
                self.thinking_inside = true;
            } else if tail_ends_with(&self.think_tail, b"</think>")
                || tail_ends_with(&self.think_tail, SOLAR_THINK_END.as_bytes())
                || tail_ends_with(&self.think_tail, crate::render::K2_THINK_END.as_bytes())
            {
                self.thinking_inside = false;
            }
        }
    }

    /// The engine's v41_syntax_greedy (server_generate_v41.c): a COPY of the
    /// tracker and the thinking state over the emitted text + the ahead pieces;
    /// true = the next position is tool-call syntax, so the native takes the raw
    /// argmax there.  The engine keeps that state in its native v41_gen; the
    /// port's text lives here, so the caller supplies the ahead pieces and this
    /// rebuilds the copy on a clone (the DSML tracker re-scans from the start,
    /// the thinking scanner follows the same windows).  The request gate is the
    /// engine's own: only a chat request with tools asks at all.
    pub fn syntax_greedy(&self, ahead: &[Vec<u8>]) -> bool {
        let mut probe = self.clone();
        for piece in ahead {
            probe.feed_thinking(piece);
            probe.dsml.update(&probe.text);
        }
        !probe.thinking_inside && dsml_decode_state_is_syntax(probe.dsml.decode)
    }

    /// A stop token's text (Beam's `<|call|>` closes the last call): parsers
    /// and streams see it, usage does not count it, as no stop token is.
    pub fn feed_stop(&mut self, piece: &[u8], stops: &[String]) -> SemFeed {
        let counts = (self.completion, self.reasoning_tokens);
        let feed = self.feed(piece, stops);
        (self.completion, self.reasoning_tokens) = counts;
        feed
    }

    pub fn feed(&mut self, piece: &[u8], stops: &[String]) -> SemFeed {
        let mut f = SemFeed::default();
        let start = self.text.len();
        self.text.extend_from_slice(piece);
        if let Some(gemma) = &mut self.gemma {
            self.reasoning_tokens += gemma.feed(&self.text, start);
            self.thinking_inside = gemma.scanner.thought;
        } else {
            if self.think_gates && self.thinking_inside {
                self.reasoning_tokens += 1;
            }
            self.feed_thinking(piece);
        }
        self.completion += 1;
        if self.track_tools && self.chat_format == ChatFormat::DeepSeek {
            self.dsml.update(&self.text);
        }

        let hit = stop_list_find_from(stops, &self.text, self.stop_scan_from);
        f.emit_limit = if let Some((pos, _)) = hit {
            pos
        } else {
            stop_list_stream_safe_len(stops, self.text.len())
        };
        if f.emit_limit > self.text.len() {
            f.emit_limit = self.text.len();
        }
        if hit.is_none() {
            let max = stop_list_max_len(stops);
            if max > 1 {
                let hold = max - 1;
                self.stop_scan_from = if self.text.len() > hold {
                    self.text.len() - hold
                } else {
                    0
                };
            }
        }
        if self.cut_tool_syntax {
            let safe = tool_marker_stream_safe_len(&self.text, self.chat_format);
            if f.emit_limit > safe {
                f.emit_limit = safe;
            }
        }

        let mut cut_pos = None;
        if self.track_tools || self.cut_tool_syntax {
            if let Some(gemma) = &self.gemma {
                let scanner = &gemma.scanner;
                f.entered_tool_block = scanner.call_start.is_some() && !self.saw_tool_start;
                f.tool_block_closed = scanner.call_closed && !self.saw_tool_end;
                self.saw_tool_start = scanner.call_start.is_some();
                self.saw_tool_end = scanner.call_closed;
                if f.entered_tool_block && self.cut_tool_syntax {
                    cut_pos = scanner.call_start;
                }
            } else if self.think_gates && self.thinking_inside {
                self.tool_scan_waiting = true;
                self.tool_scan_from = self.text.len();
            } else {
                if self.tool_scan_waiting {
                    let marker = think_end(self.chat_format).as_bytes();
                    self.tool_scan_from = find_last_substr(&self.text, marker)
                        .map(|i| i + marker.len())
                        .unwrap_or(self.text.len())
                        .min(self.text.len());
                    self.tool_scan_waiting = false;
                }
                if self.tool_scan_from > self.text.len() {
                    self.tool_scan_from = self.text.len();
                }
                let scan = &self.text[self.tool_scan_from..];
                let old_start = self.saw_tool_start;
                let old_end = self.saw_tool_end;
                // The reference reads the tracker for the block's markers
                // (ds4_server.c:7755 observe_tool_markers).  GLM's argument
                // values are free text, so a `</tool_call>` written into one is
                // payload; the text scan would close the block there and cut
                // the call (ds4_server.c:20608 test_tool_control_text_inside_arguments).
                // The opening follows the same tracker: a DSML spelling in GLM
                // prose is text, and opening on it would leave a block the GLM
                // tracker never closes.
                let glm = self.dsml.tool_syntax() == ToolSyntax::Glm;
                let start = if !glm {
                    find_tool_start(scan, self.chat_format, &self.tool_orders)
                } else if self.dsml.block_started() {
                    find_substr(scan, GLM_TOOL_CALL_START.as_bytes())
                } else {
                    None
                };
                if start.is_some() {
                    self.saw_tool_start = true;
                }
                let closed = if glm {
                    self.saw_tool_start && self.dsml.block_closed()
                } else {
                    let end_off = if old_start { Some(0) } else { start };
                    end_off
                        .and_then(|o| find_tool_end(&scan[o..], self.chat_format))
                        .is_some()
                };
                if closed {
                    self.saw_tool_end = true;
                }
                f.entered_tool_block = self.saw_tool_start && !old_start;
                f.tool_block_closed = self.saw_tool_end && !old_end;
                if f.entered_tool_block && self.cut_tool_syntax {
                    if let Some(m) = start {
                        cut_pos = Some(self.tool_scan_from + m);
                    }
                }
                let marker_hold = 80;
                let hold_from = if self.text.len() > marker_hold {
                    self.text.len() - marker_hold
                } else {
                    0
                };
                if hold_from > self.tool_scan_from {
                    self.tool_scan_from = hold_from;
                }
            }
        }

        if let Some((pos, len)) = hit {
            self.matched_stop =
                Some(String::from_utf8_lossy(&self.text[pos..pos + len]).into_owned());
            self.text.truncate(pos);
            self.verdict = Some("stop");
            f.hit_stop = true;
            f.emit_limit = pos;
        } else if self.cut_tool_syntax && cut_pos.is_some() && self.verdict.is_none() {
            let pos = cut_pos.unwrap();
            self.text.truncate(pos);
            self.verdict = Some("stop");
            f.hit_stop = true;
            f.tool_syntax_cut = true;
            if f.emit_limit > pos {
                f.emit_limit = pos;
            }
        } else if self.track_tools
            && self.saw_tool_end
            && self.verdict.is_none()
            && self.chat_format == ChatFormat::DeepSeek
        {
            // C only auto-verdicts DSML format, not Solar/EXAONE.
            self.verdict = Some("tool_calls");
        }
        f
    }

    pub(crate) fn finish_channels(&mut self) {
        let Some(gemma) = &mut self.gemma else {
            return;
        };
        self.reasoning_tokens += gemma.count(&self.text, true);
        self.thinking_inside = gemma.scanner.thought;
        if let Some(start) = gemma.scanner.call_start {
            self.saw_tool_start = true;
            self.saw_tool_end = gemma.scanner.call_closed;
            if self.cut_tool_syntax {
                self.text.truncate(start);
            }
        }
    }

    pub fn thinking_inside(&self) -> bool {
        self.thinking_inside
    }

    pub fn dsml_state(&self) -> DsmlDecodeState {
        if self.track_tools && self.chat_format == ChatFormat::DeepSeek {
            self.dsml.decode
        } else {
            DsmlDecodeState::Outside
        }
    }

    /// C `tracker.model_syntax = ...` (ds4_server.c:7595, :20591): the dialect is
    /// chosen from the served family before the first update, because the start
    /// search differs per dialect.  GLM's `<tool_call>` block is not in the DSML
    /// syntax table, so without this its structural bytes were never recognized
    /// and every position kept the request's draw instead of the raw argmax.
    pub fn set_model_syntax(&mut self, syntax: ModelSyntax) {
        self.dsml.set_tool_syntax(match syntax {
            ModelSyntax::Glm53 => ToolSyntax::Glm,
            _ => ToolSyntax::Dsml,
        });
    }

    pub fn sampling_override(&mut self, p: &SamplePolicy<'_>) -> SampleOverride {
        let forced = crate::dsml::sampling_override(
            self.track_tools,
            self.saw_tool_start,
            self.thinking_inside,
            &mut self.required_tool_prefix_pos,
            p,
        );
        // Beam's Harmony headers follow its grammar, not the drifted weights.
        if forced == SampleOverride::None && self.chat_format == ChatFormat::Beam {
            if let Some(token) = beam::forced_header(&self.text, self.track_tools) {
                return SampleOverride::Token(token);
            }
        }
        forced
    }
}

fn tail_ends_with(tail: &[u8], s: &[u8]) -> bool {
    tail.len() >= s.len() && tail[tail.len() - s.len()..] == s[..]
}

#[cfg(test)]
mod tool_id_tests {
    use super::{assign_tool_ids_with, mint_tool_id_from, ToolIdState};
    use crate::parse::ToolCall;
    use std::collections::{HashMap, VecDeque};

    #[test]
    fn assignment_retries_ids_already_present_in_the_turn() {
        let mut calls = vec![
            ToolCall {
                id: "call_taken".into(),
                ..Default::default()
            },
            ToolCall::default(),
        ];
        let mut minted = VecDeque::from(["call_taken".to_string(), "call_fresh".to_string()]);
        assign_tool_ids_with(&mut calls, "call_", |_| minted.pop_front().unwrap());
        assert_eq!(calls[1].id, "call_fresh");
    }

    #[test]
    fn allocator_skips_reserved_checkpoint_ids() {
        let mut state = ToolIdState {
            next: 7,
            blocked: HashMap::from([((0, 7), 1)]),
        };
        assert_eq!(
            mint_tool_id_from(&mut state, "call_"),
            "call_00000000000000000000000000000008"
        );
    }
}

#[cfg(test)]
mod gemma4_split_tests {
    use super::{parse_generated_for_response, split_reasoning_response};
    use crate::render::ModelSyntax;
    use crate::stream::ChatFormat;

    #[test]
    fn reasoning_channel_is_split_off_the_content() {
        let (content, reasoning) = split_reasoning_response(
            b"<|channel>thought\nthink here\n<channel|>Paris.",
            ChatFormat::Gemma4,
            false,
        );
        assert_eq!(String::from_utf8(content).unwrap(), "Paris.");
        assert_eq!(String::from_utf8(reasoning).unwrap(), "think here\n");
    }

    #[test]
    fn unclosed_reasoning_keeps_the_text_and_the_marker_off() {
        let (content, reasoning) =
            split_reasoning_response(b"<|channel>thought\nthink here", ChatFormat::Gemma4, true);
        assert!(content.is_empty());
        assert_eq!(String::from_utf8(reasoning).unwrap(), "think here");
    }

    #[test]
    fn calls_are_extracted_from_the_answer() {
        let (parsed, _) = parse_generated_for_response(
            ModelSyntax::Gemma4,
            b"<|channel>thought\nplan\n<channel|>Paris.<|tool_call>call:lookup{q:<|\"|>x<|\"|>}<tool_call|>",
            true,
            true,
            false,
            ChatFormat::Gemma4,
            &[],
            "stop",
        );
        assert!(parsed.ok);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "lookup");
        assert_eq!(parsed.calls[0].arguments, "{\"q\":\"x\"}");
        // The channel is the reasoning field, never content (2026-11-05: a
        // tool-enabled turn displayed "<|channel>thought ..." in front of the
        // answer because this content used to keep it).
        assert_eq!(String::from_utf8(parsed.content.clone()).unwrap(), "Paris.");
        assert_eq!(
            String::from_utf8(parsed.reasoning.clone()).unwrap(),
            "plan\n"
        );
    }

    #[test]
    fn a_tool_turn_without_a_call_still_splits_the_channel() {
        let (parsed, _) = parse_generated_for_response(
            ModelSyntax::Gemma4,
            b"<|channel>thought\nweigh the options\n<channel|>I need a tool for that.",
            true,
            false,
            false,
            ChatFormat::Gemma4,
            &[],
            "stop",
        );
        assert!(parsed.ok);
        assert!(parsed.calls.is_empty());
        assert_eq!(
            String::from_utf8(parsed.content.clone()).unwrap(),
            "I need a tool for that."
        );
        assert_eq!(
            String::from_utf8(parsed.reasoning.clone()).unwrap(),
            "weigh the options\n"
        );
    }

    #[test]
    fn malformed_calls_keep_reasoning_out_of_the_fallback() {
        for call in [
            "<|tool_call>call:lookup{q}<tool_call|>",
            "<|tool_call>call:lookup{q:",
        ] {
            for finish in ["stop", "length", "error"] {
                let body = format!("Answer.{call}");
                let text = format!("<|channel>thought\nplan\n<channel|>{body}");
                let (parsed, out_finish) = parse_generated_for_response(
                    ModelSyntax::Gemma4,
                    text.as_bytes(),
                    true,
                    true,
                    false,
                    ChatFormat::Gemma4,
                    &[],
                    finish,
                );
                assert!(!parsed.ok);
                assert!(parsed.calls.is_empty());
                assert_eq!(parsed.content, body.as_bytes());
                assert_eq!(parsed.reasoning, b"plan\n");
                assert_eq!(parsed.recovered, finish != "error");
                assert_eq!(out_finish, finish);
            }
        }
    }

    #[test]
    fn degenerate_markers_never_reach_the_answer() {
        // The measured emission: "``<|tool_call|>" with no open, and a turn
        // close the stop list missed.
        let (parsed, _) = parse_generated_for_response(
            ModelSyntax::Gemma4,
            b"<|channel>thought\nmost_recent_thought<channel|>``<|tool_call|><turn|>",
            true,
            false,
            false,
            ChatFormat::Gemma4,
            &[],
            "stop",
        );
        assert!(parsed.ok);
        assert!(parsed.calls.is_empty());
        let content = String::from_utf8(parsed.content.clone()).unwrap();
        assert_eq!(content, "``");
        assert!(
            !content.contains("<|"),
            "special markers stayed in the answer"
        );
        assert_eq!(
            String::from_utf8(parsed.reasoning.clone()).unwrap(),
            "most_recent_thought"
        );
    }

    /// The traced 128K agent turn: the opener was followed by a space, so the
    /// exact-newline test failed and 30,955 bytes of reasoning were returned
    /// as the answer. Any whitespace after the channel token opens it.
    #[test]
    fn a_space_after_the_opener_still_opens_the_channel() {
        let (content, reasoning) = split_reasoning_response(
            b"<|channel>thought The user wants a Tetris game.\nPlan:\n1. Create.<channel|>Here it is.",
            ChatFormat::Gemma4,
            true,
        );
        assert_eq!(String::from_utf8(content).unwrap(), "Here it is.");
        assert_eq!(
            String::from_utf8(reasoning).unwrap(),
            "The user wants a Tetris game.\nPlan:\n1. Create."
        );
    }

    #[test]
    fn an_empty_channel_with_a_space_opens_and_closes_immediately() {
        let (content, reasoning) = split_reasoning_response(
            b"<|channel>thought <channel|>I cannot search the internet.",
            ChatFormat::Gemma4,
            true,
        );
        assert_eq!(
            String::from_utf8(content).unwrap(),
            "I cannot search the internet."
        );
        assert!(reasoning.is_empty());
    }

    /// With thinking enabled the template does not pre-fill the opener, so the
    /// model writes it, and every traced generation began behind a newline.
    #[test]
    fn an_opener_behind_a_leading_newline_opens_the_channel() {
        let (content, reasoning) = split_reasoning_response(
            b"\n<|channel>thought plan\n<channel|>Stockholm, Gothenburg, Malmo",
            ChatFormat::Gemma4,
            true,
        );
        assert_eq!(
            String::from_utf8(content).unwrap(),
            "Stockholm, Gothenburg, Malmo"
        );
        assert_eq!(String::from_utf8(reasoning).unwrap(), "plan\n");
    }

    /// Text still inside a channel is unfinished thinking, never an answer.
    #[test]
    fn an_unclosed_channel_behind_a_newline_is_reasoning() {
        let (content, reasoning) = split_reasoning_response(
            b"\n<|channel>thought plan that never closes",
            ChatFormat::Gemma4,
            true,
        );
        assert!(content.is_empty());
        assert_eq!(
            String::from_utf8(reasoning).unwrap(),
            "plan that never closes"
        );
    }

    /// A second close directly in front of the answer belongs to neither field.
    #[test]
    fn a_leading_close_marker_is_not_content() {
        let (content, reasoning) = split_reasoning_response(
            b"<|channel>thought\nplan\n<channel|><channel|>Paris.",
            ChatFormat::Gemma4,
            true,
        );
        assert_eq!(String::from_utf8(content).unwrap(), "Paris.");
        assert_eq!(String::from_utf8(reasoning).unwrap(), "plan\n");
    }

    /// The same trace carried `call:<tool_call|>_call:session_title{...}`: a
    /// format marker landed inside the call name, so the body never parsed and
    /// the turn ended with a raw call in the answer.
    #[test]
    fn a_marker_inside_the_call_name_still_parses() {
        let (parsed, _) = parse_generated_for_response(
            ModelSyntax::Gemma4,
            b"<|channel>thought\n<channel|><|tool_call>call:<tool_call|>_call:session_title{t:<|\"|>Dev<|\"|>}<tool_call|>",
            true,
            true,
            false,
            ChatFormat::Gemma4,
            &[],
            "stop",
        );
        assert!(parsed.ok);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "session_title");
        assert!(parsed.content.is_empty());
    }
}

#[cfg(test)]
mod gemma4_scan_tests {
    use super::SemAccum;
    use crate::stream::ChatFormat;

    #[test]
    fn the_scan_follows_the_channel_the_model_opens() {
        let mut acc = SemAccum::init(true, true, true, ChatFormat::Gemma4, b"");
        assert!(!acc.thinking_inside(), "Gemma opens its own channel");
        acc.feed(b"<|channel>thought\n", &[]);
        assert!(acc.thinking_inside());
        acc.feed(b"plan", &[]);
        acc.feed(b"<channel|>", &[]);
        assert!(!acc.thinking_inside());
    }

    #[test]
    fn a_prompt_ending_in_the_channel_starts_inside_it() {
        let acc = SemAccum::init(
            true,
            true,
            true,
            ChatFormat::Gemma4,
            b"<|turn>model\n<|channel>thought\n",
        );
        assert!(acc.thinking_inside());
    }
}
