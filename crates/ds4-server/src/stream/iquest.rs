//! Buffer each XML call until complete; emit ordinary text around calls.
use std::ops::Range;

use crate::parse::{ToolCall, ToolSchemaOrder};
use crate::render::{
    GLM_TOOL_CALL_END, GLM_TOOL_CALL_START, IQUEST_TOOL_CALL_END, IQUEST_TOOL_CALL_START,
};
use crate::tools::iquest::call_body;

use super::{utf8_stream_safe_len, ChatFormat};
use crate::tools::{ernie, hy4, nemochonk, xing41};
use std::collections::VecDeque;

#[derive(Debug)]
pub(super) enum Fragment {
    Text(Range<usize>),
    Call(i32, ToolCall),
}

#[derive(Debug, Default)]
pub(super) struct Channels {
    format: Option<ChatFormat>,
    pending: VecDeque<ToolCall>,
    pub(super) pos: usize,
    pub(super) calls: i32,
    pub(super) text: Vec<u8>,
}

impl Channels {
    pub(super) fn for_tools(format: ChatFormat, enabled: bool) -> Option<Self> {
        (enabled
            && matches!(
                format,
                ChatFormat::IQuestQ1
                    | ChatFormat::Hy4
                    | ChatFormat::Ernie
                    | ChatFormat::Xing41
                    | ChatFormat::Nemochonk
            ))
        .then(|| Self {
            format: Some(format),
            ..Default::default()
        })
    }

    fn next_call(&mut self) -> Option<Fragment> {
        let call = self.pending.pop_front()?;
        let index = self.calls;
        self.calls += 1;
        Some(Fragment::Call(index, call))
    }

    pub(super) fn advance(
        &mut self,
        raw: &[u8],
        final_: bool,
        orders: &[ToolSchemaOrder],
    ) -> Option<Fragment> {
        if let Some(call) = self.next_call() {
            return Some(call);
        }
        if self.pos >= raw.len() {
            return None;
        }
        let (start, end) = match self.format {
            Some(ChatFormat::Hy4) => (hy4::START, hy4::END),
            Some(ChatFormat::Xing41) => (GLM_TOOL_CALL_START, GLM_TOOL_CALL_END),
            Some(ChatFormat::Ernie) => (ernie::START, ernie::END),
            Some(ChatFormat::Nemochonk) => (nemochonk::START, ""),
            _ => (IQUEST_TOOL_CALL_START, IQUEST_TOOL_CALL_END),
        };
        let (start, end) = (start.as_bytes(), end.as_bytes());
        let tail = &raw[self.pos..];
        let marker = tail.windows(start.len()).position(|x| x == start);
        let limit = if let Some(rel) = marker {
            if rel == 0 {
                let first = self.pos + start.len();
                if self.format == Some(ChatFormat::Ernie) {
                    // ERNIE calls are terminal; later non-whitespace invalidates the group.
                    if !final_ {
                        return None;
                    }
                    if ernie::terminal_group(&raw[first..], orders).is_some() {
                        // The finish writer emits the calls with their registered continuation IDs.
                        self.pos = raw.len();
                        return None;
                    }
                    raw.len()
                } else if self.format == Some(ChatFormat::Nemochonk) {
                    // Only the next marker or the end of generation closes a call.
                    let call = nemochonk::call(&raw[first..], orders)
                        .filter(|(used, _)| final_ || first + used < raw.len());
                    if let Some((used, call)) = call {
                        self.pending.push_back(call);
                        self.pos = first + used;
                        return self.next_call();
                    }
                    if !final_ {
                        return None;
                    }
                    raw.len()
                } else if let Some(rel) = match self.format {
                    Some(ChatFormat::Xing41) => xing41::call_end(&raw[first..]),
                    _ => raw[first..].windows(end.len()).position(|x| x == end),
                } {
                    let close = first + rel;
                    let next = close + end.len();
                    let body = &raw[first..close];
                    match self.format {
                        Some(ChatFormat::Hy4) => self
                            .pending
                            .extend(hy4::group(body, orders).into_iter().flatten()),
                        Some(ChatFormat::Xing41) => {
                            self.pending.extend(xing41::call_body(body, orders))
                        }
                        _ => self.pending.extend(call_body(body, orders)),
                    }
                    if let Some(call) = self.next_call() {
                        self.pos = next;
                        return Some(call);
                    }
                    next
                } else if final_ {
                    raw.len()
                } else {
                    return None;
                }
            } else {
                self.pos + rel
            }
        } else if final_ {
            raw.len()
        } else {
            let keep = (1..start.len().min(tail.len() + 1))
                .rev()
                .find(|&n| tail.ends_with(&start[..n]))
                .unwrap_or(0);
            raw.len() - keep
        };
        let limit = utf8_stream_safe_len(raw, self.pos, limit, final_);
        if limit == self.pos {
            return None;
        }
        let span = self.pos..limit;
        self.text.extend_from_slice(&raw[span.clone()]);
        self.pos = limit;
        Some(Fragment::Text(span))
    }
}
