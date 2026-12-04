//! Read sampled control markers once, keeping quoted call arguments opaque.
use super::{call_body, CALL_CLOSE, CALL_OPEN, QUOTE, THOUGHT_CLOSE, THOUGHT_OPEN};
use crate::stream::utf8_stream_safe_len;
use std::collections::VecDeque;
use std::ops::Range;

const HEADER: &[u8] = b"<|channel>";
const CLOSE: &[u8] = THOUGHT_CLOSE.as_bytes();
const CALL: &[u8] = CALL_OPEN.as_bytes();
const END_CALL: &[u8] = CALL_CLOSE.as_bytes();
const TEXT_MARKS: &[&[u8]] = &[
    HEADER,
    CLOSE,
    CALL,
    END_CALL,
    b"<|tool_call|>",
    b"<turn|>",
    b"<|turn>",
    b"<|tool_response>",
];
const THOUGHT_MARKS: &[&[u8]] = &[CLOSE, CALL, b"<turn|>", b"<|tool_response>"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Text,
    Thought,
    Call,
}

#[derive(Clone, Debug)]
pub(crate) struct Span {
    pub(crate) kind: Kind,
    pub(crate) body: Range<usize>,
    pub(crate) closed: bool,
}

const THOUGHT_TOKEN: &[u8] = b"<|channel>thought";

/* The end of a thought opener at `at`: the channel token plus the whitespace a
 * sampled emission can write after it (the template writes a newline, the model
 * sometimes a space, and then the reasoning starts on that same line). None
 * when the bytes there are not a complete opener. */
fn thought_open_end(raw: &[u8], at: usize) -> Option<usize> {
    if !raw.get(at..)?.starts_with(THOUGHT_TOKEN) {
        return None;
    }
    let mut n = at + THOUGHT_TOKEN.len();
    while n < raw.len() && raw[n].is_ascii_whitespace() {
        n += 1;
    }
    Some(n)
}

/* Whether the bytes at `at` can still become an opener, so a stream waits
 * rather than deciding. */
fn thought_open_pending(raw: &[u8], at: usize) -> bool {
    let tail = &raw[at..];
    tail.len() < THOUGHT_TOKEN.len() && THOUGHT_TOKEN.starts_with(tail)
}

fn next_mark<'a>(raw: &[u8], marks: &[&'a [u8]], final_: bool) -> (usize, Option<&'a [u8]>) {
    for (at, _) in raw.iter().enumerate().filter(|(_, b)| **b == b'<') {
        let tail = &raw[at..];
        if let Some(&marker) = marks.iter().find(|m| tail.starts_with(m)) {
            return (at, Some(marker));
        }
        if !final_ && marks.iter().any(|m| m.starts_with(tail)) {
            return (at, None);
        }
    }
    (raw.len(), None)
}

#[derive(Clone, Debug)]
struct CallScan {
    /* The body start, just past CALL_OPEN: a close is accepted only when the
     * bytes from here to it parse, because a sampled format marker can land
     * inside the call name (`call:<tool_call|>_call:name{...}`). */
    start: usize,
    pos: usize,
    in_call: bool,
    quoted: bool,
    first_end: Option<usize>,
}

impl CallScan {
    // A later explicit thought close makes even a complete example reasoning.
    // Keep the cursor across chunks while this distinction is unresolved.
    fn advance(&mut self, raw: &[u8], thought: bool) -> Option<usize> {
        self.pos = self.pos.min(raw.len());
        while let Some(rel) = raw[self.pos..].iter().position(|&b| b == b'<') {
            self.pos += rel;
            let tail = &raw[self.pos..];
            if self.in_call && tail.starts_with(QUOTE) {
                self.quoted = !self.quoted;
                self.pos += QUOTE.len();
            } else if !self.quoted && tail.starts_with(END_CALL) {
                /* The first close is not always the call's own. Try each close
                 * until one yields a body the template's syntax accepts; a
                 * stream waits for a later close rather than ending the call
                 * on a marker that landed inside the name. At the final flush
                 * the first close is accepted so the raw-body fallback still
                 * sees the text the model wrote. */
                let close_end = self.pos + END_CALL.len();
                self.first_end.get_or_insert(close_end);
                if !thought
                    && call_body(&String::from_utf8_lossy(&raw[self.start..self.pos])).is_none()
                {
                    /* Not the call's close: keep scanning. A final flush with
                     * no valid close falls back to the whole span below. */
                    self.pos = close_end;
                    continue;
                }
                self.pos = close_end;
                self.in_call = false;
                if !thought {
                    return Some(self.pos);
                }
            } else if !self.quoted && thought && tail.starts_with(CLOSE) {
                return Some(self.pos);
            } else if !self.quoted && tail.starts_with(CALL) {
                self.in_call = true;
                self.pos += CALL.len();
            } else if [QUOTE, END_CALL, CLOSE, CALL]
                .iter()
                .any(|m| m.starts_with(tail))
            {
                return None;
            } else {
                self.pos += 1;
            }
        }
        self.pos = raw.len();
        None
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Scanner {
    pos: usize,
    pub(crate) thought: bool,
    pub(crate) call_start: Option<usize>,
    pub(crate) call_closed: bool,
    pending: Option<CallScan>,
    header: Option<usize>,
}

impl Scanner {
    pub(crate) fn new(thought: bool) -> Self {
        Self {
            pos: 0,
            thought,
            call_start: None,
            call_closed: false,
            pending: None,
            header: None,
        }
    }

    fn span(&mut self, kind: Kind, end: usize, next: usize, closed: bool) -> Span {
        let body = self.pos..end;
        self.pos = next;
        Span { kind, body, closed }
    }

    pub(crate) fn advance(&mut self, raw: &[u8], final_: bool) -> Option<Span> {
        while self.pos < raw.len() {
            if let Some(scan) = &mut self.pending {
                let end = scan.advance(raw, self.thought);
                if let Some(end) = end {
                    self.pending = None;
                    if self.thought {
                        self.thought = false;
                        return Some(self.span(Kind::Thought, end, end + CLOSE.len(), true));
                    }
                    self.call_closed = true;
                    return Some(self.span(Kind::Call, end, end, true));
                }
                if !final_ {
                    return None;
                }
                let first_end = scan.first_end;
                self.pending = None;
                if self.thought {
                    if first_end
                        .filter(|&end| end <= raw.len())
                        .is_some_and(|end| {
                            raw.get(self.pos + CALL.len()..end - END_CALL.len())
                                .and_then(|body| call_body(&String::from_utf8_lossy(body)))
                                .is_some()
                        })
                    {
                        // Only a complete, valid call can recover an unclosed thought.
                        self.thought = false;
                        return Some(self.span(Kind::Thought, self.pos, self.pos, true));
                    }
                    return Some(self.span(Kind::Thought, raw.len(), raw.len(), false));
                }
                return Some(self.span(Kind::Call, raw.len(), raw.len(), false));
            }
            if let Some(from) = self.header {
                let from = from.min(raw.len());
                let Some(rel) = raw[from..].iter().position(|&b| b == b'\n') else {
                    self.header = Some(raw.len());
                    if final_ {
                        self.pos = raw.len();
                    }
                    return None;
                };
                let end = from + rel + 1;
                self.thought = &raw[self.pos..end] == THOUGHT_OPEN.as_bytes();
                self.pos = end;
                self.header = None;
                continue;
            }

            let kind = if self.thought {
                Kind::Thought
            } else {
                Kind::Text
            };
            let marks = if self.thought {
                THOUGHT_MARKS
            } else {
                TEXT_MARKS
            };
            // Accept a repeated opener at the beginning of a prompt-open thought.
            // The model writes that opener itself when thinking is enabled, and
            // it can sit behind a leading newline and end in a space.
            if self.pos == 0 && self.thought {
                let lead = raw.iter().take_while(|b| b.is_ascii_whitespace()).count();
                if let Some(open_end) = thought_open_end(raw, lead) {
                    /* More whitespace can still arrive, and it belongs to the
                     * opener: wait for the first text byte or the final flush. */
                    if open_end == raw.len() && !final_ && raw[open_end - 1] != b'\n' {
                        return None;
                    }
                    self.pos = open_end;
                    continue;
                }
                if !final_
                    && (THOUGHT_OPEN.as_bytes().starts_with(raw) || thought_open_pending(raw, lead))
                {
                    return None;
                }
            }
            let (offset, marker) = next_mark(&raw[self.pos..], marks, final_);
            let end = self.pos + offset;
            /* A thought opener can sit behind a leading newline. Resolve it
             * here, while the whitespace before the header is still part of
             * this unemitted span, so the opener takes its leading whitespace
             * with it instead of publishing a stray newline as content. */
            if !self.thought
                && matches!(marker, Some(m) if m == HEADER)
                && raw[self.pos..end].iter().all(|b| b.is_ascii_whitespace())
            {
                if let Some(open_end) = thought_open_end(raw, end) {
                    if open_end == raw.len() && !final_ && raw[open_end - 1] != b'\n' {
                        return None;
                    }
                    self.thought = true;
                    self.pos = open_end;
                    continue;
                }
                if !final_ && thought_open_pending(raw, end) {
                    return None;
                }
            }
            // A complete marker, or the next ASCII '<', settles the UTF-8 boundary.
            let end = utf8_stream_safe_len(raw, self.pos, end, final_);
            if end > self.pos {
                return Some(self.span(kind, end, end, false));
            }
            match marker? {
                HEADER => {
                    /* The channel token is unambiguous, so the opener is read
                     * here rather than from a whole header line: a sampled
                     * space after `thought` puts the reasoning on that same
                     * line, and any whitespace after the token opens it. */
                    if let Some(open_end) = thought_open_end(raw, self.pos) {
                        if open_end == raw.len() && !final_ && raw[open_end - 1] != b'\n' {
                            return None;
                        }
                        self.thought = true;
                        self.pos = open_end;
                        continue;
                    }
                    if !final_ && thought_open_pending(raw, self.pos) {
                        return None;
                    }
                    self.header = Some(self.pos + HEADER.len());
                }
                CALL => {
                    if !self.thought {
                        self.call_start.get_or_insert(self.pos);
                    }
                    self.pending = Some(CallScan {
                        start: self.pos + CALL.len(),
                        pos: self.pos + CALL.len(),
                        in_call: true,
                        quoted: false,
                        first_end: None,
                    });
                }
                m if self.thought => {
                    self.thought = false;
                    return Some(self.span(Kind::Thought, self.pos, self.pos + m.len(), true));
                }
                m => self.pos += m.len(),
            }
        }
        None
    }
}

/// Keep token starts only while their channel is ambiguous at a split marker
/// or a call inside a thought. The close token counts in its opening channel.
#[derive(Debug, Clone)]
pub(crate) struct TokenScan {
    pub(crate) scanner: Scanner,
    starts: VecDeque<usize>,
}

impl TokenScan {
    pub(crate) fn new(prompt: &[u8]) -> Self {
        Self {
            scanner: Scanner::new(prompt.ends_with(THOUGHT_OPEN.as_bytes())),
            starts: VecDeque::new(),
        }
    }

    pub(crate) fn feed(&mut self, raw: &[u8], start: usize) -> i32 {
        self.starts.push_back(start);
        self.count(raw, false)
    }

    pub(crate) fn count(&mut self, raw: &[u8], final_: bool) -> i32 {
        let mut count = 0;
        while let Some(part) = self.scanner.advance(raw, final_) {
            while let Some(&start) = self.starts.front().filter(|&&s| s < self.scanner.pos) {
                count += i32::from(part.kind == Kind::Thought && start >= part.body.start);
                self.starts.pop_front();
            }
        }
        while self.starts.front().is_some_and(|&s| s < self.scanner.pos) {
            self.starts.pop_front();
        }
        count
    }
}
