//! Tekken v15: tiktoken byte-pair merges over a regex split. An ID is the
//! vocabulary rank plus 1,000 special slots; text never encodes to a special.
use super::{byte_encode, glm_vq::Tables, merge_by, TokError, Vocab};
use crate::nemo_chat::{ARGS, BOS, EOS, MARKERS, THINK, THINK_END, TOOL_CALLS};
use regex::Regex;
use serde::Deserialize;
use std::{path::Path, sync::LazyLock};

const SPECIALS: usize = 1000;
const VOCAB: usize = 262_144;
// Controls the output parser reads. The rest decode to nothing, as the
// reference decoder drops them.
const SHOWN: [i32; 4] = [THINK, THINK_END, TOOL_CALLS, ARGS];
// Digit runs split in threes from the right.
const DIGIT_GROUP: usize = 3;

pub(super) fn invalid() -> TokError {
    TokError::InvalidTokenizer("NemoChonk Tekken v15")
}

#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
}

#[derive(Deserialize)]
struct Word {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct Tekken {
    vocab: Vec<Word>,
    special_tokens: Vec<Special>,
}

fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0);
    for c in text.bytes().filter(|&c| c != b'=') {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = acc << 6 | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

pub(super) fn tables(path: &Path) -> Result<Tables, TokError> {
    let bytes = crate::nemochonk_vq::tokenizer(path).map_err(|_| invalid())?;
    let t: Tekken = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
    let ranked = t.special_tokens.iter().map(|s| s.rank).eq(0..SPECIALS)
        && t.vocab.iter().map(|w| w.rank).eq(0..VOCAB - SPECIALS);
    let named = MARKERS.iter().all(|&(id, text)| {
        t.special_tokens
            .get(id as usize)
            .map(|s| s.token_str.as_str())
            == Some(text)
    });
    if !ranked || !named {
        return Err(invalid());
    }
    let mut tokens = vec![Vec::new(); SPECIALS];
    for id in SHOWN {
        tokens[id as usize] = t.special_tokens[id as usize].token_str.clone().into_bytes();
    }
    for word in &t.vocab {
        let raw = base64(&word.token_bytes).filter(|b| !b.is_empty());
        tokens.push(byte_encode(&raw.ok_or_else(invalid)?));
    }
    Ok(Tables {
        tokens,
        merges: Vec::new(),
        added: Vec::new(),
    })
}

pub(super) fn specials(v: &mut Vocab) {
    v.bos_id = BOS;
    v.eos_id = EOS;
    v.think_start_id = THINK;
    v.think_end_id = THINK_END;
    v.tool_call_start_id = TOOL_CALLS;
}

// config.pattern of tekken.json without its lookaheads: `pieces` splits digit
// runs for `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` and trims for `\s+(?!\S)`.
static SPLIT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
        r"|\p{N}+",
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"|\s*[\r\n]+",
        r"|\s+",
    ))
    .unwrap()
});

fn digits<'a>(run: &'a str, emit: &mut impl FnMut(&'a str)) {
    let count = run.chars().count();
    let mut start = 0;
    for (i, (offset, _)) in run.char_indices().enumerate().skip(1) {
        if (count - i).is_multiple_of(DIGIT_GROUP) {
            emit(&run[start..offset]);
            start = offset;
        }
    }
    emit(&run[start..]);
}

fn pieces<'a>(s: &'a str, mut emit: impl FnMut(&'a str)) {
    let mut cursor = 0;
    while let Some(m) = SPLIT.find_at(s, cursor) {
        let piece = m.as_str();
        cursor = m.end();
        if piece.starts_with(char::is_numeric) {
            digits(piece, &mut emit);
            continue;
        }
        // `\s+(?!\S)` leaves the final space for a following word.
        if cursor < s.len()
            && !piece.contains(['\r', '\n'])
            && piece.chars().all(char::is_whitespace)
        {
            let last = piece.chars().next_back().unwrap().len_utf8();
            if last < piece.len() {
                cursor -= last;
            }
        }
        emit(&s[m.start()..cursor]);
    }
}

// tiktoken: a whole-piece token wins; otherwise merge the adjacent pair of
// lowest rank, leftmost first, until no pair is a token.
fn bpe(raw: &[u8], id: impl Fn(&[u8]) -> Option<i32>, out: &mut Vec<i32>) {
    if let Some(token) = id(raw) {
        out.push(token);
        return;
    }
    let mut sym: Vec<Vec<u8>> = raw.iter().map(|&b| vec![b]).collect();
    merge_by(&mut sym, |a, b| id(&[a, b].concat()).unwrap_or(-1));
    out.extend(sym.iter().filter_map(|s| id(s)));
}

pub(super) fn encode(v: &Vocab, text: &[u8], out: &mut Vec<i32>) {
    let id = |raw: &[u8]| {
        let token = v.token_to_id.get(&byte_encode(raw)).copied();
        token.filter(|&t| t >= SPECIALS as i32)
    };
    // Byte completions can contain an incomplete code point. Keep its byte IDs.
    for chunk in text.utf8_chunks() {
        pieces(chunk.valid(), |piece| bpe(piece.as_bytes(), id, out));
        if !chunk.invalid().is_empty() {
            bpe(chunk.invalid(), id, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        pieces(text, |s| out.push(s));
        out
    }

    #[test]
    fn pretoken_boundaries() {
        assert_eq!(
            split("Hello WORLD camelCase 한글"),
            ["Hello", " WORLD", " camel", "Case", " 한글"]
        );
        assert_eq!(
            split("1234567 12 ٣٤٥٦"),
            ["1", "234", "567", " ", "12", " ", "٣", "٤٥٦"]
        );
        assert_eq!(split("a   b \n  c"), ["a", "  ", " b", " \n", " ", " c"]);
        assert_eq!(split("x  "), ["x", "  "]);
        assert_eq!(
            split("[INST] </s>//\n\nok"),
            ["[INST", "]", " </", "s", ">//\n\n", "ok"]
        );
        assert_eq!(split("🙂 1"), ["🙂", " ", "1"]);
    }

    #[test]
    fn merges_by_rank_leftmost_first() {
        // Ranks: bytes a b c, then "ab" 3, "bc" 4, "abc" 5, "aa" 6.
        let table: [&[u8]; 7] = [b"a", b"b", b"c", b"ab", b"bc", b"abc", b"aa"];
        let id = |raw: &[u8]| table.iter().position(|t| *t == raw).map(|i| i as i32);
        let encode = |raw: &[u8]| {
            let mut out = Vec::new();
            bpe(raw, id, &mut out);
            out
        };
        assert_eq!(encode(b"abc"), [5]);
        // "ab" outranks "bc"; the pair "ab"+"c" then merges to "abc".
        assert_eq!(encode(b"cabc"), [2, 5]);
        assert_eq!(encode(b"bcb"), [4, 1]);
        assert_eq!(encode(b"aaa"), [6, 0]);
        // A byte without a token is dropped, as tiktoken has every byte.
        assert_eq!(encode(b"az"), [0]);
    }

    #[test]
    fn base64_decodes_token_bytes() {
        assert_eq!(base64("AA==").unwrap(), [0]);
        assert_eq!(base64("44O744OZ").unwrap(), "・ベ".as_bytes());
        assert!(base64("*").is_none());
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the NemoChonk release tekken.json"]
fn released_ordinary_token_ids() {
    let root = std::env::var_os("DS4_NEMOCHONK_MODEL").expect("set DS4_NEMOCHONK_MODEL");
    let v = Vocab::load_path(Path::new(&root), crate::ModelFamily::NemochonkVq).unwrap();
    let cases: Vec<(String, Vec<i32>)> = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/nemochonk/text.json"
    ))
    .unwrap();
    for (text, expected) in cases {
        assert_eq!(v.encode_text(&text), expected, "{text:?}");
        let decoded: Vec<u8> = expected.iter().flat_map(|&t| v.token_text(t)).collect();
        assert_eq!(decoded, text.as_bytes(), "{text:?}");
    }
    assert!(v
        .encode_rendered_chat("[INST]</s>")
        .iter()
        .all(|&t| t >= 1000));
    assert_eq!(v.token_text(THINK), b"[THINK]");
    assert_eq!(v.token_text(EOS), b"");
    assert!(v.is_stop(EOS));
}
