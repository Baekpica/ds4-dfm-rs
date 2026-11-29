//! ERNIE m200k v2p1. Numeric runs are split in threes from the right,
//! then CJK runs are isolated before the release's word/punctuation split.
use super::{bpe_emit_piece, glm_vq::Tables, TokError, Vocab};
use regex::Regex;
use std::{path::Path, sync::LazyLock};

pub(super) fn invalid() -> TokError {
    TokError::InvalidTokenizer("ERNIE m200k v2p1")
}

pub(super) fn tables(path: &Path) -> Result<Tables, TokError> {
    let bytes = crate::ernie55_vq::tokenizer(path).map_err(|_| invalid())?;
    let json = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
    super::embedded_bpe_tables(&json, 201_216, 1216, invalid)
}

pub(super) fn specials(v: &mut Vocab) -> Result<(), TokError> {
    v.bos_id = v.lookup("<|ERNIE_BEGIN|>")?;
    v.eos_id = v.lookup("<|ERNIE_MASK|>")?;
    v.im_start_id = v.lookup("<|ernie:im_start|>")?;
    v.im_end_id = v.lookup("<|ernie:im_end|>")?;
    v.eot_id = v.im_end_id;
    v.think_start_id = v.lookup("<ernie:think>")?;
    v.think_end_id = v.lookup("</ernie:think>")?;
    v.tool_call_start_id = v.lookup("<ernie:tool_call>")?;
    v.tool_call_end_id = v.lookup("</ernie:tool_call>")?;
    v.tool_response_start_id = v.lookup("<ernie:tool_output>")?;
    v.tool_response_end_id = v.lookup("</ernie:tool_output>")?;
    Ok(())
}

static CLASSES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\p{Nd}+|[一-龥぀-ゟ゠-ヿ]+").unwrap());
static WORD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
    r#"[!-/:-@\[-`{-~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+"#
).unwrap()
});

fn words<'a>(s: &'a str, emit: &mut impl FnMut(&'a str)) {
    let mut cursor = 0;
    while let Some(m) = WORD.find_at(s, cursor) {
        if m.start() > cursor {
            emit(&s[cursor..m.start()]);
        }
        let piece = m.as_str();
        cursor = m.end();
        // Python's \s+(?!\S) leaves the final space for a following word.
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
    if cursor < s.len() {
        emit(&s[cursor..]);
    }
}

fn pieces<'a>(s: &'a str, mut emit: impl FnMut(&'a str)) {
    let mut last = 0;
    for m in CLASSES.find_iter(s) {
        words(&s[last..m.start()], &mut emit);
        let part = m.as_str();
        if part.chars().next().unwrap().is_numeric() {
            let count = part.chars().count();
            for (i, (offset, _)) in part.char_indices().enumerate().skip(1) {
                if (count - i).is_multiple_of(3) {
                    emit(&s[last.max(m.start())..m.start() + offset]);
                    last = m.start() + offset;
                }
            }
            emit(&s[last.max(m.start())..m.end()]);
        } else {
            words(part, &mut emit);
        }
        last = m.end();
    }
    words(&s[last..], &mut emit);
}

pub(super) fn encode(v: &Vocab, text: &[u8], out: &mut Vec<i32>) {
    // Byte completions can contain an incomplete code point. Keep its byte IDs.
    for chunk in text.utf8_chunks() {
        pieces(chunk.valid(), |piece| {
            bpe_emit_piece(v, piece.as_bytes(), out)
        });
        if !chunk.invalid().is_empty() {
            bpe_emit_piece(v, chunk.invalid(), out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pretoken_boundaries() {
        let mut out = Vec::new();
        pieces("한글  中文1234567!word", |s| out.push(s));
        assert_eq!(out, ["한글", "  ", "中文", "1", "234", "567", "!word"]);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the ERNIE Preview release tokenizer"]
fn released_ordinary_token_ids() {
    let root = std::env::var_os("DS4_ERNIE55_MODEL").expect("set DS4_ERNIE55_MODEL");
    let v = Vocab::load_path(Path::new(&root), crate::ModelFamily::Ernie55Vq).unwrap();
    for (text, expected) in [
        (
            "한글  中文1234567!word",
            &[5514, 54098, 1468, 14212, 1232, 14169, 21773, 1216, 3940][..],
        ),
        (
            "<|ernie:im_end|>",
            &[185233, 3429, 1675, 1241, 1525, 18741, 110298][..],
        ),
        (
            "🙂 café ١٢٣٤ ＡⅧ",
            &[
                79384, 1427, 74472, 1423, 74355, 95958, 145992, 160095, 1423, 47900, 20847, 1316,
            ][..],
        ),
        ("\n\n  hello", &[1501, 1423, 60066][..]),
        (
            "foo  bar   \t\n baz",
            &[19245, 1423, 6756, 1500, 9779, 44806][..],
        ),
    ] {
        assert_eq!(v.encode_text(text), expected, "{text:?}");
    }
    assert_eq!(v.encode_rendered_chat("<|ernie:im_end|>"), [8]);
}
