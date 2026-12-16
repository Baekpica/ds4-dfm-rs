"""Drive the DS41 DSML conformance oracle (oracle/encoding.py, beside us).

The oracle is the operator-supplied DeepSeek-V4.1 text/vision encoding
implementation, vendored into this repo on 2026-10-18 so the carriage's
single authority travels with the tests instead of sitting in an external
tree.  It is the reference for the DSML carriage: tag spellings, the tools
preamble, the parameter type attribute, the effort header, and the decode
side's acceptance shape.

Two subcommands, both printing the oracle's own bytes so a fixture records
what the oracle produced and not what we believe it produces:

    ref_drive.py encode CASE.json MODE        -> the prompt bytes on stdout
    ref_drive.py parse  COMPLETION.txt MODE   -> the parsed message as JSON

The token ids come from `oracle/encoding_1214.py`, the 1214 release of the
same encoding, which adds `tokenize_prompt` (template controls keep their ids,
caller text stays ordinary).  Its prompt must equal the oracle's byte for
byte; the ids run over the model's tokenizer.json and need `tokenizers`:

    ref_drive.py ids CASE.json MODE TOKENIZER.json -> one id per line

A third subcommand drives a case that carries images, which the two above
refuse by construction (their `assert not images` is what keeps the text-only
legs honest):

    ref_drive.py encode-media CASE.json MODE  -> the prompt bytes on stdout,
                                                 the image records on stderr

MODE is chat or thinking.  ORACLE_SHA256 pins the vendored copy, so a later
edit of the file cannot move the oracle silently: a mismatch fails the run
loudly, and the answer is to re-read the reference, re-pin the constant and
regenerate the fixtures in the same act.

Traps measured on this host (2026-10-18, python 3.13.5), recorded so the
next reader does not re-learn them:

  * a case-level "tools" key is dropped unless the case goes through
    load_cases, which moves it into messages[0] (encoding.py:847-869);
  * thinking_mode accepts only "chat" or "thinking" (encoding.py:596), so a
    typo produces the operator-visible "error all the time" symptom;
  * encode_case alone does not clear the case's own thinking_mode key, which
    wins over the command-line mode (encoding.py:878).
"""

import hashlib
import importlib.util
import json
import pathlib
import sys

REF = pathlib.Path(__file__).resolve().parent / "oracle" / "encoding.py"
ORACLE_SHA256 = "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2"
REF_1214 = REF.with_name("encoding_1214.py")
REF_1214_SHA256 = "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f"

MODES = ("chat", "thinking")


def load_ref(path: pathlib.Path = REF, pinned: str = ORACLE_SHA256) -> object:
    """Import a vendored reference, refusing any revision but the pinned one."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != pinned:
        raise SystemExit(
            f"oracle hash moved: {path} is {digest}, pinned {pinned}\n"
            "re-read the reference, re-pin this constant and regenerate the "
            "fixtures it produced before trusting a verdict"
        )
    spec = importlib.util.spec_from_file_location(path.stem + "_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def encode(ref: object, case_path: str, mode: str) -> str:
    """Render one case through load_cases, the path that keeps its tools."""
    cases = ref.load_cases(case_path)
    assert len(cases) == 1, f"{case_path} holds {len(cases)} cases; pass one at a time"
    prompt, images = ref.encode_case(cases[0], thinking_mode=mode)
    assert not images, f"{case_path} carries {len(images)} images; text-only here"
    return prompt


def encode_media(ref: object, case_path: str, mode: str) -> str:
    """Render one case that carries images, reporting its records on stderr.

    The image records are the oracle's own `_extract_image` output in prompt
    order; they go to stderr so stdout stays the prompt bytes a fixture holds.
    """
    cases = ref.load_cases(case_path)
    assert len(cases) == 1, f"{case_path} holds {len(cases)} cases; pass one at a time"
    prompt, images = ref.encode_case(cases[0], thinking_mode=mode)
    kinds = ", ".join(record.get("type", "?") for record in images)
    print(f"image records: {len(images)} ({kinds})", file=sys.stderr)
    return prompt


def ids(ref: object, case_path: str, mode: str, tokenizer_path: str) -> str:
    """The oracle's token ids for one case, text or media."""
    from tokenizers import Tokenizer

    class Fast:
        """The slice of a fast tokenizer that tokenize_prompt reads."""

        backend_tokenizer = Tokenizer.from_file(tokenizer_path)

    cases = ref.load_cases(case_path)
    assert len(cases) == 1, f"{case_path} holds {len(cases)} cases; pass one at a time"
    want, _ = ref.encode_case(cases[0], thinking_mode=mode)
    new = load_ref(REF_1214, REF_1214_SHA256)
    prompt, _ = new.encode_case(new.load_cases(case_path)[0], thinking_mode=mode)
    assert str(prompt) == want, f"{case_path}: encoding_1214.py renders other bytes"
    return "".join(f"{i}\n" for i in new.tokenize_prompt(prompt, Fast()))


def parse(ref: object, completion_path: str, mode: str) -> str:
    """Parse a completion with the oracle's own parser."""
    text = pathlib.Path(completion_path).read_text()
    msg = ref.parse_message_from_completion_text(text, thinking_mode=mode)
    return json.dumps(msg, ensure_ascii=False, indent=2)


def main() -> None:
    argc = 5 if sys.argv[1:2] == ["ids"] else 4
    if len(sys.argv) != argc or sys.argv[1] not in ("encode", "encode-media", "parse", "ids"):
        raise SystemExit(__doc__.strip().splitlines()[0] + "\nusage: ref_drive.py {encode|encode-media|parse} FILE MODE | ids FILE MODE TOKENIZER.json")
    what, path, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode not in MODES:
        raise SystemExit(f"mode must be one of {MODES}, got {mode!r}")

    ref = load_ref()
    if what == "encode":
        out = encode(ref, path, mode)
    elif what == "encode-media":
        out = encode_media(ref, path, mode)
    elif what == "ids":
        out = ids(ref, path, mode, sys.argv[4])
    else:
        out = parse(ref, path, mode)
    sys.stdout.write(out)


if __name__ == "__main__":
    main()
