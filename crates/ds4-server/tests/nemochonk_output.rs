use ds4_server::generate::chat_format_for_syntax;
use ds4_server::tools::{parse_generated_for_model_id, parse_generated_for_response};
use ds4_server::{
    anthropic_sse_finish_live, anthropic_sse_start_live, anthropic_sse_stream_update,
    openai_sse_finish_live, openai_sse_stream_update, openai_stream_start, responses_sse_created,
    responses_sse_finish_live, responses_sse_stream_update, responses_stream_init,
    syntax_for_model_id, Api, SemAccum, StreamReq, ThinkMode, ToolSchemaOrder, Writer,
    CREATED_TEST,
};
use serde_json::{json, Value};

const ID: i32 = ds4_core::Variant::NemochonkFlashVq as i32;
// The second argument spells a marker: only the next real marker ends a call.
const CALLS: &str = concat!(
    "[TOOL_CALLS]lookup[ARGS]{\"place\": \" 서울 \", \"days\": 2}",
    "[TOOL_CALLS]note[ARGS]{\"text\": \"[TOOL_CALLS]x[ARGS]{}\"}"
);
const CUT_GROUP: &str = "[TOOL_CALLS]lookup[ARGS]{}[TOOL_CALLS]note[ARGS]{";

fn req(api: Api, has_tools: bool) -> StreamReq {
    let syntax = syntax_for_model_id(ID);
    assert_eq!(syntax as i32, ID);
    StreamReq {
        api,
        syntax,
        chat_format: chat_format_for_syntax(syntax),
        has_tools,
        think_mode: ThinkMode::Low,
        reasoning_summary_emit: true,
        tool_orders: ["lookup", "note"]
            .map(|name| ToolSchemaOrder {
                name: name.into(),
                ..Default::default()
            })
            .into(),
        ..Default::default()
    }
}

fn events(writer: &Writer) -> Vec<Value> {
    std::str::from_utf8(&writer.out)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn joined<'a>(events: &'a [Value], field: impl Fn(&'a Value) -> &'a Value) -> String {
    events.iter().filter_map(|e| field(e).as_str()).collect()
}

// (reasoning, content, tool names) of an OpenAI stream fed `width` bytes at a time.
fn chat_stream(
    r: &StreamReq,
    raw: &[u8],
    width: usize,
    finish: &str,
) -> (String, String, Vec<Value>) {
    let parsed = parse_generated_for_model_id(ID, raw, true, &r.tool_orders);
    let mut writer = Writer::new(CREATED_TEST);
    let mut state = openai_stream_start(r);
    let mut seen = Vec::new();
    for chunk in raw.chunks(width) {
        seen.extend_from_slice(chunk);
        assert!(openai_sse_stream_update(
            &mut writer,
            r,
            "m",
            &mut state,
            &seen,
            false
        ));
    }
    let calls = if parsed.ok { parsed.calls } else { Vec::new() };
    assert!(openai_sse_finish_live(
        &mut writer,
        r,
        "m",
        &mut state,
        &seen,
        finish,
        2,
        5,
        &calls
    ));
    let events = events(&writer);
    assert!(events.iter().all(|e| e.get("error").is_none()));
    let names = events
        .iter()
        .flat_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array().cloned())
        .flatten()
        .map(|call| call["function"]["name"].clone())
        .filter(|name| !name.is_null())
        .collect();
    (
        joined(&events, |e| &e["choices"][0]["delta"]["reasoning_content"]),
        joined(&events, |e| &e["choices"][0]["delta"]["content"]),
        names,
    )
}

#[test]
fn reasoning_and_calls_at_byte_boundaries() {
    let raw = format!("[THINK]생각[/THINK]앞{CALLS}");
    let r = req(Api::Openai, true);
    let parsed = parse_generated_for_model_id(ID, raw.as_bytes(), true, &r.tool_orders);
    assert!(parsed.ok);
    assert_eq!(parsed.reasoning, "생각".as_bytes());
    assert_eq!(parsed.content, "앞".as_bytes());
    assert_eq!(parsed.raw_tool_text, CALLS);
    let arguments: Vec<Value> = parsed
        .calls
        .iter()
        .map(|call| serde_json::from_str(&call.arguments).unwrap())
        .collect();
    assert_eq!(
        arguments,
        [
            json!({"place":" 서울 ","days":2}),
            json!({"text":"[TOOL_CALLS]x[ARGS]{}"})
        ]
    );

    for width in [1, 2, 7, CALLS.len(), raw.len()] {
        let mut scan = SemAccum::init(true, true, false, r.chat_format, b"");
        for chunk in raw.as_bytes().chunks(width) {
            scan.feed(chunk, &[]);
        }
        assert!(!scan.thinking_inside() && scan.saw_tool_start && !scan.saw_tool_end);
        assert_eq!(
            chat_stream(&r, raw.as_bytes(), width, "tool_calls"),
            (
                "생각".into(),
                "앞".into(),
                vec![json!("lookup"), json!("note")]
            )
        );
    }
}

#[test]
fn messages_and_responses_streams() {
    check_streams(CALLS, "tool_calls", "앞", &["lookup", "note"]);
    check_streams(CUT_GROUP, "stop", &format!("앞{CUT_GROUP}"), &[]);
}

fn check_streams(group: &str, finish: &str, answer: &str, expected: &[&str]) {
    let raw = format!("[THINK]생각[/THINK]앞{group}");
    let (mes_req, res_req) = (req(Api::Anthropic, true), req(Api::Responses, true));
    let mut parsed = parse_generated_for_model_id(ID, raw.as_bytes(), true, &mes_req.tool_orders);
    ds4_server::assign_tool_ids(&mut parsed.calls, "toolu_");
    for width in [1, 5, raw.len()] {
        let mut messages = Writer::new(CREATED_TEST);
        let mut anth = anthropic_sse_start_live(&mut messages, &mes_req, "m", 2);
        let mut responses = Writer::new(CREATED_TEST);
        let mut resp = responses_stream_init(&res_req, "m", "reason", "message");
        responses_sse_created(&mut responses, &res_req, &mut resp, CREATED_TEST);
        let mut seen = Vec::new();
        for chunk in raw.as_bytes().chunks(width) {
            seen.extend_from_slice(chunk);
            assert!(anthropic_sse_stream_update(
                &mut messages,
                &mes_req,
                "m",
                &mut anth,
                &seen,
                false
            ));
            assert!(responses_sse_stream_update(
                &mut responses,
                &res_req,
                &mut resp,
                &seen,
                false
            ));
        }
        assert!(anthropic_sse_finish_live(
            &mut messages,
            &mes_req,
            "m",
            &mut anth,
            &seen,
            finish,
            None,
            5,
            &parsed.calls
        ));
        assert!(responses_sse_finish_live(
            &mut responses,
            &res_req,
            &mut resp,
            &seen,
            finish,
            2,
            5,
            0,
            CREATED_TEST,
            &parsed.calls
        ));

        let mes = events(&messages);
        assert_eq!(joined(&mes, |e| &e["delta"]["thinking"]), "생각");
        assert_eq!(joined(&mes, |e| &e["delta"]["text"]), answer);
        let names: Vec<_> = mes
            .iter()
            .filter_map(|e| e["content_block"]["name"].as_str())
            .collect();
        assert_eq!(names, expected);

        let res = events(&responses);
        let delta = |kind: &str| -> String {
            res.iter()
                .filter(|e| e["type"] == kind)
                .filter_map(|e| e["delta"].as_str())
                .collect()
        };
        assert_eq!(delta("response.reasoning_summary_text.delta"), "생각");
        assert_eq!(delta("response.output_text.delta"), answer);
        let names: Vec<_> = res
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .filter_map(|e| e["item"]["name"].as_str())
            .collect();
        assert_eq!(names, expected);
    }
}

#[test]
fn invalid_arguments_stay_in_the_answer() {
    let r = req(Api::Openai, true);
    for bad in [
        CUT_GROUP,
        "[TOOL_CALLS]lookup[ARGS]{\"place\": ",
        "[TOOL_CALLS]lookup[ARGS]{\"place\": 1} and more",
        "[TOOL_CALLS]lookup[ARGS][1]",
        "[TOOL_CALLS]missing[ARGS]{}",
    ] {
        let raw = format!("[THINK]생각[/THINK]답{bad}");
        let (parsed, finish) = parse_generated_for_response(
            r.syntax,
            raw.as_bytes(),
            true,
            true,
            true,
            r.chat_format,
            &r.tool_orders,
            "stop",
        );
        assert!(!parsed.ok && parsed.calls.is_empty(), "{bad}");
        assert_eq!(finish, "stop");
        assert_eq!(parsed.reasoning, "생각".as_bytes());
        assert_eq!(parsed.content, format!("답{bad}").as_bytes());
        for width in [1, 3, raw.len()] {
            assert_eq!(
                chat_stream(&r, raw.as_bytes(), width, "stop"),
                ("생각".into(), format!("답{bad}"), vec![]),
                "{bad}"
            );
        }
    }
}

#[test]
fn literal_markers_are_content() {
    // Ordinary tokens spell these; only the leading block is reasoning.
    let answer = "Wrap input in [INST] … [/INST], thoughts in [THINK], arguments after [ARGS].";
    for (raw, reasoning) in [
        (format!("[THINK]생각[/THINK]{answer}"), "생각"),
        (answer.to_owned(), ""),
    ] {
        for has_tools in [false, true] {
            let r = req(Api::Openai, has_tools);
            let (parsed, _) = parse_generated_for_response(
                r.syntax,
                raw.as_bytes(),
                has_tools,
                false,
                true,
                r.chat_format,
                &r.tool_orders,
                "stop",
            );
            assert!(parsed.ok);
            assert_eq!(parsed.reasoning, reasoning.as_bytes());
            assert_eq!(parsed.content, answer.as_bytes());
            for width in [1, 4, raw.len()] {
                assert_eq!(
                    chat_stream(&r, raw.as_bytes(), width, "stop"),
                    (reasoning.into(), answer.into(), vec![])
                );
            }
        }
    }
}

#[test]
fn disabled_thinking_still_splits_the_block() {
    let body =
        r#"{"reasoning_effort":"none","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let parsed = ds4_server::parse_chat_request(&ds4_server::ParseEnv::default(), body).unwrap();
    assert_eq!(parsed.think_mode, ThinkMode::None);
    let r = ds4_server::generate::stream_req_from_parsed(&parsed, ID);
    assert_eq!(
        chat_stream(&r, "[THINK]짧게[/THINK]안녕하세요.".as_bytes(), 1, "stop"),
        ("짧게".into(), "안녕하세요.".into(), vec![])
    );
}

// The token scan counts only the block that opens the generation.
#[test]
fn token_scan_follows_the_leading_block() {
    let r = req(Api::Openai, true);
    let pieces = [
        "[THINK]",
        "생각 ",
        "[THINK]",
        " 다시",
        "[/THINK]",
        "앞 ",
        "[THINK]",
        " 뒤",
        "[TOOL_CALLS]",
        "lookup",
        "[ARGS]",
        "{}",
    ];
    let mut scan = SemAccum::init(true, true, false, r.chat_format, b"[INST][THINK]?[/INST]");
    assert!(!scan.thinking_inside());
    let inside: Vec<bool> = pieces
        .iter()
        .map(|piece| {
            scan.feed(piece.as_bytes(), &[]);
            scan.thinking_inside()
        })
        .collect();
    assert_eq!(inside[..4], [true; 4]);
    assert_eq!(inside[4..], [false; 8]);
    assert_eq!(scan.reasoning_tokens, 4);
    assert!(scan.saw_tool_start);
}
