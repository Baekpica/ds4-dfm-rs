use ds4_server::generate::chat_format_for_syntax;
use ds4_server::tools::{parse_generated_for_model_id, parse_generated_for_response};
use ds4_server::{
    anthropic_sse_finish_live, anthropic_sse_start_live, anthropic_sse_stream_update,
    openai_sse_finish_live, openai_sse_stream_update, openai_stream_start, responses_sse_created,
    responses_sse_finish_live, responses_sse_stream_update, responses_stream_init,
    syntax_for_model_id, Api, SampleOverride, SamplePolicy, SemAccum, StreamReq, ThinkMode,
    ToolChoice, Writer, CREATED_TEST,
};
use serde_json::Value;

const ID: i32 = ds4_core::Variant::Intellect4 as i32;
const MESSAGE: &str = "<｜user｜><｜content｜>확인할게.</｜content｜></｜user｜>";
const CALL: &str = concat!(
    "<｜tool｜><｜name｜>lookup</｜name｜><｜content｜><｜arg｜><｜name｜>place</｜name｜>",
    "<｜content｜> 서울 </｜content｜></｜arg｜></｜content｜></｜tool｜>"
);

fn req(api: Api, has_tools: bool) -> StreamReq {
    let syntax = syntax_for_model_id(ID);
    assert_eq!(syntax as i32, ID);
    StreamReq {
        api,
        syntax,
        chat_format: chat_format_for_syntax(syntax),
        has_tools,
        think_mode: ThinkMode::Max,
        reasoning_summary_emit: true,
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

// Reasoning, a message, more reasoning, two calls and a closing message, fed
// `width` bytes at a time to all three streams.
#[test]
fn every_api_streams_interleaved_blocks() {
    let raw = format!("생각{MESSAGE} 더{CALL}{CALL}{MESSAGE}");
    let (chat, mes, res) = (
        req(Api::Openai, true),
        req(Api::Anthropic, true),
        req(Api::Responses, true),
    );
    let mut parsed = parse_generated_for_model_id(ID, raw.as_bytes(), true, &[]);
    assert!(parsed.ok && !parsed.recovered);
    assert_eq!(parsed.calls.len(), 2);
    assert_eq!(parsed.calls[0].arguments, r#"{"place":" 서울 "}"#);
    ds4_server::assign_tool_ids(&mut parsed.calls, "toolu_");

    let (thought, answer) = ("생각 더", "확인할게.확인할게.");
    for width in [1, 5, raw.len()] {
        let mut chat_out = Writer::new(CREATED_TEST);
        let mut chat_state = openai_stream_start(&chat);
        let mut mes_out = Writer::new(CREATED_TEST);
        let mut mes_state = anthropic_sse_start_live(&mut mes_out, &mes, "m", 2);
        let mut res_out = Writer::new(CREATED_TEST);
        let mut res_state = responses_stream_init(&res, "m", "reason", "message");
        responses_sse_created(&mut res_out, &res, &mut res_state, CREATED_TEST);

        let mut seen = Vec::new();
        for chunk in raw.as_bytes().chunks(width) {
            seen.extend_from_slice(chunk);
            assert!(openai_sse_stream_update(
                &mut chat_out,
                &chat,
                "m",
                &mut chat_state,
                &seen,
                false
            ));
            assert!(anthropic_sse_stream_update(
                &mut mes_out,
                &mes,
                "m",
                &mut mes_state,
                &seen,
                false
            ));
            assert!(responses_sse_stream_update(
                &mut res_out,
                &res,
                &mut res_state,
                &seen,
                false
            ));
        }
        assert!(openai_sse_finish_live(
            &mut chat_out,
            &chat,
            "m",
            &mut chat_state,
            &seen,
            "tool_calls",
            2,
            5,
            &parsed.calls
        ));
        assert!(anthropic_sse_finish_live(
            &mut mes_out,
            &mes,
            "m",
            &mut mes_state,
            &seen,
            "tool_calls",
            None,
            5,
            &parsed.calls
        ));
        assert!(responses_sse_finish_live(
            &mut res_out,
            &res,
            &mut res_state,
            &seen,
            "tool_calls",
            2,
            5,
            0,
            CREATED_TEST,
            &parsed.calls
        ));

        let chat = events(&chat_out);
        let delta = |field: &str| joined(&chat, |e| &e["choices"][0]["delta"][field]);
        assert_eq!(delta("reasoning_content"), thought);
        assert_eq!(delta("content"), answer);
        let calls: Vec<_> = chat
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array())
            .flatten()
            .filter_map(|call| call["function"]["name"].as_str())
            .collect();
        assert_eq!(calls, ["lookup", "lookup"]);

        // The blocks keep the order the model wrote them in.
        let mes = events(&mes_out);
        assert_eq!(joined(&mes, |e| &e["delta"]["thinking"]), thought);
        assert_eq!(joined(&mes, |e| &e["delta"]["text"]), answer);
        let blocks: Vec<_> = mes
            .iter()
            .filter_map(|e| e["content_block"]["type"].as_str())
            .collect();
        assert_eq!(
            blocks,
            ["thinking", "text", "thinking", "text", "tool_use", "tool_use"]
        );

        let res = events(&res_out);
        let last = &res.last().unwrap()["response"]["output"];
        assert_eq!(last[0]["summary"][0]["text"], thought);
        assert_eq!(last[1]["content"][0]["text"], answer);
        assert_eq!(last[2]["name"], "lookup");
        assert_eq!(last[3]["name"], "lookup");
    }
}

#[test]
fn a_call_cut_by_the_budget_is_not_published() {
    let r = req(Api::Openai, true);
    let cut = format!("{CALL}{}", &CALL[..CALL.len() - "</｜tool｜>".len()]);
    for (finish, calls) in [("length", 1), ("error", 1), ("stop", 2)] {
        let (parsed, out) = parse_generated_for_response(
            r.syntax,
            cut.as_bytes(),
            true,
            true,
            true,
            r.chat_format,
            &r.tool_orders,
            finish,
        );
        assert_eq!((parsed.calls.len(), out), (calls, finish));
    }
    // A stop string inside a call takes the whole call along.
    let mut scan = SemAccum::init(true, true, true, r.chat_format, b"");
    let stops = ["서울".to_string()];
    let fed = [CALL.split("서울").next().unwrap(), "서울"]
        .map(|piece| scan.feed(piece.as_bytes(), &stops).hit_stop);
    assert_eq!(fed, [false, true]);
    assert!(scan.text.is_empty() && scan.matched_stop.as_deref() == Some("서울"));

    // Without tools the reply keeps its channels and loses the calls.
    let raw = format!("r{MESSAGE}{CALL}");
    let (parsed, _) = parse_generated_for_response(
        r.syntax,
        raw.as_bytes(),
        false,
        false,
        true,
        r.chat_format,
        &[],
        "stop",
    );
    assert!(parsed.ok && parsed.calls.is_empty());
    assert_eq!(parsed.content, "확인할게.".as_bytes());
}

#[test]
fn the_token_scan_follows_the_blocks() {
    let r = req(Api::Openai, true);
    let mut scan = SemAccum::init(true, true, true, r.chat_format, b"");
    assert!(scan.thinking_inside());
    for (piece, inside) in [
        ("생각", true),
        ("<｜user｜>", false),
        ("<｜content｜>", false),
        ("답", false),
        ("</｜content｜>", false),
        ("</｜user｜>", false),
        ("또", true),
        ("<｜tool｜>", false),
        ("<｜name｜>", false),
    ] {
        scan.feed(piece.as_bytes(), &[]);
        assert_eq!(scan.thinking_inside(), inside, "{piece}");
    }
    assert!(scan.saw_tool_start && !scan.saw_tool_end);
    // Reasoning counts the tag that ends it, as `</think>` does elsewhere.
    assert_eq!(scan.reasoning_tokens, 4);
    scan.feed("</｜tool｜>".as_bytes(), &[]);
    assert!(scan.saw_tool_end && !scan.thinking_inside());

    // Without tools a call ends the reply before its tag.
    let mut scan = SemAccum::init(true, false, true, r.chat_format, b"");
    scan.feed("생각".as_bytes(), &[]);
    assert!(scan.feed("<｜tool｜>".as_bytes(), &[]).hit_stop);
    assert_eq!(scan.text, "생각".as_bytes());
}

// A block is opaque: a tag its text quotes opens and closes nothing.
#[test]
fn a_quoted_tag_is_text() {
    let r = req(Api::Openai, true);
    let quoted = "<｜user｜><｜content｜><｜tool｜>과 </｜tool｜> 태그</｜content｜></｜user｜>";
    let policy = SamplePolicy {
        tool_choice: ToolChoice::Required,
        required_tool_prefix: &[128_006, 128_008],
    };
    for has_tools in [false, true] {
        for width in [1, 7, quoted.len()] {
            let mut scan = SemAccum::init(true, has_tools, true, r.chat_format, b"");
            for piece in quoted.as_bytes().chunks(width) {
                assert_eq!(scan.sampling_override(&policy), SampleOverride::None);
                let fed = scan.feed(piece, &[]);
                assert!(!fed.hit_stop && !fed.entered_tool_block);
            }
            assert!(!scan.saw_tool_start && !scan.saw_tool_end && !scan.thinking_inside());
            assert_eq!(scan.text, quoted.as_bytes());
            let due = scan.sampling_override(&policy);
            assert_eq!(due == SampleOverride::Token(128_006), has_tools);
        }
    }
    let parsed = parse_generated_for_model_id(ID, quoted.as_bytes(), true, &[]);
    assert_eq!(parsed.content, "<｜tool｜>과 </｜tool｜> 태그".as_bytes());
    assert!(parsed.calls.is_empty());
}

#[test]
fn a_required_call_follows_the_message() {
    let r = req(Api::Openai, true);
    let policy = SamplePolicy {
        tool_choice: ToolChoice::Required,
        required_tool_prefix: &[128_006, 128_008],
    };
    let mut scan = SemAccum::init(true, true, true, r.chat_format, b"");
    for piece in [
        "생각",
        "<｜user｜>",
        "<｜content｜>",
        "답",
        "</｜content｜>",
    ] {
        assert_eq!(scan.sampling_override(&policy), SampleOverride::None);
        scan.feed(piece.as_bytes(), &[]);
    }
    assert_eq!(scan.sampling_override(&policy), SampleOverride::None);
    scan.feed("</｜user｜>".as_bytes(), &[]);
    for (token, piece) in [(128_006, "<｜tool｜>"), (128_008, "<｜name｜>")] {
        assert_eq!(
            scan.sampling_override(&policy),
            SampleOverride::Token(token)
        );
        scan.feed(piece.as_bytes(), &[]);
    }
    assert_eq!(scan.sampling_override(&policy), SampleOverride::None);

    // The model opened its own call: nothing is forced into it.
    let mut scan = SemAccum::init(true, true, true, r.chat_format, b"");
    for piece in ["생각", "<｜tool｜>", "<｜name｜>"] {
        scan.feed(piece.as_bytes(), &[]);
        assert_eq!(scan.sampling_override(&policy), SampleOverride::None);
    }
}

#[test]
fn disabled_thinking_still_splits_the_reply() {
    let body = r#"{"reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]}"#;
    let parsed = ds4_server::parse_chat_request(&ds4_server::ParseEnv::default(), body).unwrap();
    assert_eq!(parsed.think_mode, ThinkMode::None);
    let r = ds4_server::generate::stream_req_from_parsed(&parsed, ID);
    let raw = format!("짧게{MESSAGE}");
    let mut writer = Writer::new(CREATED_TEST);
    let mut state = openai_stream_start(&r);
    assert!(openai_sse_stream_update(
        &mut writer,
        &r,
        "m",
        &mut state,
        raw.as_bytes(),
        true
    ));
    let events = events(&writer);
    let delta = |field: &str| joined(&events, |e| &e["choices"][0]["delta"][field]);
    assert_eq!(delta("content"), "확인할게.");
    assert_eq!(delta("reasoning_content"), "짧게");
}
