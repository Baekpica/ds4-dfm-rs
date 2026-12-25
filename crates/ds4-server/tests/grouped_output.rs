use ds4_server::generate::chat_format_for_syntax;
use ds4_server::tools::parse_generated_for_model_id;
use ds4_server::{
    anthropic_sse_finish_live, anthropic_sse_start_live, anthropic_sse_stream_update,
    openai_sse_finish_live, openai_sse_stream_update, openai_stream_start, responses_sse_created,
    responses_sse_finish_live, responses_sse_stream_update, responses_stream_init,
    syntax_for_model_id, Api, SemAccum, StreamReq, ThinkMode, ToolSchemaOrder, Writer,
    CREATED_TEST,
};
use serde_json::{json, Value};

const HY4_GROUP: &str = concat!(
    "<tool_calls:opensource><tool_call:opensource>lookup",
    "<arg_key:opensource>place</arg_key:opensource><arg_value:opensource> 서울 </arg_value:opensource>",
    "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>2</arg_value:opensource>",
    "</tool_call:opensource><tool_call:opensource>ping</tool_call:opensource></tool_calls:opensource>");
const XING_CALLS: &str = concat!(
    "<tool_call>lookup<param_key>place</param_key><param_value> 서울 </param_value>",
    "<param_key>days</param_key><param_value>2</param_value></tool_call>",
    "<tool_call>ping</tool_call>"
);
const ERNIE_GROUP: &str = concat!(
    "<ernie:tool_call><invoke name=\"lookup\"><parameter name=\"place\"> 서울 </parameter>",
    "<parameter name=\"days\">2</parameter></invoke><invoke name=\"ping\"></invoke></ernie:tool_call>"
);
fn orders() -> Vec<ToolSchemaOrder> {
    vec![
        ToolSchemaOrder {
            name: "lookup".into(),
            prop: vec!["place".into(), "days".into()],
            prop_type: vec!["string".into(), "integer".into()],
            ..Default::default()
        },
        ToolSchemaOrder {
            name: "ping".into(),
            ..Default::default()
        },
    ]
}

fn events(writer: &Writer) -> impl Iterator<Item = Value> + '_ {
    std::str::from_utf8(&writer.out)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
}

#[test]
fn xing41_streams_reasoning_and_calls() {
    check_chat(28, "think", XING_CALLS, "뒤", "앞뒤");
    check_other_streams(28, "</think>", XING_CALLS, "뒤", "앞뒤");
}

#[test]
fn xing41_keeps_literal_close_in_value() {
    let raw = b"<tool_call>lookup<param_key>place</param_key><param_value></tool_call></param_value></tool_call>";
    let parsed = parse_generated_for_model_id(28, raw, false, &orders());
    assert!(parsed.ok && parsed.content.is_empty());
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.calls[0].arguments).unwrap(),
        json!({"place":"</tool_call>"})
    );
}

#[test]
fn xing41_preserves_incomplete_call() {
    let raw = b"thought</think>text<tool_call>lookup<param_key>days</param_key>";
    let parsed = parse_generated_for_model_id(28, raw, true, &orders());
    assert!(!parsed.ok && parsed.calls.is_empty());
    assert_eq!(parsed.reasoning, b"thought");
    assert_eq!(parsed.content, &raw[b"thought</think>".len()..]);
}

#[test]
fn reasoning_and_parallel_calls_at_byte_boundaries() {
    check_chat(25, "think:opensource", HY4_GROUP, "뒤", "앞뒤");
    // 33, Hy4.1-flash, keeps Hy4-flash's tokenizer and output protocol.
    assert!(syntax_for_model_id(33) == syntax_for_model_id(25));
}

#[test]
fn ernie_reasoning_and_parallel_calls_at_byte_boundaries() {
    check_chat(27, "ernie:think", ERNIE_GROUP, " \n", "앞");
}

fn check_chat(id: i32, think: &str, group: &str, suffix: &str, answer: &str) {
    let raw = format!("생각</{think}>앞{group}{suffix}");
    let syntax = syntax_for_model_id(id);
    assert_eq!(syntax as i32, id);
    let r = StreamReq {
        syntax,
        chat_format: chat_format_for_syntax(syntax),
        has_tools: true,
        think_mode: ThinkMode::High,
        tool_orders: orders(),
        ..Default::default()
    };
    let mut parsed = parse_generated_for_model_id(id, raw.as_bytes(), true, &r.tool_orders);
    ds4_server::assign_tool_ids(&mut parsed.calls, "call_");
    assert!(parsed.ok);
    assert_eq!(parsed.reasoning, "생각".as_bytes());
    assert_eq!(parsed.content, answer.as_bytes());
    assert_eq!(parsed.raw_tool_text, group);
    assert_eq!(parsed.calls.len(), 2);
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.calls[0].arguments).unwrap(),
        json!({"place":" 서울 ","days":2})
    );
    for width in [1, 2, 7, group.len(), raw.len()] {
        let mut writer = Writer::new(CREATED_TEST);
        let mut state = openai_stream_start(&r);
        let mut scan = SemAccum::init(
            true,
            true,
            true,
            r.chat_format,
            format!("<{think}>").as_bytes(),
        );
        let mut current = Vec::new();
        for chunk in raw.as_bytes().chunks(width) {
            current.extend_from_slice(chunk);
            scan.feed(chunk, &[]);
            assert!(openai_sse_stream_update(
                &mut writer,
                &r,
                "model",
                &mut state,
                &current,
                false
            ));
        }
        assert!(openai_sse_finish_live(
            &mut writer,
            &r,
            "model",
            &mut state,
            &current,
            "tool_calls",
            2,
            5,
            &parsed.calls
        ));
        let mut reasoning = String::new();
        let mut text = String::new();
        let mut names = Vec::new();
        assert!(!scan.thinking_inside() && scan.saw_tool_start && scan.saw_tool_end);
        for event in events(&writer) {
            let delta = &event["choices"][0]["delta"];
            text.push_str(delta["content"].as_str().unwrap_or(""));
            reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or(""));
            if let Some(calls) = delta["tool_calls"].as_array() {
                for call in calls {
                    if let Some(name) = call["function"]["name"].as_str() {
                        if id == 27 {
                            assert_eq!(call["id"], parsed.calls[names.len()].id);
                        }
                        names.push(name.to_owned());
                    }
                }
            }
        }
        assert_eq!((reasoning.as_str(), text.as_str()), ("생각", answer));
        assert_eq!(names, ["lookup", "ping"]);
    }
}

#[test]
fn messages_and_responses_keep_grouped_calls_out_of_text() {
    for id in [25, 33] {
        check_other_streams(id, "</think:opensource>", HY4_GROUP, "뒤", "앞뒤");
    }
}

#[test]
fn ernie_messages_and_responses_keep_grouped_calls_out_of_text() {
    check_other_streams(27, "</ernie:think>", ERNIE_GROUP, " \n", "앞");
}

fn check_other_streams(id: i32, end: &str, group: &str, suffix: &str, answer: &str) {
    let raw = format!("생각{end}앞{group}{suffix}");
    let syntax = syntax_for_model_id(id);
    let messages_req = StreamReq {
        api: Api::Anthropic,
        syntax,
        chat_format: chat_format_for_syntax(syntax),
        has_tools: true,
        think_mode: ThinkMode::High,
        tool_orders: orders(),
        ..Default::default()
    };
    let responses_req = StreamReq {
        api: Api::Responses,
        reasoning_summary_emit: true,
        ..messages_req.clone()
    };
    let mut parsed =
        parse_generated_for_model_id(id, raw.as_bytes(), true, &messages_req.tool_orders);
    ds4_server::assign_tool_ids(&mut parsed.calls, "toolu_");
    for width in [1, raw.len()] {
        let mut messages = Writer::new(CREATED_TEST);
        let mut anth = anthropic_sse_start_live(&mut messages, &messages_req, "model", 2);
        let mut responses = Writer::new(CREATED_TEST);
        let mut resp = responses_stream_init(&responses_req, "model", "reason", "message");
        responses_sse_created(&mut responses, &responses_req, &mut resp, CREATED_TEST);
        let mut buf = Vec::new();
        for piece in raw.as_bytes().chunks(width) {
            buf.extend_from_slice(piece);
            assert!(anthropic_sse_stream_update(
                &mut messages,
                &messages_req,
                "model",
                &mut anth,
                &buf,
                false
            ));
            assert!(responses_sse_stream_update(
                &mut responses,
                &responses_req,
                &mut resp,
                &buf,
                false
            ));
        }
        assert!(anthropic_sse_finish_live(
            &mut messages,
            &messages_req,
            "model",
            &mut anth,
            &buf,
            "tool_calls",
            None,
            5,
            &parsed.calls
        ));
        assert!(responses_sse_finish_live(
            &mut responses,
            &responses_req,
            &mut resp,
            &buf,
            "tool_calls",
            2,
            5,
            0,
            CREATED_TEST,
            &parsed.calls
        ));
        let mes: Vec<_> = events(&messages).collect();
        let res: Vec<_> = events(&responses).collect();
        let text: String = mes
            .iter()
            .filter_map(|e| e["delta"]["text"].as_str())
            .collect();
        let thinking: String = mes
            .iter()
            .filter_map(|e| e["delta"]["thinking"].as_str())
            .collect();
        assert_eq!((thinking.as_str(), text.as_str()), ("생각", answer));
        let text: String = res
            .iter()
            .filter(|e| e["type"] == "response.output_text.delta")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        let thinking: String = res
            .iter()
            .filter(|e| e["type"] == "response.reasoning_summary_text.delta")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        assert_eq!((thinking.as_str(), text.as_str()), ("생각", answer));
        if id == 27 {
            let streamed: Vec<_> = mes
                .iter()
                .filter(|e| e["content_block"]["type"] == "tool_use")
                .map(|e| e["content_block"]["id"].as_str().unwrap())
                .collect();
            assert_eq!(
                streamed,
                parsed
                    .calls
                    .iter()
                    .map(|c| c.id.as_str())
                    .collect::<Vec<_>>()
            );
        }
        let names: Vec<_> = mes
            .iter()
            .filter_map(|e| e["content_block"]["name"].as_str())
            .collect();
        assert_eq!(names, ["lookup", "ping"]);
        let names: Vec<_> = res
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .filter_map(|e| e["item"]["name"].as_str())
            .collect();
        assert_eq!(names, ["lookup", "ping"]);
    }
}
#[test]
fn incomplete_group_stays_in_answer_channel() {
    let raw = "비밀</think:opensource>답<tool_calls:opensource><tool_call:opensource>lookup";
    let parsed = parse_generated_for_model_id(25, raw.as_bytes(), true, &orders());
    assert!(!parsed.ok);
    assert!(parsed.calls.is_empty());
    assert_eq!(parsed.reasoning, "비밀".as_bytes());
}

#[test]
fn ernie_retains_malformed_call_and_suffix_in_the_answer() {
    for raw in [
        format!("답{ERNIE_GROUP}unexpected"),
        "답<ernie:tool_call><invoke".into(),
    ] {
        let parsed = parse_generated_for_model_id(27, raw.as_bytes(), false, &orders());
        assert!(!parsed.ok);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.content, raw.as_bytes());
        let syntax = syntax_for_model_id(27);
        let r = StreamReq {
            syntax,
            chat_format: chat_format_for_syntax(syntax),
            has_tools: true,
            think_mode: ThinkMode::None,
            tool_orders: orders(),
            ..Default::default()
        };
        let mut writer = Writer::new(CREATED_TEST);
        let mut state = openai_stream_start(&r);
        for i in 1..=raw.len() {
            assert!(openai_sse_stream_update(
                &mut writer,
                &r,
                "ernie",
                &mut state,
                &raw.as_bytes()[..i],
                false
            ));
        }
        assert!(openai_sse_stream_update(
            &mut writer,
            &r,
            "ernie",
            &mut state,
            raw.as_bytes(),
            true
        ));
        let mut content = String::new();
        for event in events(&writer) {
            let delta = &event["choices"][0]["delta"];
            assert!(delta.get("tool_calls").is_none());
            content.push_str(delta["content"].as_str().unwrap_or(""));
        }
        assert_eq!(content, raw);
    }
}
