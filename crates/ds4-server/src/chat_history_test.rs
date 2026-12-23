use super::*;
use crate::parse::{
    ImageMime, ParseEnv, RequestAudio, RequestImage, RequestVideo, ToolCall, ToolChoice,
};
use crate::tools::ParsedGenerated;
use crate::{parse_anthropic_request, parse_responses_request};
use std::sync::Arc;

const CALL_ID: &str = "call_saved";
const FOREIGN_ID: &str = "call_foreign";

fn env() -> ParseEnv {
    ParseEnv {
        default_model: "inkling-small-mq85gb".into(),
        default_effort: ThinkMode::High,
        live_ids: vec![CALL_ID.into(), FOREIGN_ID.into()],
        ..ParseEnv::default()
    }
}

fn original(api: Api) -> ParsedRequest {
    match api {
        Api::Responses => parse_responses_request(
            &env(),
            r#"{
                "instructions":"원래 시스템",
                "input":[
                    {"role":"user","content":"이전 질문"},
                    {"role":"assistant","content":"이전 답"},
                    {"role":"user","content":"서울을 찾아 줘."}
                ],
                "tools":[{"type":"function","name":"lookup","description":"장소 검색",
                    "parameters":{"type":"object","properties":{"city":{"type":"string"},"nested":{"type":"object"}},"required":["city"]}
                }]
            }"#,
        )
        .unwrap(),
        Api::Anthropic => parse_anthropic_request(
            &env(),
            r#"{
                "system":"원래 시스템",
                "messages":[
                    {"role":"user","content":"이전 질문"},
                    {"role":"assistant","content":"이전 답"},
                    {"role":"user","content":"서울을 찾아 줘."}
                ],
                "tools":[{"name":"lookup","description":"장소 검색",
                    "input_schema":{"type":"object","properties":{"city":{"type":"string"},"nested":{"type":"object"}},"required":["city"]}
                }]
            }"#,
        )
        .unwrap(),
        _ => panic!("unsupported fixture API"),
    }
}

fn generated() -> ParsedGenerated {
    ParsedGenerated {
        content: "확인하겠습니다.".as_bytes().to_vec(),
        reasoning: "검증 후 호출한다.".as_bytes().to_vec(),
        calls: vec![ToolCall {
            id: CALL_ID.into(),
            name: "lookup".into(),
            arguments: r#"{"city":"서울","nested":{"z":2,"a":true}}"#.into(),
        }],
        raw_dsml: String::new(),
        raw_tool_text: String::new(),
        ok: true,
        recovered: false,
    }
}

fn saved_messages() -> Vec<Value> {
    vec![
        json!({"role":"system","content":"원래 시스템"}),
        json!({"role":"user","content":"이전 질문"}),
        json!({"role":"assistant","content":"이전 답"}),
        json!({"role":"user","content":"서울을 찾아 줘."}),
        json!({"role":"assistant","content":"확인하겠습니다.","reasoning_content":"검증 후 호출한다.",
            "tool_calls":[{"id":"call_saved","type":"function","function":{"name":"lookup",
                "arguments":{"city":"서울","nested":{"z":2,"a":true}}
            }}]
        }),
    ]
}

fn response_tail() -> ParsedRequest {
    parse_responses_request(
        &env(),
        r#"{"input":[{"type":"function_call_output","call_id":"call_saved","output":"서울: 맑음"}]}"#,
    )
    .unwrap()
}

fn anthropic_tail() -> ParsedRequest {
    parse_anthropic_request(
        &env(),
        r#"{"messages":[{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"call_saved","content":"서울: 맑음"}
        ]}]}"#,
    )
    .unwrap()
}

#[test]
fn response_tail_rebuild() {
    let captured = original(Api::Responses);
    let schemas = captured.tool_schemas.clone();
    let orders = format!("{:?}", captured.tool_orders);
    let history = History::capture(captured, &generated());
    let mut next = response_tail();

    assert!(history.matches(&next));
    assert!(history.restore(&mut next).unwrap());

    let mut expected = saved_messages();
    expected.push(json!({"role":"tool","tool_call_id":"call_saved","content":"서울: 맑음"}));
    assert_eq!(messages(&next).unwrap(), expected);
    assert_eq!(next.tool_schemas, schemas);
    assert_eq!(format!("{:?}", next.tool_orders), orders);
    assert!(next.has_tools);
}

#[test]
fn anthropic_tail_rebuild() {
    let captured = original(Api::Anthropic);
    let schemas = captured.tool_schemas.clone();
    let history = History::capture(captured, &generated());
    let mut next = anthropic_tail();

    assert!(history.matches(&next));
    assert!(history.restore(&mut next).unwrap());

    let mut expected = saved_messages();
    expected.push(json!({"role":"tool","tool_call_id":"call_saved","content":"서울: 맑음"}));
    assert_eq!(messages(&next).unwrap(), expected);
    assert_eq!(next.tool_schemas, schemas);
}

#[test]
fn reject_foreign_live_ids() {
    let history = History::capture(original(Api::Responses), &generated());
    let mut next = parse_responses_request(
        &env(),
        r#"{"input":[
            {"type":"function_call_output","call_id":"call_saved","output":"ours"},
            {"type":"function_call_output","call_id":"call_foreign","output":"unrelated"}
        ]}"#,
    )
    .unwrap();
    let before = format!("{next:?}");

    assert!(!history.matches(&next));
    assert!(history.restore(&mut next).is_err());
    assert_eq!(format!("{next:?}"), before);
}

#[test]
fn retain_caller_history() {
    let history = History::capture(original(Api::Responses), &generated());
    let mut next = parse_responses_request(
        &env(),
        r#"{
            "instructions":"수정한 시스템",
            "input":[
                {"role":"user","content":"수정한 질문"},
                {"role":"assistant","content":"수정한 답"},
                {"type":"function_call","call_id":"call_saved","name":"lookup",
                 "arguments":{"city":"서울","nested":{"z":2,"a":true}}},
                {"type":"function_call_output","call_id":"call_saved","output":"새 결과"}
            ],
            "tools":[{"type":"function","name":"new_tool","description":"새 도구",
                "parameters":{"type":"object","properties":{}}}]
        }"#,
    )
    .unwrap();
    let schemas = next.tool_schemas.clone();
    let orders = format!("{:?}", next.tool_orders);

    assert!(history.matches(&next));
    history.restore(&mut next).unwrap();

    assert_eq!(
        messages(&next).unwrap(),
        vec![
            json!({"role":"system","content":"수정한 시스템"}),
            json!({"role":"user","content":"수정한 질문"}),
            json!({"role":"assistant","content":"수정한 답","reasoning_content":"검증 후 호출한다.",
                "tool_calls":[{"id":"call_saved","type":"function","function":{"name":"lookup",
                    "arguments":{"city":"서울","nested":{"z":2,"a":true}}
                }}]
            }),
            json!({"role":"tool","tool_call_id":"call_saved","content":"새 결과"}),
        ]
    );
    assert_eq!(next.tool_schemas, schemas);
    assert_eq!(format!("{:?}", next.tool_orders), orders);
}

#[test]
fn override_system_and_tools() {
    let history = History::capture(original(Api::Anthropic), &generated());
    let mut next = parse_anthropic_request(
        &env(),
        r#"{
            "system":"새 시스템",
            "tool_choice":{"type":"none"},
            "messages":[{"role":"user","content":[
                {"type":"tool_result","tool_use_id":"call_saved","content":"서울: 맑음"}
            ]}]
        }"#,
    )
    .unwrap();

    assert!(history.restore(&mut next).unwrap());

    let mut expected = saved_messages();
    expected[0] = json!({"role":"system","content":"새 시스템"});
    expected.push(json!({"role":"tool","tool_call_id":"call_saved","content":"서울: 맑음"}));
    assert_eq!(messages(&next).unwrap(), expected);
    assert_eq!(next.tool_choice, ToolChoice::None);
    assert!(next.tool_schemas.is_empty());
    assert!(next.tool_orders.is_empty());
    assert!(!next.has_tools);
}

fn image(data: &[u8]) -> RequestImage {
    RequestImage {
        mime: ImageMime::Png,
        data: Arc::from(data),
    }
}

fn audio(data: &[u8]) -> RequestAudio {
    RequestAudio {
        data: Arc::from(data),
    }
}

fn video(data: &[u8]) -> RequestVideo {
    RequestVideo {
        data: Arc::from(data),
    }
}

#[test]
fn prepend_media_indices() {
    let mut captured = original(Api::Anthropic);
    captured.images = vec![image(b"old-image-a"), image(b"old-image-b")];
    captured.audios = vec![audio(b"old-audio")];
    captured.videos = vec![video(b"old-video")];
    let old_parts = vec![
        ChatPart::Image(1),
        ChatPart::Audio(0),
        ChatPart::Image(0),
        ChatPart::Video(0),
    ];
    captured
        .messages
        .iter_mut()
        .find(|m| m.content == "서울을 찾아 줘.")
        .unwrap()
        .parts = old_parts.clone();
    let history = History::capture(captured, &generated());
    let mut next = anthropic_tail();
    next.images = vec![image(b"new-image-a"), image(b"new-image-b")];
    next.audios = vec![audio(b"new-audio")];
    next.videos = vec![video(b"new-video")];
    next.messages[0].parts.extend([
        ChatPart::Text("새 미디어".into()),
        ChatPart::Image(0),
        ChatPart::Audio(0),
        ChatPart::Image(1),
        ChatPart::Video(0),
    ]);

    assert!(history.restore(&mut next).unwrap());

    assert_eq!(
        next.images,
        vec![
            image(b"old-image-a"),
            image(b"old-image-b"),
            image(b"new-image-a"),
            image(b"new-image-b")
        ]
    );
    assert_eq!(next.audios, vec![audio(b"old-audio"), audio(b"new-audio")]);
    assert_eq!(next.videos, vec![video(b"old-video"), video(b"new-video")]);
    let old = next
        .messages
        .iter()
        .find(|m| m.content == "서울을 찾아 줘.")
        .unwrap();
    assert_eq!(old.parts, old_parts);
    let new = next
        .messages
        .iter()
        .find(|m| m.tool_call_id == CALL_ID)
        .unwrap();
    assert_eq!(
        new.parts,
        vec![
            ChatPart::ToolResult {
                id: CALL_ID.into(),
                content: "서울: 맑음".into()
            },
            ChatPart::Text("새 미디어".into()),
            ChatPart::Image(2),
            ChatPart::Audio(1),
            ChatPart::Image(3),
            ChatPart::Video(1),
        ]
    );
}

#[test]
fn leave_ordinary_request() {
    let history = History::capture(original(Api::Responses), &generated());
    let mut next = parse_responses_request(&env(), r#"{"input":"완전히 새로운 질문"}"#).unwrap();
    let before = format!("{next:?}");

    assert!(next.live_call_ids.is_empty());
    assert!(!history.matches(&next));
    assert!(!history.restore(&mut next).unwrap());
    assert_eq!(format!("{next:?}"), before);
}

// One tool round trip in each API's history shape renders the reference prompt.
#[test]
fn nemochonk_history_all_apis() {
    const SYSTEM: &str = "Use the tools when they help.";
    const THOUGHT: &str = "I need the current weather; call get_weather for Busan in Celsius.";
    const RESULT: &str = r#"{"city": "Busan", "temp_c": 7.5, "sky": "clear"}"#;
    const ANSWER: &str = "부산은 지금 맑고 7.5도입니다.";
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("../../../tests/fixtures/nemochonk/chat.json")).unwrap();
    let reference = cases
        .iter()
        .find(|c| c["case"] == "tool_roundtrip")
        .unwrap();
    let functions: Vec<&Value> = reference["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| &tool["function"])
        .collect();
    let tools = |schema: &str, kind: Option<&str>| -> Vec<Value> {
        functions
            .iter()
            .map(|f| {
                let mut tool = json!({"name":f["name"], "description":f["description"]});
                tool[schema] = f["parameters"].clone();
                if let Some(kind) = kind {
                    tool["type"] = kind.into();
                }
                tool
            })
            .collect()
    };
    let env = ParseEnv {
        default_effort: ThinkMode::High,
        ..ParseEnv::default()
    };

    let chat = json!({"tools":reference["tools"], "messages":[
        {"role":"system","content":SYSTEM},
        {"role":"user","content":"부산 지금 몇 도야?"},
        {"role":"assistant","content":"","reasoning_content":THOUGHT,"tool_calls":[
            {"id":"000000000","type":"function","function":
                {"name":"get_weather","arguments":r#"{"city":"Busan","unit":"c"}"#}}]},
        {"role":"tool","tool_call_id":"000000000","content":RESULT},
        {"role":"assistant","content":ANSWER},
        {"role":"user","content":"고마워!"}
    ]});
    let messages = json!({"system":SYSTEM, "tools":tools("input_schema", None), "messages":[
        {"role":"user","content":"부산 지금 몇 도야?"},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":THOUGHT},
            {"type":"tool_use","id":"000000000","name":"get_weather",
             "input":{"city":"Busan","unit":"c"}}]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"000000000","content":RESULT}]},
        {"role":"assistant","content":ANSWER},
        {"role":"user","content":"고마워!"}
    ]});
    let responses = json!({"instructions":SYSTEM, "tools":tools("parameters", Some("function")),
        "input":[
            {"role":"user","content":"부산 지금 몇 도야?"},
            {"type":"reasoning","summary":[{"type":"summary_text","text":THOUGHT}]},
            {"type":"function_call","call_id":"000000000","name":"get_weather",
             "arguments":r#"{"city":"Busan","unit":"c"}"#},
            {"type":"function_call_output","call_id":"000000000","output":RESULT},
            {"role":"assistant","content":ANSWER},
            {"role":"user","content":"고마워!"}
    ]});

    let want = reference["text"]
        .as_str()
        .unwrap()
        .strip_suffix("천만에요.</s>")
        .unwrap();
    for parsed in [
        crate::parse_chat_request(&env, &chat.to_string()),
        parse_anthropic_request(&env, &messages.to_string()),
        parse_responses_request(&env, &responses.to_string()),
    ] {
        let parsed = parsed.unwrap();
        assert_eq!(nemo_prompt(&parsed).unwrap().text, want, "{:?}", parsed.api);
    }
}

// A bank goes on in the split the model sampled ("ab" as two tokens) where the
// prompt has one, but never where a tag was spelled in ordinary tokens.
#[test]
fn intellect4_continues_a_sampled_split() {
    const RETURN: i32 = 128_016;
    const TAG: &str = "<｜return｜>";
    let spell = |token: i32| match token {
        RETURN => TAG.as_bytes().to_vec(),
        256 => b"ab".to_vec(),
        byte => vec![byte as u8],
    };
    let encode = |text: &[u8]| {
        let mut ids: Vec<i32> = Vec::new();
        for &byte in text {
            match (ids.last(), byte) {
                (Some(&97), b'b') => *ids.last_mut().unwrap() = 256,
                _ => ids.push(byte.into()),
            }
        }
        ids
    };
    let go = |held: &[i32], text: &str, prompt: &[i32]| {
        crate::chat_input::continued(
            ds4_core::Variant::Intellect4 as i32,
            held,
            text.as_bytes(),
            prompt,
            spell,
            encode,
        )
    };

    let text = format!("ab{TAG}cab");
    let prompt = [256, RETURN, 99, 256];
    assert_eq!(go(&[256, RETURN], &text, &prompt), Some(prompt.to_vec()));
    let sampled = go(&[97, 98, RETURN], &text, &prompt).unwrap();
    assert_eq!(sampled, [97, 98, RETURN, 99, 256]);

    let spelled: Vec<i32> = TAG.bytes().map(i32::from).collect();
    assert_eq!(go(&spelled, &format!("{TAG}c"), &[RETURN, 99]), None);
    assert_eq!(go(&[98], &text, &prompt), None);
    assert_eq!(go(&prompt, &text, &prompt), None);
}

// A call with empty arguments stays, so its result finds the tool; reasoning
// between a call and its output keeps the call.
#[test]
fn intellect4_results_find_their_calls() {
    let env = ParseEnv::default();
    let chat = json!({"messages":[
        {"role":"user","content":"x"},
        {"role":"assistant","tool_calls":[
            {"id":"a","type":"function","function":{"name":"list","arguments":""}},
            {"id":"b","type":"function","function":{"name":"read","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"a","content":"one"},
        {"role":"tool","tool_call_id":"b","content":"two"}
    ]});
    let responses = json!({"input":[
        {"role":"user","content":"x"},
        {"type":"reasoning","summary":[{"type":"summary_text","text":"r1"}]},
        {"role":"assistant","content":"say"},
        {"type":"reasoning","summary":[{"type":"summary_text","text":"r2"}]},
        {"type":"function_call","call_id":"a","name":"list","arguments":"{}"},
        {"type":"function_call_output","call_id":"a","output":"one"}
    ]});
    for (parsed, names) in [
        (
            crate::parse_chat_request(&env, &chat.to_string()),
            ["list", "read"].as_slice(),
        ),
        (
            parse_responses_request(&env, &responses.to_string()),
            &["list"],
        ),
    ] {
        let text = intellect4_prompt(&parsed.unwrap()).unwrap().text;
        let results = text.rsplit("<｜return｜>").next().unwrap();
        let found: Vec<_> = results
            .split("<｜tool｜><｜name｜>")
            .skip(1)
            .map(|tool| tool.split("</｜name｜>").next().unwrap())
            .collect();
        assert_eq!(found, names, "{text}");
    }
}

// Parallel calls whose results return out of order, in each API's shape,
// render the reference prompt.
#[test]
fn intellect4_history_all_apis() {
    const THOUGHT: &str = "Two calls.\n";
    const SAID: &str = "확인할게요.";
    const ASK: &str = "서울과 부산 날씨는?";
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("../../../tests/fixtures/intellect4/chat.json")).unwrap();
    let reference = cases
        .iter()
        .find(|c| c["case"] == "tool-round-trip")
        .unwrap();
    let functions: Vec<&Value> = reference["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| &tool["function"])
        .collect();
    let calls: Vec<&Value> = reference["messages"][1]["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|call| &call["function"])
        .collect();
    let env = ParseEnv {
        default_effort: ThinkMode::Max,
        ..ParseEnv::default()
    };

    let chat = json!({"tools":reference["tools"],
        "messages":reference["messages"].as_array().unwrap()[..5]});
    let tools: Vec<Value> = functions
        .iter()
        .map(|f| {
            let mut tool = json!({"name":f["name"], "input_schema":f["parameters"]});
            if f["description"].is_string() {
                tool["description"] = f["description"].clone();
            }
            tool
        })
        .collect();
    let messages = json!({"tools":tools, "messages":[
        {"role":"user","content":ASK},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":THOUGHT},
            {"type":"text","text":SAID},
            {"type":"tool_use","id":"c1","name":"get_weather","input":calls[0]["arguments"]},
            {"type":"tool_use","id":"c2","name":"bash","input":calls[1]["arguments"]}]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"c2","content":"a\tb"},
            {"type":"tool_result","tool_use_id":"c1","content":"12°C"},
            {"type":"text","text":"Thanks"}]}
    ]});
    let tools: Vec<Value> = functions
        .iter()
        .map(|f| {
            let mut tool = (*f).clone();
            tool["type"] = "function".into();
            tool
        })
        .collect();
    let responses = json!({"tools":tools, "input":[
        {"role":"user","content":ASK},
        {"type":"reasoning","summary":[{"type":"summary_text","text":THOUGHT}]},
        {"role":"assistant","content":SAID},
        {"type":"function_call","call_id":"c1","name":"get_weather",
         "arguments":calls[0]["arguments"].to_string()},
        {"type":"function_call","call_id":"c2","name":"bash",
         "arguments":calls[1]["arguments"].to_string()},
        {"type":"function_call_output","call_id":"c2","output":"a\tb"},
        {"type":"function_call_output","call_id":"c1","output":"12°C"},
        {"role":"user","content":"Thanks"}
    ]});

    let want = reference["text"].as_str().unwrap();
    let want = &want[..want.find("Nothing to say.").unwrap()];
    let loose = want.replace(", \"strict\": true", "");
    for (parsed, want) in [
        (crate::parse_chat_request(&env, &chat.to_string()), want),
        (parse_anthropic_request(&env, &messages.to_string()), &loose),
        (parse_responses_request(&env, &responses.to_string()), want),
    ] {
        let parsed = parsed.unwrap();
        assert_eq!(
            intellect4_prompt(&parsed).unwrap().text,
            want,
            "{:?}",
            parsed.api
        );
    }
}
