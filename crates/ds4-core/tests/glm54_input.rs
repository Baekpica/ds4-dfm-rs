//! Input parity with the pinned tokenizer.json and chat_template.jinja.
//! DS4_GLM54_MODEL is the release directory; only its body part is opened.
use ds4_core::chat_template::{ChatOptions, Template};
use ds4_core::{ChatThinkMode, ModelFamily, Variant, Vocab};
use serde_json::Value;
use std::path::PathBuf;

#[test]
#[ignore = "requires DS4_GLM54_MODEL"]
fn pinned_input_vectors() {
    let root = PathBuf::from(std::env::var_os("DS4_GLM54_MODEL").expect("release directory"));
    let fixture: Value = serde_json::from_str(include_str!("fixtures/glm54/input.json")).unwrap();
    let vocab = Vocab::load_path(&root, ModelFamily::Glm54Vq).unwrap();
    let template = Template::from_model(&root).unwrap().unwrap();
    assert_eq!(vocab.n_vocab(), 154_880);

    // generation_config.json's end tokens: end of text, user, observation.
    let stops: Vec<i32> = (0..vocab.n_vocab())
        .filter(|&id| vocab.is_stop(id))
        .collect();
    assert_eq!(stops, [154_820, 154_827, 154_829]);

    let cases = |key: &str| fixture[key].as_array().unwrap().clone();
    for case in cases("text").iter().chain(&cases("chat")) {
        let text = case["text"].as_str().unwrap();
        let wanted: Vec<i32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(vocab.encode_rendered_chat(text), wanted, "{text}");
        let decoded: Vec<u8> = wanted.iter().flat_map(|&id| vocab.token_text(id)).collect();
        assert_eq!(decoded, text.as_bytes());
    }
    for case in cases("chat") {
        let mode = match case["effort"].as_str().unwrap() {
            "low" => ChatThinkMode::Low,
            "high" => ChatThinkMode::High,
            _ => ChatThinkMode::Max,
        };
        let render = |mode| {
            let options = ChatOptions::new(Variant::Glm54Vq as i32, mode);
            let messages = case["messages"].as_array().unwrap();
            let tools = case["tools"].as_array().unwrap();
            template.render_chat(messages, tools, options).unwrap()
        };
        let text = case["text"].as_str().unwrap();
        assert_eq!(render(mode), text, "{}", case["name"]);
        // Off asks for the least effort and closes the opened think span.
        if mode == ChatThinkMode::Low {
            assert_eq!(render(ChatThinkMode::None), format!("{text}</think>"));
        }
    }
}
