//! Jinja2 and Hugging Face tokenizers vectors from the pinned Agnes release.
use ds4_core::chat_template::{ChatOptions, Template};
use ds4_core::{ChatThinkMode, ModelFamily, Variant, Vocab};
use serde_json::Value;
use std::path::PathBuf;

#[test]
#[ignore = "set AGNES_MODEL_PATH to the release's common/body-q8_0.gguf"]
fn official_chat_bytes_and_ids() {
    let path = PathBuf::from(std::env::var_os("AGNES_MODEL_PATH").expect("AGNES_MODEL_PATH"));
    let template = Template::from_model(&path).unwrap().unwrap();
    let vocab = Vocab::load_path(&path, ModelFamily::Qwen4Exp).unwrap();
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/agnes/chat-input.json"
    ))
    .unwrap();
    let chat = fixture["chat"].as_array().unwrap();

    for row in chat {
        let mode = match row["effort"].as_str().unwrap() {
            "none" => ChatThinkMode::None,
            "low" | "medium" => ChatThinkMode::Low,
            "xhigh" => ChatThinkMode::High,
            other => unreachable!("{other}"),
        };
        let text = template
            .render_chat(
                row["messages"].as_array().unwrap(),
                row["tools"].as_array().unwrap(),
                ChatOptions::new(Variant::Agnes31ProVq as i32, mode)
                    .with_name(row["effort"].as_str()),
            )
            .unwrap();
        assert_eq!(text, row["text"].as_str().unwrap());
    }

    for row in chat.iter().chain(fixture["text"].as_array().unwrap()) {
        let text = row["text"].as_str().unwrap();
        let ids: Vec<i32> = serde_json::from_value(row["ids"].clone()).unwrap();
        assert_eq!(vocab.encode_rendered_chat(text), ids, "{text:?}");
    }
    assert_eq!(vocab.engine_eos(), 248_046);
}
