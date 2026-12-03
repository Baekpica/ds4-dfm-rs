//! CPU input parity against the pinned model's tokenizer.json and chat template.
//! DS4_XING41_MODEL is the extracted multipart release directory.
use ds4_core::chat_template::{ChatOptions, Template};
use ds4_core::{ChatThinkMode, ModelFamily, Variant, Vocab};
use serde_json::Value;
use std::path::PathBuf;

#[test]
#[ignore = "requires DS4_XING41_MODEL"]
fn pinned_input_vectors() {
    let root = PathBuf::from(std::env::var_os("DS4_XING41_MODEL").expect("release directory"));
    let fixture: Value = serde_json::from_str(include_str!("fixtures/xing41/input.json")).unwrap();
    let v = Vocab::load_path(&root, ModelFamily::Xing41Vq).unwrap();
    let template = Template::from_model(&root).unwrap().unwrap();
    assert_eq!(v.n_vocab(), 131_072);
    assert_eq!(v.user_defined_ids().len(), 80);
    for id in 0..v.n_vocab() {
        assert_eq!(v.is_stop(id), id == 1);
    }
    for case in fixture["text"]
        .as_array()
        .unwrap()
        .iter()
        .chain(fixture["chat"].as_array().unwrap())
    {
        let text = case["text"].as_str().unwrap();
        let wanted: Vec<i32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(v.encode_text(text), wanted);
        assert_eq!(v.encode_rendered_chat(text), wanted);
        let decoded: Vec<u8> = wanted.iter().flat_map(|&id| v.token_text(id)).collect();
        assert_eq!(decoded, text.as_bytes());
        if let Some(ctx) = case.get("context") {
            let mode = if ctx["enable_thinking"] == true {
                ChatThinkMode::High
            } else {
                ChatThinkMode::None
            };
            let options = ChatOptions::new(Variant::Xing41PreviewVq as i32, mode);
            let actual = template
                .render_chat(
                    ctx["messages"].as_array().unwrap(),
                    ctx["tools"].as_array().unwrap(),
                    options,
                )
                .unwrap();
            assert_eq!(actual, text, "{}", case["name"]);
        }
    }
}
