//! Local adapter for model-provided input grammar. Tokenization, media
//! processing and generated-output parsing remain separate host contracts.

use serde_json::{json, Map, Value};
use std::path::Path;

use crate::{ChatThinkMode, Error, GgufFile, Result};

#[derive(Debug, Clone, Copy)]
pub enum RenderClock {
    /// Host-local time, matching Transformers' `datetime.now()`.
    System,
    /// UTC timestamp for deterministic reference fixtures.
    Fixed(i64),
}

#[derive(Debug)]
pub struct Template {
    renderer: hf_chat_template::ChatTemplate,
    defaults: Map<String, Value>,
    source: String,
}

/// Translate request options to template parameters, never role/tool grammar.
/// Forced-off prefixes close an output reasoning channel in templates whose
/// official generation mode always starts thinking.
#[derive(Debug, Clone, Copy)]
pub struct ChatOptions {
    model: i32,
    mode: ChatThinkMode,
    effort: &'static str,
    prefill: &'static str,
}

fn glm_model(id: i32) -> bool {
    id == crate::Variant::Glm53Flash as i32
        || id == crate::Variant::Glm53FlashVq as i32
        || id == crate::Variant::Glm54Vq as i32
}

fn minimax_model(id: i32) -> bool {
    id == crate::Variant::MinimaxVq as i32
}

fn hy4_model(id: i32) -> bool {
    id == crate::Variant::Hy4FlashMxq as i32 || id == crate::Variant::Hy41FlashVq as i32
}

fn k2_model(id: i32) -> bool {
    id == crate::Variant::K2Horizon375B as i32 || id == crate::Variant::K2HorizonVq as i32
}

impl ChatOptions {
    pub fn new(model_id: i32, mode: ChatThinkMode) -> Self {
        use ChatThinkMode::{High, Low, Max, None};
        let effort = match (model_id, mode) {
            (6, High | Max) => "xhigh",
            (id, High | Max) if id == crate::Variant::Agnes31ProVq as i32 => "xhigh",
            (2, Low) => "medium",
            (2, Max) => "xhigh",
            // GLM-5.4 told to reason at max and then denied its think span
            // falls into repetition; at low it answers.
            (id, None) if id == crate::Variant::Glm54Vq as i32 => "low",
            (id, None | Max) if glm_model(id) => "max",
            // The existing K2 output parser handles its default think channel.
            (id, _) if k2_model(id) => "high",
            // Beam always writes analysis: off is its smallest trained budget.
            (19, None) => "minimal",
            // MiniMax has no "none" effort; off closes the think span instead.
            (id, None) if minimax_model(id) => "low",
            (id, None) if hy4_model(id) => "no_think",
            (id, Low) if hy4_model(id) => "high",
            // The Hy4.1 template takes no_think or high and raises on the rest.
            (id, Max) if id == crate::Variant::Hy41FlashVq as i32 => "high",
            (_, None) => "none",
            (_, Low) => "low",
            (_, High) => "high",
            (_, Max) => "max",
        };
        let prefill = match (model_id, mode) {
            (id, None) if glm_model(id) => "</think>",
            (id, None) if k2_model(id) => "</ifm|think>\n",
            (id, None) if id == crate::Variant::Step37Flash as i32 => "</think>\n",
            // "When thinking is disabled, begin your response directly after
            // the </mm:think> prefix" (chat_template.jinja).
            (id, None) if minimax_model(id) => "</mm:think>",
            _ => "",
        };
        Self {
            model: model_id,
            mode,
            effort,
            prefill,
        }
    }

    /// The effort as the request spelled it: Agnes's template tells `medium`
    /// from `low`, which share a mode.
    pub fn with_name(mut self, name: Option<&str>) -> Self {
        let agnes = self.model == crate::Variant::Agnes31ProVq as i32;
        if agnes && self.mode == ChatThinkMode::Low && name == Some("medium") {
            self.effort = "medium";
        }
        self
    }
}

impl Template {
    pub fn compile(source: &str, clock: RenderClock) -> Result<Self> {
        let builder = hf_chat_template::ChatTemplate::builder(source);
        let builder = match clock {
            RenderClock::System => builder.clock(hf_chat_template::LocalClock),
            RenderClock::Fixed(seconds) => {
                builder.clock(hf_chat_template::FixedClock::from_unix_secs(seconds))
            }
        };
        Ok(Self {
            renderer: builder.build().map_err(template_error)?,
            defaults: Map::new(),
            source: "inline".into(),
        })
    }

    /// Read only artifact metadata; never load weights or a GPU model.
    pub fn from_model(path: &Path) -> Result<Option<Self>> {
        if path.is_dir() && crate::hy4::is_release(path) {
            let gguf = crate::hy4::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::beam_vq::is_release(path) {
            let gguf = crate::beam_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::minimax_vq::is_release(path) {
            let gguf = crate::minimax_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::inkling2_vq::is_release(path) {
            let gguf = crate::inkling2_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::axk2_vq::is_release(path) {
            let gguf = crate::axk2_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::k2h_vq::is_release(path) {
            let gguf = crate::k2h_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::nemochonk_vq::is_release(path) {
            let gguf = crate::nemochonk_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::glm54_vq::is_release(path) {
            let gguf = crate::glm54_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::xing41_vq::is_release(path) {
            let gguf = crate::xing41_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::mimo2_vq::is_release(path) {
            let gguf = crate::mimo2_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::ling31_vq::is_release(path) {
            let gguf = crate::ling31_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() && crate::ernie55_vq::is_release(path) {
            let gguf = crate::ernie55_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        // Gemma's trunk carries its vocabulary and official template in GGUF.
        if path.is_dir() && crate::gemma4_vq::is_release(path) {
            let gguf = crate::gemma4_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        if path.is_dir() {
            let gguf = crate::glm_vq::metadata(path).map_err(asset_error)?;
            return Self::load(path, &gguf);
        }
        let gguf = GgufFile::open(path).map_err(asset_error)?;
        Self::load(path, &gguf)
    }

    pub(crate) fn load(path: &Path, gguf: &GgufFile) -> Result<Option<Self>> {
        if matches!(
            gguf.get_string("general.architecture"),
            Some(b"ernie55_vq" | b"nemochonk_vq")
        ) {
            // The official Python renderer keeps control IDs separate from caller text.
            return Ok(None);
        }
        let hy4 = gguf.get_string("general.architecture") == Some(b"hy_v4_flash");
        let dir = &if hy4 {
            crate::hy4::common(path).map_err(asset_error)?
        } else if path.is_dir() {
            path.to_owned()
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).to_owned()
        };
        if hy4 {
            let release = if crate::hy4::hy41(gguf) {
                crate::hy4::Release::Hy41
            } else {
                crate::hy4::Release::Hy4
            };
            crate::hy4::chat_assets(dir, release).map_err(asset_error)?;
        } else if path.is_dir() && !crate::gemma4_vq::is_release(path) {
            let beam = crate::beam_vq::is_release(path);
            let minimax = crate::minimax_vq::is_release(path);
            let axk2 = crate::axk2_vq::is_release(path);
            let ling = crate::ling31_vq::is_release(path);
            let mimo = crate::mimo2_vq::is_release(path);
            let xing = crate::xing41_vq::is_release(path);
            let glm54 = crate::glm54_vq::is_release(path);
            let inkling2 = crate::inkling2_vq::is_release(path);
            let k2h = crate::k2h_vq::is_release(path);
            for name in ["tokenizer_config.json", "chat_template.jinja"] {
                if inkling2 {
                    crate::inkling2_vq::asset(path, name).map_err(asset_error)?;
                } else if k2h {
                    crate::k2h_vq::asset(path, name).map_err(asset_error)?;
                } else if glm54 {
                    crate::glm54_vq::asset(path, name).map_err(asset_error)?;
                } else if xing {
                    crate::xing41_vq::asset(path, name).map_err(asset_error)?;
                } else if mimo {
                    crate::mimo2_vq::asset(path, name).map_err(asset_error)?;
                } else if beam {
                    crate::beam_vq::asset(path, name).map_err(asset_error)?;
                } else if minimax {
                    crate::minimax_vq::asset(path, name).map_err(asset_error)?;
                } else if axk2 {
                    crate::axk2_vq::asset(path, name).map_err(asset_error)?;
                } else if ling {
                    crate::ling31_vq::asset(path, name).map_err(asset_error)?;
                } else {
                    crate::glm_vq::asset(path, name).map_err(asset_error)?;
                }
            }
        }
        let config_path = dir.join("tokenizer_config.json");
        let config: Value = read_optional(&config_path)?
            .map(|text| serde_json::from_str(&text).map_err(asset_error))
            .transpose()?
            .unwrap_or(Value::Null);
        let sidecar = dir.join("chat_template.jinja");
        let (source, origin) = if let Some(text) = read_optional(&sidecar)? {
            (text, sidecar.display().to_string())
        } else if let Some(text) = config.get("chat_template").filter(|v| !v.is_null()) {
            (config_source(text)?, config_path.display().to_string())
        } else {
            // DeepSeek V4 publishes a Python encoder, not Jinja. Its historical
            // GGUF template is not that encoder; do not silently select it.
            if gguf.get_string("general.architecture") == Some(b"deepseek4") {
                return Ok(None);
            }
            let Some(text) = gguf.get_string("tokenizer.chat_template") else {
                return Ok(None);
            };
            (
                std::str::from_utf8(text).map_err(asset_error)?.into(),
                format!("{}:tokenizer.chat_template", path.display()),
            )
        };
        if source.trim().is_empty() {
            return Err(asset_error(format!("empty template at {origin}")));
        }
        let mut template = Self::compile(&source, RenderClock::System)?;
        template.source = origin;
        let tokens = gguf
            .get_array("tokenizer.ggml.tokens")
            .map(|array| gguf.array_strings(&array))
            .transpose()
            .map_err(asset_error)?
            .unwrap_or_default();
        for name in ["bos", "eos", "pad", "unk", "sep", "cls", "mask"] {
            let key = format!("{name}_token");
            let config_token = config.get(&key).and_then(|v| {
                v.as_str()
                    .or_else(|| v.get("content").and_then(Value::as_str))
            });
            let index = gguf.get_token_id(&format!("tokenizer.ggml.{name}_token_id"));
            let gguf_token = index
                .and_then(|id| usize::try_from(id).ok())
                .and_then(|id| tokens.get(id))
                .and_then(|bytes| std::str::from_utf8(bytes).ok());
            if let Some(token) = config_token.or(gguf_token) {
                template.defaults.insert(key, token.into());
            }
        }
        Ok(Some(template))
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// Do not add or remove special tokens. Tokenization must not add a BOS.
    pub fn render(&self, context: &Value) -> Result<String> {
        let mut complete = self.defaults.clone();
        complete.extend(
            context
                .as_object()
                .ok_or_else(|| asset_error("context must be an object"))?
                .clone(),
        );
        self.renderer
            .render_context(&complete)
            .map_err(template_error)
    }

    pub fn render_chat(
        &self,
        messages: &[Value],
        tools: &[Value],
        options: ChatOptions,
    ) -> Result<String> {
        let mut messages = messages.to_vec();
        for message in &mut messages {
            // GLM and Xing extract embedded thinking in their templates. An injected
            // empty reasoning field would bypass that source-defined path.
            if message["role"] != "assistant"
                || glm_model(options.model)
                || options.model == crate::Variant::Xing41PreviewVq as i32
            {
                continue;
            }
            // APIs may omit hidden reasoning. Supply an empty canonical field,
            // while preserving any explicit template-specific thinking value.
            const THINKING_FIELDS: &[&str] = &[
                "reasoning_content",
                "reasoning",
                "think",
                "think_fast",
                "think_faster",
            ];
            if !THINKING_FIELDS
                .iter()
                .any(|field| message.get(field).is_some())
            {
                message["reasoning_content"] = "".into();
            }
        }
        let context = json!({
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": true,
            "enable_thinking": options.mode != ChatThinkMode::None,
            "reasoning_effort": options.effort,
        });
        let mut rendered = self.render(&context)?;
        rendered.push_str(options.prefill);
        Ok(rendered)
    }
}

fn config_source(value: &Value) -> Result<String> {
    use hf_chat_template::ChatTemplateField;
    const DEFAULT_TEMPLATE: &str = "default";

    if let Some(source) = value.get(DEFAULT_TEMPLATE).and_then(Value::as_str) {
        return Ok(source.into());
    }
    match serde_json::from_value(value.clone()).map_err(asset_error)? {
        ChatTemplateField::Single(source) => Ok(source),
        ChatTemplateField::Named(templates) => templates
            .into_iter()
            .find(|template| template.name == DEFAULT_TEMPLATE)
            .map(|template| template.template)
            .ok_or_else(|| asset_error("named chat_template needs a default template")),
    }
}

fn read_optional(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(asset_error(format!("{}: {error}", path.display()))),
    }
}

fn asset_error(error: impl std::fmt::Display) -> Error {
    Error {
        code: 1,
        message: format!("chat template: {error}"),
    }
}

fn template_error(error: hf_chat_template::Error) -> Error {
    asset_error(error)
}
