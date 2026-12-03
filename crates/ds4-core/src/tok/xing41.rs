//! Input is defined by the pinned Xing4.1 tokenizer.json and chat_template.jinja.
use super::{TokError, Vocab};
use std::path::Path;

pub(super) fn invalid() -> TokError {
    TokError::InvalidTokenizer("Xing4.1 source tokenizer")
}

pub(super) fn tables(root: &Path) -> Result<super::glm_vq::Tables, TokError> {
    let bytes = crate::xing41_vq::asset(root, "tokenizer.json").map_err(|_| invalid())?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
    // The pinned asset has no normalizer. Its split regex matches the GLM-4
    // byte-level pretokenizer, with a maximum of three digits per piece.
    super::split_bpe_tables(&v, 131_000, 131_072, 80, invalid)
}

pub(super) fn specials(v: &mut Vocab) -> Result<(), TokError> {
    v.bos_id = v.lookup("<_start>")?;
    v.eos_id = v.lookup("<_end>")?;
    v.eot_id = v.eos_id;
    v.user_id = v.lookup("<_user>")?;
    v.assistant_id = v.lookup("<_bot>")?;
    v.system_id = v.lookup("<_system>")?;
    v.observation_id = v.lookup("<_observation>")?;
    v.think_start_id = v.lookup("<think>")?;
    v.think_end_id = v.lookup("</think>")?;
    v.tool_call_start_id = v.lookup("<tool_call>")?;
    v.tool_call_end_id = v.lookup("</tool_call>")?;
    v.tool_response_start_id = v.lookup("<tool_response>")?;
    v.tool_response_end_id = v.lookup("</tool_response>")?;
    v.dsml_id = -1;
    Ok(())
}
