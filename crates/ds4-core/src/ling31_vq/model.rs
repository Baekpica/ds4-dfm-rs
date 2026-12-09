//! The release keeps the original JSON configuration beside its named GGUF
//! parts. A matching architecture string alone is not this contract.
use std::path::Path;

use serde_json::Value;

use super::release::{self, Feature};
use crate::{identify_file, GgufFile, Identified, IdentifyError};

fn error(value: impl ToString) -> IdentifyError {
    IdentifyError::Artifact(value.to_string())
}

fn subset(actual: &Value, expected: &Value, path: &str) -> Result<(), IdentifyError> {
    if let Some(fields) = expected.as_object() {
        for (name, value) in fields {
            subset(&actual[name], value, &format!("{path}/{name}"))?;
        }
        return Ok(());
    }
    if actual != expected {
        return Err(error(format!("configuration mismatch at {path}")));
    }
    Ok(())
}

/// Ling-3.2-flash wraps the same text topology in `text_config` beside its
/// vision tower (source config at e3042e5f03c61d012b1574a0956bb03b16f464fc).
const MODEL_TYPE_32: &str = "bailing_moe_v3_vl";

fn config(value: &Value) -> Result<crate::Variant, IdentifyError> {
    // Source config at a4ccd6b45c002ddb236f9cb77d52cc427482bf19. This admits
    // one topology; it does not transfer any other artifact's qualification.
    let (contract, variant) = if value["model_type"] == MODEL_TYPE_32 {
        (include_str!("config32.json"), crate::Variant::Ling32FlashVq)
    } else {
        (include_str!("config.json"), crate::Variant::Ling31FlashVq)
    };
    let contract: Value = serde_json::from_str(contract).map_err(error)?;
    subset(value, &contract, "config.json")?;
    Ok(variant)
}

pub(super) fn identify(root: &Path) -> Result<Identified, IdentifyError> {
    let bytes = release::asset(root, "config.json").map_err(error)?;
    let value: Value = serde_json::from_slice(&bytes).map_err(error)?;
    let variant = config(&value)?;
    let g = GgufFile::open(&release::first_part(root).map_err(error)?)?;
    let mut id = identify_file(&g)?;
    if id.shape.family != crate::ModelFamily::Ling31Vq || id.shape.variant != variant {
        return Err(error("configuration/part architecture mismatch"));
    }
    id.split_count = release::part_count(root, Feature::Trunk).map_err(error)?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn config_contract_rejects_topology_changes() {
        let original: Value = serde_json::from_str(include_str!("config.json")).unwrap();
        assert_eq!(config(&original).unwrap(), crate::Variant::Ling31FlashVq);
        for pointer in [
            "/hidden_size",
            "/layer_group_size",
            "/num_experts",
            "/n_group",
            "/kda_lower_bound",
            "/expert_swiglu_limit_list/65",
            "/share_expert_swiglu_limit_list/64",
            "/max_position_embeddings",
            "/quantization_config/weight_block_size/0",
        ] {
            let mut bad = original.clone();
            *bad.pointer_mut(pointer).unwrap() = json!(-1);
            assert!(config(&bad).is_err(), "accepted {pointer}");
        }
    }

    // Ling-3.2 nests the text topology; its routed clamp starts at layer 64
    // (3.1: 65) and its rotary sections drive the H/W-interleaved M-RoPE.
    #[test]
    fn ling32_config_contract_rejects_topology_changes() {
        let original: Value = serde_json::from_str(include_str!("config32.json")).unwrap();
        assert_eq!(config(&original).unwrap(), crate::Variant::Ling32FlashVq);
        for pointer in [
            "/text_config/hidden_size",
            "/text_config/layer_group_size",
            "/text_config/expert_swiglu_limit_list/64",
            "/text_config/mrope_section/0",
            "/text_config/max_position_embeddings",
            "/vision_config/depth",
            "/vision_config/out_hidden_size",
            "/image_token_id",
            "/video_token_id",
        ] {
            let mut bad = original.clone();
            *bad.pointer_mut(pointer).unwrap() = json!(-1);
            assert!(config(&bad).is_err(), "accepted {pointer}");
        }
    }
}
