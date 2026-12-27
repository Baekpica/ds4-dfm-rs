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

/// The source config of the release's architecture: Ling-3.1 at
/// a4ccd6b45c002ddb236f9cb77d52cc427482bf19, 3.2 at
/// e3042e5f03c61d012b1574a0956bb03b16f464fc and 3.3 at
/// dc830a57e4d00d675978946b7a48f33115a6af6c. 3.2 and 3.3 share a
/// `model_type`, so the part's architecture selects the contract. Each admits
/// one topology; it does not transfer any other artifact's qualification.
fn config(value: &Value, variant: crate::Variant) -> Result<(), IdentifyError> {
    let contract = match variant {
        crate::Variant::Ling33FlashVq => include_str!("config33.json"),
        crate::Variant::Ling32FlashVq => include_str!("config32.json"),
        _ => include_str!("config.json"),
    };
    let contract: Value = serde_json::from_str(contract).map_err(error)?;
    subset(value, &contract, "config.json")
}

pub(super) fn identify(root: &Path) -> Result<Identified, IdentifyError> {
    let bytes = release::asset(root, "config.json").map_err(error)?;
    let value: Value = serde_json::from_slice(&bytes).map_err(error)?;
    let g = GgufFile::open(&release::first_part(root).map_err(error)?)?;
    let mut id = identify_file(&g)?;
    if id.shape.family != crate::ModelFamily::Ling31Vq {
        return Err(error("configuration/part architecture mismatch"));
    }
    config(&value, id.shape.variant)?;
    id.split_count = release::part_count(root, Feature::Trunk).map_err(error)?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Variant::{Ling31FlashVq, Ling32FlashVq, Ling33FlashVq};
    use serde_json::json;

    #[test]
    fn config_contract_rejects_topology_changes() {
        let original: Value = serde_json::from_str(include_str!("config.json")).unwrap();
        config(&original, Ling31FlashVq).unwrap();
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
            assert!(config(&bad, Ling31FlashVq).is_err(), "accepted {pointer}");
        }
    }

    // Ling-3.2 nests the text topology; its routed clamp starts at layer 64
    // (3.1: 65) and its rotary sections drive the H/W-interleaved M-RoPE.
    #[test]
    fn ling32_config_rejects_drift() {
        let original: Value = serde_json::from_str(include_str!("config32.json")).unwrap();
        config(&original, Ling32FlashVq).unwrap();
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
            assert!(config(&bad, Ling32FlashVq).is_err(), "accepted {pointer}");
        }
    }

    // Ling-3.3 shares 3.2's model_type; its indexer, rotary base, context and
    // per-frame-pair timestamps are what the runtime implements.
    #[test]
    fn ling33_config_rejects_drift() {
        let original: Value = serde_json::from_str(include_str!("config33.json")).unwrap();
        config(&original, Ling33FlashVq).unwrap();
        assert!(config(&original, Ling32FlashVq).is_err());
        let older: Value = serde_json::from_str(include_str!("config32.json")).unwrap();
        assert!(config(&older, Ling33FlashVq).is_err());
        for pointer in [
            "/text_config/layer_group_size/7",
            "/text_config/rope_theta",
            "/text_config/rope_scaling",
            "/text_config/max_position_embeddings",
            "/text_config/num_nextn_predict_layers",
            "/text_config/index_n_heads",
            "/text_config/index_topk",
            "/text_config/index_compress_ratio",
            "/text_config/index_weighted_pooling",
            "/text_config/use_interleaved_frame_timestamp",
            "/vision_config/out_hidden_size",
        ] {
            let mut bad = original.clone();
            *bad.pointer_mut(pointer).unwrap() = json!(-1);
            assert!(config(&bad, Ling33FlashVq).is_err(), "accepted {pointer}");
        }
    }
}
