//! DFlash 2 drafter files (`--mtp`), converted by tools/*_dflash2.py. The
//! native bind only looks tensors up, so this checks a whole contract first:
//! the trained source, every config value the graph hard-codes, and each
//! tensor's type and dims.

use std::path::Path;

use crate::gguf::GgufFile;
use crate::tensors::TensorInventory;

pub(crate) const F32: u32 = 0;
pub(crate) const Q8_0: u32 = 8;
pub(crate) const BF16: u32 = 30;

/// A tensor's name, type and dims.
pub(crate) type Tensor = (String, u32, Vec<u64>);

pub(crate) struct Contract {
    /// The model it drafts for.
    pub(crate) target: &'static str,
    pub(crate) arch: &'static str,
    pub(crate) source: &'static str,
    /// Of the source's model.safetensors.
    pub(crate) sha256: &'static str,
    pub(crate) target_layers: &'static str,
    pub(crate) u32s: &'static [(&'static str, u32)],
    pub(crate) f32s: &'static [(&'static str, f32)],
    pub(crate) tensors: fn() -> Vec<Tensor>,
}

impl Contract {
    pub(crate) fn inspect(&self, path: &Path) -> Result<(), String> {
        let arch = self.arch;
        let g = GgufFile::open(path).map_err(|_| "DFlash2 file is not a GGUF".to_string())?;
        let layers = format!("{arch}.target_layers");
        let strings = [
            ("general.architecture", arch),
            ("general.source.repo", self.source),
            ("general.source.sha256", self.sha256),
            (layers.as_str(), self.target_layers),
        ];
        for (key, want) in strings {
            if g.get_string(key) != Some(want.as_bytes()) {
                return Err(format!(
                    "DFlash2 file is not the {} drafter conversion",
                    self.target
                ));
            }
        }
        for (key, want) in self.u32s {
            if g.get_u32(&format!("{arch}.{key}")) != Some(*want) {
                return Err(format!("DFlash2 config {arch}.{key}"));
            }
        }
        for (key, want) in self.f32s {
            if g.get_f32_compat(&format!("{arch}.{key}")) != Some(*want) {
                return Err(format!("DFlash2 config {arch}.{key}"));
            }
        }

        let inventory = TensorInventory::open(path).map_err(|_| "DFlash2 tensors".to_string())?;
        let want = (self.tensors)();
        if inventory.tensors.len() != want.len() {
            return Err("DFlash2 tensor count".into());
        }
        for (name, typ, dims) in &want {
            let Some(t) = inventory.tensors.iter().find(|t| &t.name == name) else {
                return Err(format!("DFlash2 missing {name}"));
            };
            if t.typ != *typ || t.ndim as usize != dims.len() || t.dim[..dims.len()] != dims[..] {
                return Err(format!("DFlash2 tensor {name}"));
            }
        }
        Ok(())
    }
}
