//! Routed experts as R13+8 vectors: GGUF type `GVE8`, C `DS4_TENSOR_GVE8`,
//! laid out in `cuda/flash_hvq.cuh`. A `[columns, rows, experts]` tensor holds
//! its 13-bit and 8-bit books, then each expert's index matrix with F16 row
//! gains (`GVQ1`) and its residual index matrix (`GVR1`).

use crate::tensors::{TensorError, TensorInfo};

pub(crate) const TYPE: u32 = u32::from_be_bytes(*b"GVE8");

const VECTOR: u64 = 8;
const HEADER: u64 = 128;
const WORDS: u32 = 8192;
const RESIDUAL_WORDS: u32 = 256;
const BOOKS: usize = (WORDS + RESIDUAL_WORDS) as usize * VECTOR as usize;
const PARTS: [&str; 3] = [
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
];

/// Bytes of an expert's index matrix and of its residual one.
fn expert_bytes(dim: &[u64]) -> Option<[u64; 2]> {
    let &[cols, rows, _] = dim else {
        return None;
    };
    // These shapes keep every piece 128-byte aligned without padding.
    if cols == 0 || cols % 256 != 0 || rows % 64 != 0 {
        return None;
    }
    let vectors = cols.checked_mul(rows)? / VECTOR;
    Some([HEADER + 2 * rows + vectors / 8 * 13, HEADER + vectors])
}

pub(crate) fn nbytes(dim: &[u64]) -> Option<u64> {
    let [main, residual] = expert_bytes(dim)?;
    dim[2]
        .checked_mul(main + residual)?
        .checked_add(BOOKS as u64)
}

/// A matrix header up to its book number: magic, version, index bits, vector
/// length, rows, columns, words and the books' format (1 = E4M3).
fn header(magic: &[u8; 4], bits: u8, dim: &[u64], words: u32) -> Vec<u8> {
    let mut head = magic.to_vec();
    head.extend([1, 0, bits, VECTOR as u8]);
    for value in [dim[1] as u32, dim[0] as u32, words, 1] {
        head.extend(value.to_le_bytes());
    }
    head
}

/// Check what the kernels take on trust: a layer's three projections all have
/// this type, gate and up share their books, and each tensor's first expert is
/// the matrix its dims promise.
pub(crate) fn validate(data: &[u8], tensors: &[TensorInfo]) -> Result<(), TensorError> {
    let raw = |t: &TensorInfo| &data[t.abs_offset as usize..(t.abs_offset + t.bytes) as usize];

    for t in tensors.iter().filter(|t| t.typ == TYPE) {
        let dim = &t.dim[..t.ndim as usize];
        let [main, _] = expert_bytes(dim).ok_or(TensorError::Gve8("unsupported shape"))?;
        let experts = &raw(t)[BOOKS..];
        if !experts.starts_with(&header(b"GVQ1", 13, dim, WORDS))
            || !experts[main as usize..].starts_with(&header(b"GVR1", 8, dim, RESIDUAL_WORDS))
        {
            return Err(TensorError::Gve8("matrix header differs from its tensor"));
        }

        let Some(layer) = PARTS.iter().find_map(|part| t.name.strip_suffix(part)) else {
            continue;
        };
        let [gate, up, down] = PARTS.map(|part| {
            let name = format!("{layer}{part}");
            tensors.iter().find(|s| s.typ == TYPE && s.name == name)
        });
        let (Some(gate), Some(up), Some(_)) = (gate, up, down) else {
            return Err(TensorError::Gve8("a layer mixes expert types"));
        };
        if raw(up)[..BOOKS] != raw(gate)[..BOOKS] {
            return Err(TensorError::Gve8("gate and up books differ"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // One 256-by-64 expert per projection: small, and laid out like the real ones.
    fn layer() -> (Vec<u8>, Vec<TensorInfo>) {
        let dim = [256, 64, 1];
        let [main, residual] = expert_bytes(&dim).unwrap();
        let mut data = Vec::new();
        let mut tensors = Vec::new();
        for part in ["gate", "up", "down"] {
            let start = data.len();
            data.resize(start + BOOKS, 7);
            for (size, head) in [
                (main, header(b"GVQ1", 13, &dim, WORDS)),
                (residual, header(b"GVR1", 8, &dim, RESIDUAL_WORDS)),
            ] {
                let at = data.len();
                data.extend(head);
                data.resize(at + size as usize, 0);
            }
            tensors.push(TensorInfo {
                name: format!("blk.0.ffn_{part}_exps.weight"),
                ndim: 3,
                dim: [256, 64, 1, 0, 0, 0, 0, 0],
                typ: TYPE,
                rel_offset: start as u64,
                abs_offset: start as u64,
                elements: 256 * 64,
                bytes: nbytes(&dim).unwrap(),
                shard: 0,
            });
        }
        (data, tensors)
    }

    #[test]
    fn sizes_match_the_converter() {
        assert_eq!(nbytes(&[4096, 2048, 256]), Some(705_824_768));
        assert_eq!(nbytes(&[2048, 4096, 256]), Some(706_873_344));
        for bad in [&[4096, 2048][..], &[100, 64, 1], &[0, 64, 1], &[256, 65, 1]] {
            assert_eq!(nbytes(bad), None);
        }
        assert_eq!(nbytes(&[1 << 40, 1 << 40, 1]), None);
    }

    #[test]
    fn trusts_only_whole_layers() {
        let (data, tensors) = layer();
        assert!(validate(&data, &tensors).is_ok());

        let fails = |data: &[u8], tensors: &[TensorInfo]| validate(data, tensors).is_err();
        let mut books = data.clone();
        books[tensors[1].abs_offset as usize] ^= 1;
        assert!(fails(&books, &tensors));

        let mut head = data.clone();
        head[tensors[2].abs_offset as usize + BOOKS + 8] ^= 1;
        assert!(fails(&head, &tensors));

        for other in 0..PARTS.len() {
            let mut mixed = tensors.clone();
            mixed[other].typ = 10;
            assert!(fails(&data, &mixed), "{other}");
        }
    }
}
