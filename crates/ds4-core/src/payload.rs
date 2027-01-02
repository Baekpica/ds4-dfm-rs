//! Host-owned DSV4 session payload prefix: 13×u32 LE header + token ids.
//! GPU / logits / family tensor tails stay native (`ds4_session_save_payload`).
//!
//! Copied from `ds4.c` / `ds4.h` at v0.6.3-dfm. Little-endian `payload_put_u32`.

use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::serving::LING31_NATIVE_CTX;
use crate::session::SessionLedger;
use crate::shape::ModelFamily;

pub const MAGIC: u32 = 0x3456_5344; /* "DSV4" */
pub const VERSION: u32 = 3;
pub const U32_FIELDS: usize = 13;
pub const HEADER_BYTES: usize = U32_FIELDS * 4;

pub const LAYOUT_SOLAR: u32 = 0x3352_4C53; /* "SLR3" */
pub const LAYOUT_EXAONE: u32 = 0x3341_5845; /* "EXA3" */
pub const LAYOUT_MOTIF3: u32 = 0x3346_544D; /* "MTF3" */
pub const LAYOUT_DOTS3: u32 = 0x3353_5444; /* "DTS3" */
const LAYOUT_DOTS3_MTP: u32 = 0x4d33_5444; /* "DT3M" */
pub const LAYOUT_QWEN4EXP: u32 = 0x334e_5751; /* "QWN3" */
// Native restore also checks the effective PLE format; the host prefix is shared.
const LAYOUT_QWEN_FP8: u32 = 0x3346_5751; /* "QWF3" */
pub const LAYOUT_STEP37: u32 = 0x3350_5453; /* "STP3" */
pub const LAYOUT_LING3VL: u32 = 0x3347_4e4c; /* "LNG3" */
const LAYOUT_INKLING: u32 = 0x334c_4b49; /* "IKL3" */
const LAYOUT_MIMO2: u32 = 0x324f_4d49; /* "IMO2" */
// The VQ release's FP8 full-layer rows; native restore checks the format.
const LAYOUT_MIMO2_FP8: u32 = 0x334f_4d49; /* "IMO3" */
const LAYOUT_IQUEST: u32 = 0x3151_5149;
const LAYOUT_NAIVE: u32 = 0x3530_4e4e;
const LAYOUT_NAIVE_DRAFT: u32 = 0x4430_4e4e;
const LAYOUT_GLM_COMPACT: u32 = u32::from_le_bytes(*b"GLC5");
const LAYOUT_GLM_EXPANDED: u32 = u32::from_le_bytes(*b"GLE5");
const LAYOUT_GLM_MTP_COMPACT: u32 = u32::from_le_bytes(*b"GCM5");
const LAYOUT_GLM_MTP_EXPANDED: u32 = u32::from_le_bytes(*b"GEM5");
const LAYOUT_GLM_VQ: u32 = u32::from_le_bytes(*b"GVQ1");
const LAYOUT_GLM_VQ_MTP: u32 = u32::from_le_bytes(*b"GVM1");
const LAYOUT_LING31: u32 = u32::from_le_bytes(*b"LG31");
const LAYOUT_LING31_FP8: u32 = u32::from_le_bytes(*b"LG3F");
// Ling-3.3: FP8 rows with CSA index keys and, from a drafting session (word
// 8), the DSpark context whose first row is word 12.
const LAYOUT_LING33: u32 = u32::from_le_bytes(*b"LG33");
const LAYOUT_BEAM: u32 = u32::from_le_bytes(*b"BEM1");
const LAYOUT_MINIMAX: u32 = u32::from_le_bytes(*b"MMX1");
const LAYOUT_MINIMAX_DRAFT: u32 = u32::from_le_bytes(*b"MMX2");
const LAYOUT_AXK2: u32 = u32::from_le_bytes(*b"AXK1");
const LAYOUT_K2H: u32 = u32::from_le_bytes(*b"K2H1");
const LAYOUT_XING41: u32 = u32::from_le_bytes(*b"XG41");
const LAYOUT_NEMOCHONK: u32 = u32::from_le_bytes(*b"NMC1");
const LAYOUT_GLM54: u32 = u32::from_le_bytes(*b"G541");
const NEMOCHONK_CTX_MAX: u32 = 1_048_576;
const GLM54_CTX_MAX: u32 = 1_048_576;
const LAYOUT_ERNIE55: u32 = u32::from_le_bytes(*b"ER51");
const LAYOUT_HY4: u32 = u32::from_le_bytes(*b"HYF1");
// Inkling-2: IK22 carries the drafter's context rows (words 8 and 9 count
// them per local and for the global draft layer); IK21 none.
const LAYOUT_INKLING2: u32 = u32::from_le_bytes(*b"IK21");
const LAYOUT_INKLING2_DRAFT: u32 = u32::from_le_bytes(*b"IK22");
// Gemma-4 carries two KV layouts: word 8 is the sliding-ring size and words
// 9/10 are the per-layout row counts, so word 12 stays zero.
const LAYOUT_GEMMA4: u32 = u32::from_le_bytes(*b"GVK4");
const MINIMAX_DRAFT_WINDOW: u32 = 4096;
const GLMVQ_DENSE_KEYS: u32 = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadLayout {
    DeepSeek,
    Solar,
    Exaone,
    Motif3,
    Dots3,
    Qwen4Exp,
    Step37,
    Ling3Vl,
    Inkling,
    Mimo2,
    Naive,
    IQuestQ1,
    Glm53,
    Glm53Vq,
    Ling31Vq,
    Ling33Vq,
    BeamVq,
    MinimaxVq,
    Axk2Vq,
    Gemma4Vq,
    Inkling2Vq,
    Hy4,
    Ernie55Vq,
    Xing41Vq,
    NemochonkVq,
    Glm54Vq,
    K2hVq,
}

impl PayloadLayout {
    pub fn from_fields(h: &[u32; U32_FIELDS]) -> Self {
        match h[5] {
            LAYOUT_SOLAR => Self::Solar,
            LAYOUT_EXAONE => Self::Exaone,
            LAYOUT_MOTIF3 => Self::Motif3,
            LAYOUT_DOTS3 | LAYOUT_DOTS3_MTP => Self::Dots3,
            LAYOUT_QWEN4EXP | LAYOUT_QWEN_FP8 => Self::Qwen4Exp,
            LAYOUT_STEP37 => Self::Step37,
            LAYOUT_LING3VL => Self::Ling3Vl,
            LAYOUT_INKLING => Self::Inkling,
            LAYOUT_IQUEST => Self::IQuestQ1,
            LAYOUT_MIMO2 | LAYOUT_MIMO2_FP8 => Self::Mimo2,
            LAYOUT_NAIVE | LAYOUT_NAIVE_DRAFT => Self::Naive,
            LAYOUT_GLM_COMPACT
            | LAYOUT_GLM_EXPANDED
            | LAYOUT_GLM_MTP_COMPACT
            | LAYOUT_GLM_MTP_EXPANDED => Self::Glm53,
            LAYOUT_GLM_VQ | LAYOUT_GLM_VQ_MTP => Self::Glm53Vq,
            LAYOUT_LING31 | LAYOUT_LING31_FP8 => Self::Ling31Vq,
            LAYOUT_LING33 => Self::Ling33Vq,
            LAYOUT_BEAM => Self::BeamVq,
            LAYOUT_MINIMAX | LAYOUT_MINIMAX_DRAFT => Self::MinimaxVq,
            LAYOUT_AXK2 => Self::Axk2Vq,
            LAYOUT_K2H => Self::K2hVq,
            LAYOUT_XING41 => Self::Xing41Vq,
            LAYOUT_NEMOCHONK => Self::NemochonkVq,
            LAYOUT_GLM54 => Self::Glm54Vq,
            LAYOUT_ERNIE55 => Self::Ernie55Vq,
            LAYOUT_HY4 => Self::Hy4,
            LAYOUT_GEMMA4 => Self::Gemma4Vq,
            LAYOUT_INKLING2 | LAYOUT_INKLING2_DRAFT => Self::Inkling2Vq,
            _ => Self::DeepSeek,
        }
    }

    pub fn family(self) -> ModelFamily {
        match self {
            Self::DeepSeek => ModelFamily::DeepSeek4,
            Self::Solar => ModelFamily::SolarOpen2,
            Self::Exaone => ModelFamily::ExaoneMoe,
            Self::Motif3 => ModelFamily::Motif3,
            Self::Dots3 => ModelFamily::Dots3Note,
            Self::Qwen4Exp => ModelFamily::Qwen4Exp,
            Self::Step37 => ModelFamily::Step37,
            Self::Ling3Vl => ModelFamily::Ling3Vl,
            Self::Inkling => ModelFamily::Inkling,
            Self::Mimo2 => ModelFamily::Mimo2,
            Self::IQuestQ1 => ModelFamily::IQuestQ1,
            Self::Naive => ModelFamily::NaiveN05,
            Self::Glm53 => ModelFamily::Glm53,
            Self::Glm53Vq => ModelFamily::Glm53Vq,
            Self::Ling31Vq | Self::Ling33Vq => ModelFamily::Ling31Vq,
            Self::BeamVq => ModelFamily::BeamVq,
            Self::MinimaxVq => ModelFamily::MinimaxVq,
            Self::Axk2Vq => ModelFamily::Axk2Vq,
            Self::Hy4 => ModelFamily::Hy4,
            Self::Xing41Vq => ModelFamily::Xing41Vq,
            Self::NemochonkVq => ModelFamily::NemochonkVq,
            Self::Glm54Vq => ModelFamily::Glm54Vq,
            Self::Ernie55Vq => ModelFamily::Ernie55Vq,
            Self::Gemma4Vq => ModelFamily::Gemma4Vq,
            Self::Inkling2Vq => ModelFamily::Inkling2Vq,
            Self::K2hVq => ModelFamily::K2hVq,
        }
    }

    fn exceeds_context(self, tokens: usize, ctx: i32) -> bool {
        // These native payloads can persist an exactly full context.
        ctx <= 0
            || tokens > ctx as usize
            || (tokens == ctx as usize
                && !matches!(
                    self,
                    Self::Qwen4Exp
                        | Self::Naive
                        | Self::IQuestQ1
                        | Self::Glm53
                        | Self::Glm53Vq
                        | Self::Ling31Vq
                        | Self::Ling33Vq
                        | Self::BeamVq
                        | Self::MinimaxVq
                        | Self::Axk2Vq
                        | Self::Hy4
                        | Self::Xing41Vq
                        | Self::NemochonkVq
                        | Self::Glm54Vq
                        | Self::Ernie55Vq
                        | Self::Gemma4Vq
                        | Self::Inkling2Vq
                        | Self::K2hVq
                ))
    }

    fn incompatible_ctx(self, saved: u32, ctx: i32) -> bool {
        let ctx = ctx.max(0) as u32;
        match self {
            Self::Glm53 => saved > ctx,
            // Dense-only VQ sessions skip pool construction. Growing across
            // that boundary requires replay, not a byte restore.
            Self::Glm53Vq => saved > ctx || (saved > GLMVQ_DENSE_KEYS) != (ctx > GLMVQ_DENSE_KEYS),
            // Rope keys carry the saved context's table (YaRN past 262,144).
            Self::Ling31Vq => (saved > LING31_NATIVE_CTX) != (ctx > LING31_NATIVE_CTX),
            _ => false,
        }
    }

    pub fn oracle_name(self) -> &'static str {
        self.family().oracle_name()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostPrefix {
    pub fields: [u32; U32_FIELDS],
    pub tokens: Vec<u32>,
}

impl HostPrefix {
    pub fn layout(&self) -> PayloadLayout {
        PayloadLayout::from_fields(&self.fields)
    }

    pub fn token_count(&self) -> u32 {
        self.fields[7]
    }

    pub fn ctx(&self) -> u32 {
        self.fields[2]
    }

    pub fn version(&self) -> u32 {
        self.fields[1]
    }

    pub fn prefix_len(&self) -> usize {
        HEADER_BYTES + self.tokens.len() * 4
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.prefix_len());
        for f in self.fields {
            out.extend_from_slice(&put_u32(f));
        }
        for t in &self.tokens {
            out.extend_from_slice(&put_u32(*t));
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PayloadError {
    pub message: &'static str,
}

impl std::fmt::Display for PayloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message)
    }
}

impl std::error::Error for PayloadError {}

fn err(message: &'static str) -> PayloadError {
    PayloadError { message }
}

pub fn put_u32(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

pub fn get_u32(in4: &[u8]) -> u32 {
    u32::from_le_bytes([in4[0], in4[1], in4[2], in4[3]])
}

pub fn encode_fields(fields: &[u32; U32_FIELDS], tokens: &[u32]) -> Vec<u8> {
    HostPrefix {
        fields: *fields,
        tokens: tokens.to_vec(),
    }
    .encode()
}

fn parse_fields(bytes: &[u8]) -> Result<[u32; U32_FIELDS], PayloadError> {
    if bytes.len() < HEADER_BYTES {
        return Err(err("truncated session payload"));
    }
    let mut fields = [0u32; U32_FIELDS];
    for i in 0..U32_FIELDS {
        let off = i * 4;
        fields[i] = get_u32(&bytes[off..off + 4]);
    }
    if fields[0] != MAGIC || fields[1] == 0 || fields[1] > VERSION {
        return Err(err("unsupported session payload version"));
    }
    Ok(fields)
}

pub fn parse_prefix(bytes: &[u8]) -> Result<HostPrefix, PayloadError> {
    let fields = parse_fields(bytes)?;
    let n = fields[7] as usize;
    let need = HEADER_BYTES.saturating_add(n.saturating_mul(4));
    if bytes.len() < need {
        return Err(err("truncated session payload"));
    }
    let mut tokens = Vec::with_capacity(n);
    for i in 0..n {
        let off = HEADER_BYTES + i * 4;
        tokens.push(get_u32(&bytes[off..off + 4]));
    }
    let prefix = HostPrefix { fields, tokens };
    validate_layout(&prefix)?;
    Ok(prefix)
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_payload_exact(reader: &mut impl Read, bytes: &mut [u8]) -> io::Result<()> {
    reader.read_exact(bytes).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            invalid_data("truncated session payload")
        } else {
            e
        }
    })
}

/// The tokens a stored bank answers for, whatever its family keeps behind them.
pub fn record_tokens(path: &Path, offset: u64, length: u64) -> io::Result<Vec<i32>> {
    let mut file = std::fs::File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut header = [0u8; HEADER_BYTES];
    read_payload_exact(&mut file, &mut header)?;
    let fields = parse_fields(&header).map_err(|e| invalid_data(e.message))?;
    let bytes = u64::from(fields[7]) * 4;
    if HEADER_BYTES as u64 + bytes > length {
        return Err(invalid_data("truncated session payload"));
    }
    let mut raw = vec![0u8; bytes as usize];
    read_payload_exact(&mut file, &mut raw)?;
    Ok(raw.chunks_exact(4).map(|t| get_u32(t) as i32).collect())
}

pub(crate) fn read_prefix_range(
    reader: &mut (impl Read + Seek),
    offset: u64,
    length: u64,
    family: ModelFamily,
    ctx: i32,
) -> io::Result<HostPrefix> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| invalid_data("session payload range overflows"))?;
    if end > reader.seek(SeekFrom::End(0))? {
        return Err(invalid_data("truncated session payload range"));
    }
    if length < HEADER_BYTES as u64 {
        return Err(invalid_data("truncated session payload"));
    }
    reader.seek(SeekFrom::Start(offset))?;
    let mut header = [0u8; HEADER_BYTES];
    read_payload_exact(reader, &mut header)?;
    let fields = parse_fields(&header).map_err(|e| invalid_data(e.message))?;
    if PayloadLayout::from_fields(&fields).family() != family {
        return Err(invalid_data(
            "session payload was written for a different model family",
        ));
    }
    let n = fields[7] as usize;
    let layout = PayloadLayout::from_fields(&fields);
    if layout.exceeds_context(n, ctx) || layout.incompatible_ctx(fields[2], ctx) {
        return Err(invalid_data(if layout == PayloadLayout::Glm53Vq {
            "VQ session payload has incompatible context or indexer regime"
        } else {
            "session payload exceeds context"
        }));
    }
    let prefix_len = HEADER_BYTES as u64 + fields[7] as u64 * 4;
    if prefix_len > length {
        return Err(invalid_data("truncated session payload"));
    }
    let token_bytes = n
        .checked_mul(4)
        .ok_or_else(|| invalid_data("session payload range overflows"))?;
    let mut raw_tokens = vec![0u8; token_bytes];
    read_payload_exact(reader, &mut raw_tokens)?;
    let tokens = raw_tokens.chunks_exact(4).map(get_u32).collect();
    let prefix = HostPrefix { fields, tokens };
    validate_layout(&prefix).map_err(|e| invalid_data(e.message))?;
    Ok(prefix)
}

fn validate_layout(p: &HostPrefix) -> Result<(), PayloadError> {
    match p.layout() {
        PayloadLayout::Solar
        | PayloadLayout::Exaone
        | PayloadLayout::Motif3
        | PayloadLayout::Dots3
        | PayloadLayout::Step37
        | PayloadLayout::Ling3Vl
        | PayloadLayout::Inkling
        | PayloadLayout::Mimo2
        | PayloadLayout::Naive
        | PayloadLayout::IQuestQ1
        | PayloadLayout::Ling31Vq
        | PayloadLayout::BeamVq
        | PayloadLayout::Axk2Vq
        | PayloadLayout::K2hVq => {
            if p.fields[12] != p.fields[7] {
                return Err(err("session payload token count does not match live rows"));
            }
        }
        // Word 12: the first of the draft context's rows.
        PayloadLayout::Ling33Vq => {
            if p.fields[8] > 1 || p.fields[12] > p.fields[7] {
                return Err(err("invalid Ling-3.3 session payload"));
            }
        }
        PayloadLayout::NemochonkVq => {
            let shape = &crate::shape::SHAPE_NEMOCHONK_VQ;
            let h = &p.fields;
            if p.version() != VERSION
                || p.tokens.is_empty()
                || p.token_count() > p.ctx()
                || p.ctx() > NEMOCHONK_CTX_MAX
                || h[3] == 0
                || h[3] > p.ctx()
                || h[4] != shape.n_layer
                || !matches!(h[6], 40 | 41)
                || h[7] != h[12]
                || h[8] != 132
                || h[9] != 528
                || h[10] != shape.n_embd
                || h[11] != shape.n_vocab
                || p.tokens.iter().any(|&token| token >= shape.n_vocab)
            {
                return Err(err("invalid NemoChonk session payload prefix"));
            }
        }
        PayloadLayout::Glm54Vq => {
            let shape = &crate::shape::SHAPE_GLM54_VQ;
            let h = &p.fields;
            // h[3] counts the states the predictor has yet to read.
            if p.version() != VERSION
                || p.tokens.is_empty()
                || p.token_count() > p.ctx()
                || p.ctx() > GLM54_CTX_MAX
                || h[3] > 4
                || h[4] != shape.n_layer + u32::from(h[3] != 0)
                || h[6] != 128
                || h[7] != h[12]
                || h[8..12] != [132, 656, 4096, shape.n_vocab]
                || p.tokens.iter().any(|&token| token >= shape.n_vocab)
            {
                return Err(err("invalid GLM-5.4 session payload prefix"));
            }
        }
        PayloadLayout::Xing41Vq => {
            let h = &p.fields;
            if p.version() != VERSION
                || p.tokens.is_empty()
                || p.token_count() > p.ctx()
                || p.ctx() > 1_048_576
                || h[3] == 0
                || h[3] > p.ctx().min(196_608)
                || h[4] != 45
                || h[6] > 1
                || h[8..12] != [132, 656, 4096, 131072]
                || h[12] != p.token_count()
                || p.tokens.iter().any(|&token| token >= h[11])
            {
                return Err(err("invalid Xing session payload prefix"));
            }
        }
        layout @ (PayloadLayout::Hy4 | PayloadLayout::Ernie55Vq) => {
            let (ctx, chunk, layers, window, vocab, message) = if layout == PayloadLayout::Hy4 {
                (
                    crate::hy4::CONTEXT,
                    crate::hy4::PREFILL_MAX,
                    42,
                    512,
                    120832,
                    "invalid Hy4 session payload prefix",
                )
            } else {
                (
                    1_048_576,
                    2048,
                    43,
                    128,
                    201216,
                    "invalid ERNIE session payload prefix",
                )
            };
            let h = &p.fields;
            if p.version() != VERSION
                || p.tokens.is_empty()
                || p.token_count() > p.ctx()
                || p.ctx() > ctx
                || h[3] == 0
                || h[3] > p.ctx().min(chunk)
                || h[4] != layers
                || h[6] > 1
                || h[8..12] != [0, 4, window, vocab]
                || h[12] != p.token_count()
                || p.tokens.len() != p.token_count() as usize
                || p.tokens.iter().any(|&t| t >= h[11])
            {
                return Err(err(message));
            }
        }
        PayloadLayout::MinimaxVq => {
            // MMX2 word 8 counts only committed draft-context rows. The
            // native codec owns the exact tensor lengths and wrapped spans.
            if p.version() != VERSION
                || p.ctx() == 0
                || p.tokens.is_empty()
                || p.token_count() as usize != p.tokens.len()
                || p.token_count() > p.ctx()
                || p.fields[12] != p.token_count()
                || p.fields[8] > p.token_count().min(MINIMAX_DRAFT_WINDOW)
                || (p.fields[5] == LAYOUT_MINIMAX && p.fields[8] != 0)
            {
                return Err(err("invalid MiniMax session payload prefix"));
            }
            if p.tokens
                .iter()
                .any(|&token| token >= p.fields[11] || token > i32::MAX as u32)
            {
                return Err(err("invalid MiniMax session payload token"));
            }
        }
        PayloadLayout::Glm53 | PayloadLayout::Glm53Vq => {
            // Native owns the tensor tail and MTP cursor checks. Word 12 is
            // state bytes; the host validates only the serialized timeline.
            if p.version() != VERSION
                || p.ctx() == 0
                || p.tokens.is_empty()
                || p.token_count() as usize != p.tokens.len()
                || p.token_count() > p.ctx()
            {
                return Err(err("invalid GLM session payload prefix"));
            }
            if p.tokens
                .iter()
                .any(|&token| token >= p.fields[11] || token > i32::MAX as u32)
            {
                return Err(err("invalid GLM session payload token"));
            }
        }
        // Gemma-4 word 12 is reserved (zero). Words 8/9/10 describe the two
        // KV layouts and the native reader re-derives them from its geometry,
        // so the host validates only the serialized timeline.
        PayloadLayout::Gemma4Vq => {
            if p.version() != VERSION
                || p.ctx() == 0
                || p.tokens.is_empty()
                || p.token_count() as usize != p.tokens.len()
                || p.token_count() > p.ctx()
                || p.fields[12] != 0
            {
                return Err(err("invalid Gemma-4 session payload prefix"));
            }
            if p.tokens
                .iter()
                .any(|&token| token >= p.fields[11] || token > i32::MAX as u32)
            {
                return Err(err("invalid Gemma-4 session payload token"));
            }
        }
        PayloadLayout::Inkling2Vq => {
            // Native owns the tensor lengths, the wrapped ring spans and the
            // draft rows' fit into the open's rings.
            if p.version() != VERSION
                || p.ctx() == 0
                || p.tokens.is_empty()
                || p.token_count() as usize != p.tokens.len()
                || p.token_count() > p.ctx()
                || p.fields[12] != p.token_count()
                || p.fields[8] > p.token_count()
                || p.fields[9] > p.token_count()
                || (p.fields[5] == LAYOUT_INKLING2 && (p.fields[8] | p.fields[9]) != 0)
            {
                return Err(err("invalid Inkling-2 session payload prefix"));
            }
            if p.tokens
                .iter()
                .any(|&token| token >= p.fields[11] || token > i32::MAX as u32)
            {
                return Err(err("invalid Inkling-2 session payload token"));
            }
        }
        // QWN3 word 12 is the PLE convolution byte count, not live rows.
        PayloadLayout::DeepSeek | PayloadLayout::Qwen4Exp => {}
    }
    Ok(())
}

#[test]
fn mimo_payload_magic_is_mimo() {
    let mut fields = [0u32; U32_FIELDS];
    fields[5] = LAYOUT_MIMO2;
    assert_eq!(PayloadLayout::from_fields(&fields), PayloadLayout::Mimo2);
    fields[5] = LAYOUT_MIMO2_FP8;
    assert_eq!(PayloadLayout::from_fields(&fields), PayloadLayout::Mimo2);
    assert_eq!(PayloadLayout::Mimo2.family(), ModelFamily::Mimo2);
}

#[test]
fn dots3_mtp_prefix_identity() {
    let prefix = HostPrefix {
        fields: [
            MAGIC,
            VERSION,
            1024,
            64,
            47,
            0x4d33_5444,
            0,
            3,
            0,
            0,
            0,
            0,
            3,
        ],
        tokens: vec![10, 20, 30],
    };
    let mut file = std::io::Cursor::new(prefix.encode());
    let restored = read_prefix_range(
        &mut file,
        0,
        prefix.prefix_len() as u64,
        ModelFamily::Dots3Note,
        1024,
    )
    .unwrap();
    assert_eq!(restored.layout(), PayloadLayout::Dots3);
    assert_eq!(restored.tokens, prefix.tokens);
}

#[test]
fn inkling_prefix_identity() {
    let prefix = HostPrefix {
        fields: [
            MAGIC,
            VERSION,
            1024,
            64,
            42,
            0x334c_4b49,
            4096,
            3,
            0,
            1024,
            512,
            200058,
            3,
        ],
        tokens: vec![10, 20, 30],
    };
    let mut file = std::io::Cursor::new(prefix.encode());
    let restored = read_prefix_range(
        &mut file,
        0,
        prefix.prefix_len() as u64,
        ModelFamily::Inkling,
        1024,
    )
    .unwrap();
    assert_eq!(restored.layout().family(), ModelFamily::Inkling);
    assert_eq!(restored.tokens, prefix.tokens);
}

pub fn tail(bytes: &[u8]) -> Result<&[u8], PayloadError> {
    let p = parse_prefix(bytes)?;
    Ok(&bytes[p.prefix_len()..])
}

impl SessionLedger {
    pub fn apply_payload(&mut self, prefix: &HostPrefix) -> Result<(), PayloadError> {
        if prefix.layout().family() != self.family {
            return Err(err(
                "session payload was written for a different model family",
            ));
        }
        let layout = prefix.layout();
        if matches!(
            layout,
            PayloadLayout::Glm53
                | PayloadLayout::Glm53Vq
                | PayloadLayout::MinimaxVq
                | PayloadLayout::Inkling2Vq
                | PayloadLayout::Hy4
                | PayloadLayout::Ernie55Vq
                | PayloadLayout::Xing41Vq
                | PayloadLayout::NemochonkVq
                | PayloadLayout::Glm54Vq
        ) {
            validate_layout(prefix)?;
        }
        if layout.exceeds_context(prefix.tokens.len(), self.ctx)
            || layout.incompatible_ctx(prefix.ctx(), self.ctx)
        {
            return Err(err(if layout == PayloadLayout::Glm53Vq {
                "VQ session payload has incompatible context or indexer regime"
            } else {
                "session payload exceeds context"
            }));
        }
        let tokens: Vec<i32> = prefix.tokens.iter().map(|&t| t as i32).collect();
        self.replace_checkpoint(&tokens);
        Ok(())
    }
}

fn fixture_deepseek() -> HostPrefix {
    HostPrefix {
        fields: [
            MAGIC, VERSION, 8192, 64, 8192, 512, 2048, 3, 61, 128, 64, 129280, 3,
        ],
        tokens: vec![10, 20, 30],
    }
}

fn fixture_cpu() -> HostPrefix {
    HostPrefix {
        fields: [
            MAGIC, VERSION, 8192, 64, 8192, 8192, 2048, 2, 61, 128, 64, 129280, 2,
        ],
        tokens: vec![1, 2],
    }
}

fn fixture_solar() -> HostPrefix {
    HostPrefix {
        fields: [
            MAGIC,
            VERSION,
            4096,
            1,
            4096,
            LAYOUT_SOLAR,
            1000,
            2,
            48,
            256,
            12,
            200064,
            2,
        ],
        tokens: vec![7, 8],
    }
}

fn fixture_exaone() -> HostPrefix {
    HostPrefix {
        fields: [
            MAGIC,
            VERSION,
            8192,
            64,
            48,
            LAYOUT_EXAONE,
            512,
            2,
            49,
            128,
            128,
            153088,
            2,
        ],
        tokens: vec![1, 2],
    }
}

fn fixture_motif3() -> HostPrefix {
    HostPrefix {
        fields: [
            MAGIC,
            VERSION,
            8192,
            2048,
            512,
            LAYOUT_MOTIF3,
            1024,
            2,
            53,
            64,
            128,
            151936,
            2,
        ],
        tokens: vec![3, 4],
    }
}

fn fixture_dots3() -> HostPrefix {
    HostPrefix {
        fields: [
            MAGIC,
            VERSION,
            8192,
            2048,
            512,
            LAYOUT_DOTS3,
            1024,
            2,
            46,
            64,
            128,
            152064,
            2,
        ],
        tokens: vec![5, 6],
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2 + 1);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s.push('\n');
    s
}

fn inspect_text(p: &HostPrefix) -> String {
    format!(
        "layout={} version={} ctx={} ntok={} prefix={}\ntokens={}\n",
        p.layout().oracle_name(),
        p.version(),
        p.ctx(),
        p.token_count(),
        p.prefix_len(),
        p.tokens
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn parse_hex(s: &str) -> Result<Vec<u8>, PayloadError> {
    let raw: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if raw.len() % 2 != 0 {
        return Err(err("truncated session payload"));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let hi = hex_nibble(bytes[i])?;
        let lo = hex_nibble(bytes[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, PayloadError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(err("truncated session payload")),
    }
}

fn flip_magic(mut bytes: Vec<u8>) -> Vec<u8> {
    if !bytes.is_empty() {
        bytes[0] ^= 0xff;
    }
    bytes
}

fn set_version(mut bytes: Vec<u8>, v: u32) -> Vec<u8> {
    if bytes.len() >= 8 {
        bytes[4..8].copy_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Tape matching `tests/parity/payload_c_oracle`.
pub fn dump_script(name: &str) -> String {
    match name {
        "encode-deepseek" => hex(&fixture_deepseek().encode()),
        "encode-cpu" => hex(&fixture_cpu().encode()),
        "encode-solar" => hex(&fixture_solar().encode()),
        "encode-exaone" => hex(&fixture_exaone().encode()),
        "encode-motif3" => hex(&fixture_motif3().encode()),
        "encode-dots3" => hex(&fixture_dots3().encode()),
        "inspect-deepseek" => inspect_text(&fixture_deepseek()),
        "inspect-solar" => inspect_text(&fixture_solar()),
        "inspect-exaone" => inspect_text(&fixture_exaone()),
        "inspect-motif3" => inspect_text(&fixture_motif3()),
        "inspect-dots3" => inspect_text(&fixture_dots3()),
        "tail-offset" => format!("prefix={}\n", fixture_deepseek().prefix_len()),
        "reject-trunc" => match parse_prefix(&[0u8; 10]) {
            Ok(_) => "ok\n".into(),
            Err(e) => format!("ERROR {}\n", e.message),
        },
        "reject-magic" => match parse_prefix(&flip_magic(fixture_deepseek().encode())) {
            Ok(_) => "ok\n".into(),
            Err(e) => format!("ERROR {}\n", e.message),
        },
        "reject-version-0" => match parse_prefix(&set_version(fixture_deepseek().encode(), 0)) {
            Ok(_) => "ok\n".into(),
            Err(e) => format!("ERROR {}\n", e.message),
        },
        "reject-version-4" => match parse_prefix(&set_version(fixture_deepseek().encode(), 4)) {
            Ok(_) => "ok\n".into(),
            Err(e) => format!("ERROR {}\n", e.message),
        },
        "apply-deepseek" => {
            let p = fixture_deepseek();
            let mut host = SessionLedger::new(
                ModelFamily::DeepSeek4,
                crate::session::SessionBackend::Cuda,
                8192,
                64,
            );
            match host.apply_payload(&p) {
                Ok(()) => format!(
                    "APPLY valid={} pos={} tokens={}\n",
                    u32::from(host.valid),
                    host.pos(),
                    host.tokens()
                        .iter()
                        .map(|t| t.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                ),
                Err(e) => format!("ERROR {}\n", e.message),
            }
        }
        "apply-family-miss" => {
            let p = fixture_solar();
            let mut host = SessionLedger::new(
                ModelFamily::DeepSeek4,
                crate::session::SessionBackend::Cuda,
                8192,
                64,
            );
            match host.apply_payload(&p) {
                Ok(()) => "ok\n".into(),
                Err(e) => format!("ERROR {}\n", e.message),
            }
        }
        _ => "ERROR unknown-script\n".into(),
    }
}

pub fn dump_cmd(cmd: &str, args: &[&str]) -> String {
    if cmd == "inspect" {
        if let Some(hexs) = args.first() {
            return match parse_hex(hexs).and_then(|b| parse_prefix(&b)) {
                Ok(p) => inspect_text(&p),
                Err(e) => format!("ERROR {}\n", e.message),
            };
        }
    }
    dump_script(cmd)
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Seek};

    use super::*;

    #[test]
    fn a_record_names_its_tokens() {
        let path = std::env::temp_dir().join(format!("ds4-record-tokens-{}", std::process::id()));
        let mut fields = [0u32; U32_FIELDS];
        (fields[0], fields[1], fields[7]) = (MAGIC, VERSION, 3);
        let words = fields.iter().chain(&[7, 8, 9]);
        let payload: Vec<u8> = words.flat_map(|word| word.to_le_bytes()).collect();
        let bytes = payload.len() as u64;
        std::fs::write(&path, [b"text".as_slice(), &payload, b"state"].concat()).unwrap();

        assert_eq!(record_tokens(&path, 4, bytes + 5).unwrap(), [7, 8, 9]);
        // A payload shorter than its tokens, and one that starts elsewhere.
        assert!(record_tokens(&path, 4, bytes - 1).is_err());
        assert!(record_tokens(&path, 0, bytes).is_err());
        std::fs::remove_file(path).unwrap();
    }

    fn glm_prefix(tag: [u8; 4]) -> HostPrefix {
        HostPrefix {
            // Native GLC5/GCM5 word 12 is state bytes, not a row count.
            fields: [
                MAGIC,
                VERSION,
                8192,
                512,
                11,
                u32::from_le_bytes(tag),
                1024,
                3,
                45,
                4,
                128,
                154880,
                156053504,
            ],
            tokens: vec![7, 8, 9],
        }
    }

    #[test]
    fn vq_prefix_identity() {
        let prefix = glm_prefix(*b"GVQ1");
        assert_eq!(prefix.layout().family(), ModelFamily::Glm53Vq);
        let bytes = prefix.encode();
        let parsed = read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64,
            ModelFamily::Glm53Vq,
            8192,
        )
        .unwrap();
        let mut host = SessionLedger::new(
            ModelFamily::Glm53Vq,
            crate::session::SessionBackend::Cuda,
            8192,
            128,
        );
        host.apply_payload(&parsed).unwrap();
        assert_eq!(host.tokens(), &[7, 8, 9]);
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64,
            ModelFamily::Glm53,
            8192,
        )
        .is_err());
        let mut bad = prefix.clone();
        bad.tokens[0] = bad.fields[11];
        assert!(parse_prefix(&bad.encode()).is_err());
        assert!(host.apply_payload(&bad).is_err());
        assert_eq!(host.tokens(), &[7, 8, 9]);
    }

    // Ling-3.3 has one rope table up to 1M, so a snapshot moves between
    // contexts, and between sessions that draft and that do not.
    #[test]
    fn ling33_prefix_identity() {
        let tag = u32::from_le_bytes(*b"LG33");
        let mut prefix = HostPrefix {
            fields: [
                MAGIC, VERSION, 1048576, 4096, 72, tag, 289177600, 3, 1, 576, 9, 157184, 0,
            ],
            tokens: vec![7, 8, 9],
        };
        assert_eq!(prefix.layout(), PayloadLayout::Ling33Vq);
        let read = |p: &HostPrefix| {
            let bytes = p.encode();
            let len = bytes.len() as u64;
            read_prefix_range(
                &mut Cursor::new(&bytes),
                0,
                len,
                ModelFamily::Ling31Vq,
                262144,
            )
        };
        assert_eq!(read(&prefix).unwrap().tokens, [7, 8, 9]);
        prefix.fields[12] = 4;
        assert!(read(&prefix).is_err());
        prefix.fields[12] = 0;
        prefix.fields[8] = 2;
        assert!(read(&prefix).is_err());
    }

    #[test]
    fn ling31_prefix_identity() {
        // Native LG31 header: ctx, row cap, layers, tag, state bytes, n, MTP,
        // latent row width, MLA layers, vocab, live rows (= n).
        let prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                262144,
                512,
                72,
                u32::from_le_bytes(*b"LG31"),
                288_997_376,
                3,
                0,
                576,
                9,
                157184,
                3,
            ],
            tokens: vec![7, 8, 9],
        };
        assert_eq!(prefix.layout().family(), ModelFamily::Ling31Vq);
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        // Native restores into any context that holds the rows, full ones too.
        assert_eq!(
            read(&prefix, ModelFamily::Ling31Vq, 3).unwrap().tokens,
            [7, 8, 9]
        );
        assert!(read(&prefix, ModelFamily::Ling31Vq, 2).is_err());
        assert!(read(&prefix, ModelFamily::Ling3Vl, 262144).is_err());
        // Rope keys never cross the YaRN boundary (factor 1 vs 4).
        assert!(read(&prefix, ModelFamily::Ling31Vq, 262145).is_err());
        let mut yarn = prefix.clone();
        yarn.fields[2] = 524288;
        assert!(read(&yarn, ModelFamily::Ling31Vq, 262144).is_err());
        assert!(read(&yarn, ModelFamily::Ling31Vq, 1048576).is_ok());
        let mut bad = prefix.clone();
        bad.fields[12] = 2;
        assert!(read(&bad, ModelFamily::Ling31Vq, 262144).is_err());
        // FP8 latent rows carry their own tag.
        let mut fp8 = prefix.clone();
        fp8.fields[5] = u32::from_le_bytes(*b"LG3F");
        assert_eq!(fp8.layout().family(), ModelFamily::Ling31Vq);
        assert_eq!(
            read(&fp8, ModelFamily::Ling31Vq, 3).unwrap().tokens,
            vec![7, 8, 9]
        );
    }

    #[test]
    fn beam_prefix_identity() {
        // Native BEM1 header: ctx, row cap, layers, tag, kept window rows, n,
        // 0, full row bytes, full layers, vocab, live rows (= n).
        let prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                1048576,
                2048,
                52,
                u32::from_le_bytes(*b"BEM1"),
                3,
                3,
                0,
                2080,
                9,
                151936,
                3,
            ],
            tokens: vec![7, 8, 9],
        };
        assert_eq!(prefix.layout().family(), ModelFamily::BeamVq);
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        assert_eq!(
            read(&prefix, ModelFamily::BeamVq, 3).unwrap().tokens,
            [7, 8, 9]
        );
        assert!(read(&prefix, ModelFamily::BeamVq, 2).is_err());
        assert!(read(&prefix, ModelFamily::Ling31Vq, 1048576).is_err());
        let mut bad = prefix.clone();
        bad.fields[12] = 2;
        assert!(read(&bad, ModelFamily::BeamVq, 1048576).is_err());
    }

    #[test]
    fn xing41_disk_prefix() {
        let mut p = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                4096,
                4096,
                45,
                LAYOUT_XING41,
                0,
                3,
                132,
                656,
                4096,
                131072,
                3,
            ],
            tokens: vec![7, 8, 131071],
        };
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        for draft in [0, 1] {
            p.fields[6] = draft;
            assert_eq!(read(&p, ModelFamily::Xing41Vq, 3).unwrap().tokens, p.tokens);
        }
        assert!(read(&p, ModelFamily::DeepSeek4, 4096).is_err());
        assert!(read(&p, ModelFamily::Xing41Vq, 2).is_err());
        for (word, value) in [(3, 4097), (4, 46), (6, 2), (8, 128), (9, 512), (12, 4)] {
            let mut bad = p.clone();
            bad.fields[word] = value;
            assert!(read(&bad, ModelFamily::Xing41Vq, 4096).is_err());
        }
    }

    #[test]
    fn glm54_disk_prefix() {
        let p = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                4096,
                3,
                79,
                LAYOUT_GLM54,
                128,
                3,
                132,
                656,
                4096,
                154_880,
                3,
            ],
            tokens: vec![1, 3, 154_879],
        };
        let read = |p: &HostPrefix, ctx| {
            let bytes = p.encode();
            let end = bytes.len() as u64;
            read_prefix_range(&mut Cursor::new(&bytes), 0, end, ModelFamily::Glm54Vq, ctx)
        };
        assert_eq!(read(&p, 3).unwrap().tokens, p.tokens);
        assert!(read(&p, 2).is_err());
        let mut plain = p.clone();
        plain.fields[3] = 0;
        plain.fields[4] = 78;
        assert!(read(&plain, 4096).is_ok());
        for field in [3, 4, 6, 7, 8, 9, 10, 11, 12] {
            let mut corrupt = p.clone();
            corrupt.fields[field] = 0;
            assert!(read(&corrupt, 4096).is_err(), "field {field}");
        }
    }

    #[test]
    fn nemochonk_disk_prefix() {
        let p = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                4096,
                4096,
                92,
                LAYOUT_NEMOCHONK,
                40,
                3,
                132,
                528,
                5632,
                262_144,
                3,
            ],
            tokens: vec![1, 3, 262_143],
        };
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        let family = ModelFamily::NemochonkVq;
        assert_eq!(read(&p, family, 3).unwrap().tokens, p.tokens);
        assert!(read(&p, family, 2).is_err());
        assert!(read(&p, ModelFamily::Xing41Vq, 4096).is_err());
        for field in [3, 4, 6, 7, 8, 9, 10, 11, 12] {
            let mut corrupt = p.clone();
            corrupt.fields[field] = 0;
            assert!(read(&corrupt, family, 4096).is_err(), "field {field}");
        }
        // The ring is an operator setting: any size up to the saved context.
        let mut ring = p.clone();
        ring.fields[2] = 16_384;
        assert!(read(&ring, family, 4096).is_ok());
        ring.fields[3] = 16_385;
        assert!(read(&ring, family, 4096).is_err());
        let mut bad = p.clone();
        bad.tokens[2] = 262_144;
        assert!(read(&bad, family, 4096).is_err());
        bad = p.clone();
        bad.fields[2] = NEMOCHONK_CTX_MAX + 1;
        assert!(read(&bad, family, 4096).is_err());
    }

    #[test]
    fn ernie55_disk_prefix() {
        let mut p = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                4096,
                512,
                43,
                u32::from_le_bytes(*b"ER51"),
                0,
                3,
                0,
                4,
                128,
                201216,
                3,
            ],
            tokens: vec![7, 8, 201215],
        };
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        for draft in [0, 1] {
            p.fields[6] = draft;
            assert_eq!(
                read(&p, ModelFamily::Ernie55Vq, 3).unwrap().tokens,
                p.tokens
            );
        }
        assert!(read(&p, ModelFamily::Ernie55Vq, 2).is_err());
        assert!(read(&p, ModelFamily::DeepSeek4, 4096).is_err());
        for (word, value) in [
            (2, 2),
            (3, 2049),
            (4, 42),
            (6, 2),
            (8, 1),
            (9, 3),
            (10, 127),
            (11, 1),
            (12, 2),
        ] {
            let mut damaged = p.clone();
            damaged.fields[word] = value;
            assert!(
                read(&damaged, ModelFamily::Ernie55Vq, 4096).is_err(),
                "header word {word}"
            );
        }
    }

    #[test]
    fn hy4_prefix_identity() {
        let mut prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                4096,
                512,
                42,
                u32::from_le_bytes(*b"HYF1"),
                1,
                3,
                0,
                4,
                512,
                120832,
                3,
            ],
            tokens: vec![7, 8, 9],
        };
        let read = |p: &HostPrefix, family| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, 3)
        };
        assert_eq!(
            read(&prefix, ModelFamily::Hy4).unwrap().tokens,
            prefix.tokens
        );
        assert!(read(&prefix, ModelFamily::DeepSeek4).is_err());
        prefix.fields[6] = 2;
        assert!(read(&prefix, ModelFamily::Hy4).is_err());
    }

    #[test]
    fn axk2_prefix_identity() {
        // Native AXK1 header: ctx, row cap, layers, tag, 0, n, 0, latent
        // and index-key row bytes, layers with an indexer, vocab, live rows.
        let prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                262144,
                2048,
                61,
                u32::from_le_bytes(*b"AXK1"),
                0,
                3,
                0,
                641,
                61,
                163840,
                3,
            ],
            tokens: vec![7, 8, 9],
        };
        assert_eq!(prefix.layout().family(), ModelFamily::Axk2Vq);
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        assert_eq!(
            read(&prefix, ModelFamily::Axk2Vq, 3).unwrap().tokens,
            [7, 8, 9]
        );
        assert!(read(&prefix, ModelFamily::Axk2Vq, 2).is_err());
        assert!(read(&prefix, ModelFamily::BeamVq, 262144).is_err());
        let mut bad = prefix.clone();
        bad.fields[12] = 2;
        assert!(read(&bad, ModelFamily::Axk2Vq, 262144).is_err());
    }

    #[test]
    fn k2h_prefix_identity() {
        // Native K2H1 header: ctx, row cap, layers, tag, 0, n, 0, K/V block
        // bytes, layers, vocab, live rows.
        let prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                524_288,
                2048,
                61,
                u32::from_le_bytes(*b"K2H1"),
                0,
                3,
                0,
                147_456,
                61,
                250_624,
                3,
            ],
            tokens: vec![7, 8, 9],
        };
        assert_eq!(prefix.layout().family(), ModelFamily::K2hVq);
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        assert_eq!(
            read(&prefix, ModelFamily::K2hVq, 3).unwrap().tokens,
            [7, 8, 9]
        );
        assert!(read(&prefix, ModelFamily::K2hVq, 2).is_err());
        assert!(read(&prefix, ModelFamily::Axk2Vq, 524_288).is_err());
        let mut bad = prefix.clone();
        bad.fields[12] = 2;
        assert!(read(&bad, ModelFamily::K2hVq, 524_288).is_err());
    }

    #[test]
    fn minimax_prefix_identity() {
        // Native MMX1 header: ctx, row cap, layers, tag, blocks, n, 0, FP4
        // row bytes, K/V page bytes, vocab, live rows (= n).
        let prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                1048576,
                2048,
                60,
                u32::from_le_bytes(*b"MMX1"),
                1,
                3,
                0,
                72,
                18432,
                200064,
                3,
            ],
            tokens: vec![7, 8, 9],
        };
        assert_eq!(prefix.layout().family(), ModelFamily::MinimaxVq);
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        assert_eq!(
            read(&prefix, ModelFamily::MinimaxVq, 3).unwrap().tokens,
            [7, 8, 9]
        );
        assert!(read(&prefix, ModelFamily::MinimaxVq, 2).is_err());
        assert!(read(&prefix, ModelFamily::BeamVq, 1048576).is_err());
        let mut bad = prefix.clone();
        bad.fields[12] = 2;
        assert!(read(&bad, ModelFamily::MinimaxVq, 1048576).is_err());

        for (tag, rows, valid) in [
            (LAYOUT_MINIMAX, 0, true),
            (LAYOUT_MINIMAX, 1, false),
            (LAYOUT_MINIMAX_DRAFT, 0, true),
            (LAYOUT_MINIMAX_DRAFT, 2, true),
            (LAYOUT_MINIMAX_DRAFT, 3, true),
            (LAYOUT_MINIMAX_DRAFT, 4, false),
        ] {
            let mut p = prefix.clone();
            p.fields[5] = tag;
            p.fields[8] = rows;
            assert_eq!(p.layout(), PayloadLayout::MinimaxVq);
            assert_eq!(read(&p, ModelFamily::MinimaxVq, 3).is_ok(), valid);
            let mut host = SessionLedger::new(
                ModelFamily::MinimaxVq,
                crate::session::SessionBackend::Cuda,
                3,
                1,
            );
            assert_eq!(host.apply_payload(&p).is_ok(), valid);
        }
        let mut full = prefix.clone();
        full.fields[5] = LAYOUT_MINIMAX_DRAFT;
        full.fields[7] = MINIMAX_DRAFT_WINDOW + 1;
        full.fields[12] = full.fields[7];
        full.tokens = vec![7; full.fields[7] as usize];
        for rows in [0, 1, MINIMAX_DRAFT_WINDOW, MINIMAX_DRAFT_WINDOW + 1] {
            full.fields[8] = rows;
            assert_eq!(
                read(&full, ModelFamily::MinimaxVq, 1048576).is_ok(),
                rows <= MINIMAX_DRAFT_WINDOW
            );
        }
        for token in [200064, u32::MAX] {
            let mut bad = prefix.clone();
            bad.tokens[0] = token;
            assert!(read(&bad, ModelFamily::MinimaxVq, 1048576).is_err());
        }
    }

    #[test]
    fn inkling2_prefix_identity() {
        // Native IK21 header: ctx, row cap, layers, tag, blocks, n, draft
        // rows (local, global), block bytes, vocab, live rows (= n).
        let prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                1048576,
                2048,
                48,
                LAYOUT_INKLING2,
                1,
                3,
                0,
                0,
                147456,
                201024,
                3,
            ],
            tokens: vec![7, 8, 9],
        };
        assert_eq!(prefix.layout().family(), ModelFamily::Inkling2Vq);
        let read = |p: &HostPrefix, family, ctx| {
            let bytes = p.encode();
            read_prefix_range(&mut Cursor::new(&bytes), 0, bytes.len() as u64, family, ctx)
        };
        assert_eq!(
            read(&prefix, ModelFamily::Inkling2Vq, 3).unwrap().tokens,
            [7, 8, 9]
        );
        assert!(read(&prefix, ModelFamily::Inkling2Vq, 2).is_err());
        assert!(read(&prefix, ModelFamily::MinimaxVq, 1048576).is_err());
        let mut bad = prefix.clone();
        bad.fields[12] = 2;
        assert!(read(&bad, ModelFamily::Inkling2Vq, 1048576).is_err());

        // IK21 carries no draft rows; IK22 at most n per kind.
        for (tag, local, global, valid) in [
            (LAYOUT_INKLING2, 0, 0, true),
            (LAYOUT_INKLING2, 1, 0, false),
            (LAYOUT_INKLING2, 0, 1, false),
            (LAYOUT_INKLING2_DRAFT, 0, 0, true),
            (LAYOUT_INKLING2_DRAFT, 3, 3, true),
            (LAYOUT_INKLING2_DRAFT, 4, 3, false),
            (LAYOUT_INKLING2_DRAFT, 3, 4, false),
        ] {
            let mut p = prefix.clone();
            p.fields[5] = tag;
            p.fields[8] = local;
            p.fields[9] = global;
            assert_eq!(p.layout(), PayloadLayout::Inkling2Vq);
            assert_eq!(read(&p, ModelFamily::Inkling2Vq, 3).is_ok(), valid);
            let mut host = SessionLedger::new(
                ModelFamily::Inkling2Vq,
                crate::session::SessionBackend::Cuda,
                3,
                1,
            );
            assert_eq!(host.apply_payload(&p).is_ok(), valid);
        }
        for token in [201024, u32::MAX] {
            let mut bad = prefix.clone();
            bad.tokens[0] = token;
            assert!(read(&bad, ModelFamily::Inkling2Vq, 1048576).is_err());
        }
    }

    #[test]
    fn vq_prefix_regime() {
        // A dense-only session never built the pools needed above 2K.
        for (saved, ctx, valid) in [
            (1024, 2048, true),
            (2048, 2048, true),
            (2048, 2049, false),
            (2048, 8192, false),
            (4096, 8192, true),
            (8192, 8192, true),
            (8192, 4096, false),
            (8192, 0, false),
        ] {
            let mut prefix = glm_prefix(*b"GVQ1");
            prefix.fields[2] = saved;
            let bytes = prefix.encode();
            assert_eq!(
                read_prefix_range(
                    &mut Cursor::new(&bytes),
                    0,
                    bytes.len() as u64,
                    ModelFamily::Glm53Vq,
                    ctx,
                )
                .is_ok(),
                valid,
                "saved={saved}, ctx={ctx}"
            );
            let mut host = SessionLedger::new(
                ModelFamily::Glm53Vq,
                crate::session::SessionBackend::Cuda,
                ctx,
                128,
            );
            assert_eq!(host.apply_payload(&prefix).is_ok(), valid);
        }
    }

    #[test]
    fn glm_prefix_tags() {
        for tag in [*b"GLC5", *b"GCM5", *b"GLE5", *b"GEM5"] {
            let prefix = glm_prefix(tag);
            assert_eq!(prefix.layout().family(), ModelFamily::Glm53);
            let bytes = prefix.encode();
            let parsed = read_prefix_range(
                &mut Cursor::new(&bytes),
                0,
                bytes.len() as u64,
                ModelFamily::Glm53,
                8192,
            )
            .unwrap();
            assert_eq!(parsed, prefix);
            let mut host = SessionLedger::new(
                ModelFamily::Glm53,
                crate::session::SessionBackend::Cuda,
                8192,
                128,
            );
            host.apply_payload(&parsed).unwrap();
            assert_eq!(host.tokens(), &[7, 8, 9]);
        }
    }

    #[test]
    fn glm_prefix_bounds() {
        let mut prefix = glm_prefix(*b"GLC5");
        prefix.fields[2] = 3;
        let bytes = prefix.encode();
        for ctx in [3, 4] {
            read_prefix_range(
                &mut Cursor::new(&bytes),
                0,
                bytes.len() as u64,
                ModelFamily::Glm53,
                ctx,
            )
            .unwrap();
            let mut host = SessionLedger::new(
                ModelFamily::Glm53,
                crate::session::SessionBackend::Cuda,
                ctx,
                128,
            );
            host.apply_payload(&prefix).unwrap();
        }
        for ctx in [2, 0, -1] {
            assert!(read_prefix_range(
                &mut Cursor::new(&bytes),
                0,
                bytes.len() as u64,
                ModelFamily::Glm53,
                ctx
            )
            .is_err());
            let mut host = SessionLedger::new(
                ModelFamily::Glm53,
                crate::session::SessionBackend::Cuda,
                ctx,
                128,
            );
            assert!(host.apply_payload(&prefix).is_err());
        }
        prefix.fields[2] = 8192;
        let bytes = prefix.encode();
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64,
            ModelFamily::Glm53,
            4096
        )
        .is_err());
        let mut host = SessionLedger::new(
            ModelFamily::Glm53,
            crate::session::SessionBackend::Cuda,
            4096,
            128,
        );
        assert!(host.apply_payload(&prefix).is_err());
        for (word, value) in [
            (0, 0),
            (1, 0),
            (1, 2),
            (1, VERSION + 1),
            (2, 0),
            (2, 2),
            (5, u32::from_le_bytes(*b"BAD5")),
            (7, 0),
        ] {
            let mut bad = prefix.clone();
            bad.fields[word] = value;
            assert!(
                read_prefix_range(
                    &mut Cursor::new(bad.encode()),
                    0,
                    bytes.len() as u64,
                    ModelFamily::Glm53,
                    8192
                )
                .is_err(),
                "word={word} value={value}"
            );
        }
        let mut overcount = prefix.clone();
        overcount.fields[7] = u32::MAX;
        assert!(read_prefix_range(
            &mut Cursor::new(overcount.encode()),
            0,
            bytes.len() as u64,
            ModelFamily::Glm53,
            8192
        )
        .is_err());
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64 - 1,
            ModelFamily::Glm53,
            8192
        )
        .is_err());
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64 + 1,
            ModelFamily::Glm53,
            8192
        )
        .is_err());
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            u64::MAX,
            1,
            ModelFamily::Glm53,
            8192
        )
        .is_err());
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            HEADER_BYTES as u64 - 1,
            ModelFamily::Glm53,
            8192
        )
        .is_err());
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64,
            ModelFamily::Qwen4Exp,
            8192
        )
        .is_err());
    }

    #[test]
    fn glm_prefix_tokens() {
        let prefix = glm_prefix(*b"GCM5");
        let mut host = SessionLedger::new(
            ModelFamily::Glm53,
            crate::session::SessionBackend::Cuda,
            8192,
            128,
        );
        host.apply_payload(&prefix).unwrap();
        for token in [prefix.fields[11], u32::MAX] {
            let mut bad = prefix.clone();
            bad.tokens[0] = token;
            assert!(parse_prefix(&bad.encode()).is_err());
            assert!(host.apply_payload(&bad).is_err());
            assert_eq!(host.tokens(), &[7, 8, 9]);
        }
        let mut bad = prefix.clone();
        bad.tokens.pop();
        assert!(host.apply_payload(&bad).is_err());
        assert_eq!(host.tokens(), &[7, 8, 9]);
    }

    #[test]
    fn glm_native_prefixes() {
        let fixtures: &[(&[u8], u32, usize, &str)] = &[
            (
                include_bytes!("../../../tests/fixtures/session-payload/glm53-compact.prefix.bin"),
                8192,
                6147,
                "DS4_GLM53_PAYLOAD_OFF",
            ),
            (
                include_bytes!("../../../tests/fixtures/session-payload/glm53-mtp.prefix.bin"),
                2048,
                204,
                "DS4_GLM53_PAYLOAD_ON",
            ),
        ];
        for &(bytes, ctx, count, source_env) in fixtures {
            let mut cursor = Cursor::new(bytes);
            let prefix = read_prefix_range(
                &mut cursor,
                0,
                bytes.len() as u64,
                ModelFamily::Glm53,
                ctx as i32,
            )
            .unwrap();
            assert_eq!(prefix.tokens.len(), count);
            assert_eq!(prefix.fields[2], ctx);
            assert_eq!(prefix.fields[12], 156053504);
            assert_eq!(prefix.encode(), bytes);
            assert_eq!(cursor.position(), bytes.len() as u64);
            let expected: Vec<i32> = bytes[HEADER_BYTES..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect();
            let mut host = SessionLedger::new(
                ModelFamily::Glm53,
                crate::session::SessionBackend::Cuda,
                ctx as i32,
                128,
            );
            host.apply_payload(&prefix).unwrap();
            assert_eq!(host.tokens(), expected);

            // Optional live evidence consumes only its native prefix, even
            // when the FILE contains a long-context tensor tail.
            if let Some(path) = std::env::var_os(source_env) {
                let mut file = std::fs::File::open(path).unwrap();
                let length = file.metadata().unwrap().len();
                let actual =
                    read_prefix_range(&mut file, 0, length, ModelFamily::Glm53, ctx as i32)
                        .unwrap();
                assert_eq!(actual, prefix);
                assert_eq!(file.stream_position().unwrap(), bytes.len() as u64);
            }
        }
    }

    #[test]
    fn naive_prefix_keeps_family() {
        for magic in [0x3530_4e4e, 0x4430_4e4e] {
            let mut prefix = fixture_deepseek();
            prefix.fields[5] = magic;
            prefix.fields[12] = prefix.fields[7];
            let bytes = prefix.encode();
            let parsed = read_prefix_range(
                &mut Cursor::new(&bytes),
                0,
                bytes.len() as u64,
                ModelFamily::NaiveN05,
                64,
            )
            .unwrap();
            assert_eq!(parsed.layout().family(), ModelFamily::NaiveN05);
            let mut host = SessionLedger::new(
                ModelFamily::NaiveN05,
                crate::session::SessionBackend::Cuda,
                64,
                7,
            );
            host.apply_payload(&parsed).unwrap();
            assert_eq!(host.tokens(), &[10, 20, 30]);
            prefix.fields[12] += 1;
            assert!(parse_prefix(&prefix.encode()).is_err());
        }
    }

    #[test]
    fn qwen_full_context_payload() {
        let mut prefix = fixture_deepseek();
        prefix.fields[2] = 3;
        prefix.fields[5] = LAYOUT_QWEN4EXP;
        prefix.fields[12] = 368_640;
        let bytes = prefix.encode();
        // Both the file reader and host ledger must accept native's full
        // Qwen frontier, while still rejecting an overfull/invalid context.
        for (ctx, expected) in [(3, true), (2, false), (0, false), (-1, false)] {
            let read = read_prefix_range(
                &mut Cursor::new(&bytes),
                0,
                bytes.len() as u64,
                ModelFamily::Qwen4Exp,
                ctx,
            );
            let mut host = SessionLedger::new(
                ModelFamily::Qwen4Exp,
                crate::session::SessionBackend::Cuda,
                ctx,
                3,
            );
            assert_eq!(
                (read.is_ok(), host.apply_payload(&prefix).is_ok()),
                (expected, expected),
                "ctx={ctx}"
            );
        }
        let prefix = fixture_deepseek();
        let bytes = prefix.encode();
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64,
            ModelFamily::DeepSeek4,
            3,
        )
        .is_err());
        let mut host = SessionLedger::new(
            ModelFamily::DeepSeek4,
            crate::session::SessionBackend::Cuda,
            3,
            3,
        );
        assert!(host.apply_payload(&prefix).is_err());
    }

    #[test]
    fn step37_prefix_restores_ledger() {
        // Native "STP3" header: ctx, prefill chunk, 45 layers, tag, 4096-byte
        // KV rows, tokens, MTP flag, kv width, window, vocab, tokens again.
        let prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                4096,
                2048,
                45,
                LAYOUT_STEP37,
                4096,
                3,
                1,
                1024,
                512,
                128_896,
                3,
            ],
            tokens: vec![7, 8, 9],
        };
        let bytes = prefix.encode();
        let parsed = read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64,
            ModelFamily::Step37,
            4096,
        )
        .unwrap();
        assert_eq!(parsed.layout(), PayloadLayout::Step37);
        assert_eq!(parsed.layout().family(), ModelFamily::Step37);
        let mut host = SessionLedger::new(
            ModelFamily::Step37,
            crate::session::SessionBackend::Cuda,
            4096,
            2048,
        );
        host.apply_payload(&parsed).unwrap();
        assert_eq!(host.tokens(), &[7, 8, 9]);

        // Another family must not accept a Step payload, and a Step ledger
        // rejects a payload whose live-row word disagrees with its tokens.
        assert!(read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64,
            ModelFamily::Qwen4Exp,
            4096,
        )
        .is_err());
        let mut mismatched = prefix.clone();
        mismatched.fields[12] = 2;
        assert!(parse_prefix(&mismatched.encode()).is_err());
    }

    #[test]
    fn qwen_fp8_full_ctx_ledger() {
        let mut prefix = fixture_deepseek();
        prefix.fields[2] = prefix.tokens.len() as u32;
        prefix.fields[5] = u32::from_le_bytes(*b"QWF3");
        prefix.fields[12] = 368_640;
        let bytes = prefix.encode();
        let parsed = read_prefix_range(
            &mut Cursor::new(&bytes),
            0,
            bytes.len() as u64,
            ModelFamily::Qwen4Exp,
            prefix.tokens.len() as i32,
        )
        .unwrap();
        assert_eq!(parsed.layout(), PayloadLayout::Qwen4Exp);

        let mut host = SessionLedger::new(
            ModelFamily::Qwen4Exp,
            crate::session::SessionBackend::Cuda,
            prefix.tokens.len() as i32,
            prefix.tokens.len() as u32,
        );
        host.apply_payload(&parsed).unwrap();
        assert_eq!(host.tokens(), &[10, 20, 30]);
    }

    #[test]
    fn qwen_prefix_restores_ledger() {
        // Native QWN3 stores PLE convolution bytes in word 12, not live rows.
        let prefix = HostPrefix {
            fields: [
                MAGIC,
                VERSION,
                2048,
                2048,
                12,
                u32::from_le_bytes(*b"QWN3"),
                2048,
                3,
                48,
                4,
                128,
                248320,
                368_640,
            ],
            tokens: vec![10, 20, 30],
        };
        let mut bytes = vec![0xaa, 0xbb, 0xcc];
        bytes.extend_from_slice(&prefix.encode());
        bytes.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        let length = bytes.len() as u64 - 3;
        let mut cursor = Cursor::new(bytes.clone());
        let parsed =
            read_prefix_range(&mut cursor, 3, length, ModelFamily::Qwen4Exp, 2048).unwrap();
        assert_eq!(parsed, prefix);
        assert_eq!(
            cursor.stream_position().unwrap(),
            3 + prefix.prefix_len() as u64
        );
        assert_eq!(parse_prefix(&prefix.encode()).unwrap(), prefix);
        let mut host = SessionLedger::new(
            ModelFamily::Qwen4Exp,
            crate::session::SessionBackend::Cuda,
            2048,
            2048,
        );
        host.apply_payload(&parsed).unwrap();
        assert_eq!(host.tokens(), &[10, 20, 30]);

        // A valid Qwen prefix must never enter another family's ledger.
        let mut wrong = Cursor::new(bytes.clone());
        assert_eq!(
            read_prefix_range(&mut wrong, 3, length, ModelFamily::DeepSeek4, 2048,)
                .unwrap_err()
                .to_string(),
            "session payload was written for a different model family"
        );
        let mut short = Cursor::new(bytes);
        assert_eq!(
            read_prefix_range(
                &mut short,
                3,
                prefix.prefix_len() as u64 - 1,
                ModelFamily::Qwen4Exp,
                2048,
            )
            .unwrap_err()
            .to_string(),
            "truncated session payload"
        );
    }

    #[test]
    fn range_reader_validates_prefix_without_reading_native_tail() {
        let prefix = fixture_deepseek();
        let mut bytes = vec![0xaa, 0xbb, 0xcc];
        bytes.extend_from_slice(&prefix.encode());
        bytes.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        let range_len = (bytes.len() - 3) as u64;

        let mut cursor = Cursor::new(bytes.clone());
        let parsed =
            read_prefix_range(&mut cursor, 3, range_len, ModelFamily::DeepSeek4, 8192).unwrap();
        assert_eq!(parsed, prefix);
        assert_eq!(
            cursor.stream_position().unwrap(),
            3 + prefix.prefix_len() as u64
        );

        let mut cursor = Cursor::new(bytes.clone());
        let err = read_prefix_range(
            &mut cursor,
            3,
            prefix.prefix_len() as u64 - 1,
            ModelFamily::DeepSeek4,
            8192,
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "truncated session payload");

        let mut cursor = Cursor::new(bytes.clone());
        let err = read_prefix_range(&mut cursor, 3, range_len + 1, ModelFamily::DeepSeek4, 8192)
            .unwrap_err();
        assert_eq!(err.to_string(), "truncated session payload range");

        let mut cursor = Cursor::new(bytes.clone());
        let err =
            read_prefix_range(&mut cursor, u64::MAX, 2, ModelFamily::DeepSeek4, 8192).unwrap_err();
        assert_eq!(err.to_string(), "session payload range overflows");

        let mut cursor = Cursor::new(bytes.clone());
        let err = read_prefix_range(
            &mut cursor,
            3,
            range_len,
            ModelFamily::DeepSeek4,
            prefix.token_count() as i32,
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "session payload exceeds context");

        let mut cursor = Cursor::new(bytes);
        let err = read_prefix_range(&mut cursor, 3, range_len, ModelFamily::SolarOpen2, 8192)
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "session payload was written for a different model family"
        );
        assert_eq!(cursor.stream_position().unwrap(), 3 + HEADER_BYTES as u64);
    }
}
