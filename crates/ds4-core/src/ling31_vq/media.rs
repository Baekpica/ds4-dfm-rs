//! Ling-3.2-flash and Ling-3.3-flash media input, after the official
//! processor (HF processing_bailingmm2.py, image_processing_bailingmm2.py and
//! bailingmm_utils(_video).py at the pinned source revisions):
//!
//! ```text
//! still  decode -> fetch resize (factor 32, <= 16 MiP) -> processor resize
//!        (<= 4 MiP), both Pillow bicubic -> one frame, doubled by the tower
//! video  2 fps, at most `frames` at linspace indices -> OpenCV INTER_CUBIC to
//!        max(total / n * 2, 1.05 min) px -> odd counts repeat the last frame
//! rows   per frame, 16x16 patches in 2x2-block order, (c, y, x) each
//! ```
//!
//! A still and each video frame pair become one run of (H/32)(W/32)
//! placeholders, one tower call each. The two releases differ in their video
//! budgets (`Limits`).

use super::{IMAGE_PAD, VIDEO_PAD, VISION_END, VISION_START};
use crate::{vit_image, Variant};

/// `\n`: the processor writes one after every still's `<|vision_end|>`.
const NEWLINE: i32 = 198;
const PATCH: u32 = 16;
const FACTOR: f64 = 32.0;
/// One frame's patch row: 3 channels x 16 x 16.
pub const PATCH_VALUES: usize = 3 * (PATCH * PATCH) as usize;
/// Patches of the largest frame pair the tower takes (C `L3V_VIT_PATCH_LIMIT`).
const PAIR_PATCHES: f64 = 36_864.0;
const MAX_RATIO: f64 = 200.0;
const IMAGE_MIN_PIXELS: f64 = 4_096.0;
const FETCH_MAX_PIXELS: f64 = 16_777_216.0;
const IMAGE_MAX_PIXELS: f64 = 4_194_304.0;
const VIDEO_FPS: f64 = 2.0;
/// 8K UHD: one decoded RGB still or frame stays under 100 MB.
const SOURCE_MAX_PIXELS: u64 = 7_680 * 4_320;
/// ffprobe and ffmpeg read MP4/MOV from stdin and open nothing else.
#[cfg(target_os = "linux")]
const DEMUX: [&str; 8] = [
    "-v",
    "error",
    "-protocol_whitelist",
    "fd",
    "-f",
    "mov",
    "-enable_drefs",
    "0",
];
const SOURCE_FPS: (f64, f64) = (1.0, 240.0);
/// OpenCV INTER_RESIZE_COEF_BITS: 11-bit taps, 22 bits after both passes.
const CV_COEF_BITS: u32 = 11;
#[allow(clippy::excessive_precision)]
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
#[allow(clippy::excessive_precision)]
const STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// What one request may place, and the video budgets of a release's processor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// Placeholder rows (C `ling_media_rows`); the serving memory quote
    /// reserves media work for this many.
    pub rows: u32,
    frames: u64,
    min_pixels: f64,
    total_pixels: f64,
}

const LIMITS_32: Limits = Limits {
    rows: 16_384,
    frames: 32,
    min_pixels: 43_008.0,
    total_pixels: 4_718_592.0,
};

/// The rows of the largest video: four pairs of the tower's largest frame.
const LIMITS_33: Limits = Limits {
    rows: 36_864,
    frames: 512,
    min_pixels: 131_072.0,
    total_pixels: 33_554_432.0,
};

impl Limits {
    pub fn of(variant: Variant) -> Self {
        match variant {
            Variant::Ling33FlashVq => LIMITS_33,
            _ => LIMITS_32,
        }
    }

    /// The most pixels each of `n` sampled frames keeps. Ling-3.3's budget
    /// lets a clip of up to seven frames pass the tower's largest pair; such a
    /// frame is held to it (4,096 x 2,304).
    fn frame_pixels(&self, n: usize) -> f64 {
        (self.total_pixels / n as f64 * 2.0)
            .max((self.min_pixels * 1.05).floor())
            .min(PAIR_PATCHES * f64::from(PATCH * PATCH))
    }
}

/// Whether a model takes this module's prompts: Ling-3.3 kept Ling-3.2's
/// processor markers and tower.
pub fn serves(model_id: i32) -> bool {
    [Variant::Ling32FlashVq, Variant::Ling33FlashVq]
        .iter()
        .any(|&v| v as i32 == model_id)
}

/// One still or one video: per frame pair, the RGB bytes of the first frame's
/// patch rows and the second's (None: the first repeated).
#[derive(Clone, Debug)]
pub struct Visual {
    pub pairs: Vec<(Vec<u8>, Option<Vec<u8>>)>,
    pub grid_h: u32,
    pub grid_w: u32,
    /// Seconds printed before each pair; empty for a still.
    pub timestamps: Vec<f64>,
    /// Names the source file: a later prompt with the same media resumes.
    pub id: u64,
}

impl Visual {
    /// Language rows of one pair: 2 x 2 patches merge into one.
    pub fn pair_tokens(&self) -> u32 {
        self.grid_h * self.grid_w / 4
    }

    pub fn is_video(&self) -> bool {
        !self.timestamps.is_empty()
    }
}

/// The two pixel paths normalize in different precisions: the image
/// processor rescales in float64 and narrows, the video path stays float32.
#[derive(Clone, Copy)]
pub enum Norm {
    Image,
    Video,
}

/// Normalized value of byte `u` in each channel; the tower looks its patch
/// bytes up in it.
pub fn norm_table(norm: Norm) -> &'static [[f32; 256]; 3] {
    static TABLES: std::sync::OnceLock<[[[f32; 256]; 3]; 2]> = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        [Norm::Image, Norm::Video].map(|norm| {
            std::array::from_fn(|c| {
                std::array::from_fn(|u| match norm {
                    Norm::Image => ((u as f64 * (1.0 / 255.0)) as f32 - MEAN[c]) / STD[c],
                    Norm::Video => (u as f32 * (1.0f64 / 255.0) as f32 - MEAN[c]) / STD[c],
                })
            })
        })
    });
    &tables[norm as usize]
}

fn source_id(data: &[u8]) -> u64 {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(data);
    u64::from_le_bytes(std::array::from_fn(|i| digest[i]))
}

fn round_by(v: f64) -> f64 {
    (v / FACTOR).round_ties_even() * FACTOR
}

fn floor_by(v: f64) -> f64 {
    (v / FACTOR).floor() * FACTOR
}

fn ceil_by(v: f64) -> f64 {
    (v / FACTOR).ceil() * FACTOR
}

fn check_ratio(h: f64, w: f64) -> Result<(), String> {
    if h == 0.0 || w == 0.0 || h.max(w) / h.min(w) > MAX_RATIO {
        return Err(format!(
            "media must be nonempty with aspect ratio at most {MAX_RATIO}"
        ));
    }
    Ok(())
}

/// bailingmm_utils.py smart_resize: fetch stage and video frames.
fn fetch_size(height: u32, width: u32, min: f64, max: f64) -> Result<(u32, u32), String> {
    let (h, w) = (f64::from(height), f64::from(width));
    check_ratio(h, w)?;
    let (mut hb, mut wb) = (FACTOR.max(round_by(h)), FACTOR.max(round_by(w)));
    if hb * wb > max {
        let beta = (h * w / max).sqrt();
        (hb, wb) = (floor_by(h / beta), floor_by(w / beta));
    } else if hb * wb < min {
        let beta = (min / (h * w)).sqrt();
        (hb, wb) = (ceil_by(h * beta), ceil_by(w * beta));
    }
    Ok((hb as u32, wb as u32))
}

/// image_processing_bailingmm2.py smart_resize: the processor stage.
fn processor_size(height: u32, width: u32) -> Result<(u32, u32), String> {
    let (h, w) = (f64::from(height), f64::from(width));
    check_ratio(h, w)?;
    let (mut hb, mut wb) = (round_by(h), round_by(w));
    if hb * wb > IMAGE_MAX_PIXELS {
        let beta = (h * w / IMAGE_MAX_PIXELS).sqrt();
        (hb, wb) = (
            FACTOR.max(floor_by(h / beta)),
            FACTOR.max(floor_by(w / beta)),
        );
    } else if hb * wb < IMAGE_MIN_PIXELS {
        let beta = (IMAGE_MIN_PIXELS / (h * w)).sqrt();
        (hb, wb) = (ceil_by(h * beta), ceil_by(w * beta));
    }
    Ok((hb as u32, wb as u32))
}

fn resized(rgb: vit_image::Rgb, width: u32, height: u32) -> vit_image::Rgb {
    if rgb.width == width && rgb.height == height {
        return rgb;
    }
    vit_image::resize(&rgb, width, height)
}

/// One frame's rows in 2x2-block order, (c, y, x) per row.
pub fn pack(rgb: &[u8], height: u32, width: u32) -> Vec<u8> {
    let (gh, gw, w) = (height / PATCH, width / PATCH, width as usize);
    let mut out = Vec::with_capacity((gh * gw) as usize * PATCH_VALUES);
    for by in 0..gh / 2 {
        for bx in 0..gw / 2 {
            for (iy, ix) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (py, px) = (
                    ((2 * by + iy) * PATCH) as usize,
                    ((2 * bx + ix) * PATCH) as usize,
                );
                for c in 0..3 {
                    for y in py..py + PATCH as usize {
                        let line = &rgb[(y * w + px) * 3..(y * w + px + PATCH as usize) * 3];
                        out.extend(line.chunks_exact(3).map(|p| p[c]));
                    }
                }
            }
        }
    }
    out
}

/// A PNG or JPEG still: both resize stages, then one frame.
pub fn image(data: &[u8]) -> Result<Visual, String> {
    // The header bounds the decode: a 20 MiB JPEG may declare 12 GiB of RGB.
    let (sw, sh) = image::ImageReader::new(std::io::Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_dimensions()
        .map_err(|e| format!("cannot read PNG/JPEG dimensions: {e}"))?;
    if u64::from(sw) * u64::from(sh) > SOURCE_MAX_PIXELS {
        return Err(format!(
            "images above {SOURCE_MAX_PIXELS} pixels are not accepted"
        ));
    }
    let rgb = vit_image::decode(data)?;
    let (h, w) = fetch_size(rgb.height, rgb.width, IMAGE_MIN_PIXELS, FETCH_MAX_PIXELS)?;
    let rgb = resized(rgb, w, h);
    let (h, w) = processor_size(h, w)?;
    let rgb = resized(rgb, w, h);
    Ok(Visual {
        pairs: vec![(pack(&rgb.data, h, w), None)],
        grid_h: h / PATCH,
        grid_w: w / PATCH,
        timestamps: Vec::new(),
        id: source_id(data),
    })
}

/// Per output pixel, OpenCV's four edge-clamped source indices and 11-bit
/// cubic weights (A = -0.75, resize.cpp interpolateCubic).
fn cv_taps(dst: usize, len: usize) -> Vec<([usize; 4], [i32; 4])> {
    const A: f32 = -0.75;
    let coef = (1 << CV_COEF_BITS) as f32;
    let scale = 1.0 / (dst as f64 / len as f64);
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor();
            let x = f - s;
            let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
            let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
            let c3 = 1.0 - c0 - c1 - c2;
            let taps = std::array::from_fn(|k| {
                (s as isize - 1 + k as isize).clamp(0, len as isize - 1) as usize
            });
            (
                taps,
                [c0, c1, c2, c3].map(|c| (c * coef).round_ties_even() as i32),
            )
        })
        .collect()
}

/// OpenCV `resize(INTER_CUBIC)` on RGB8: no antialiasing, an exact integer
/// horizontal pass, then the vertical pass as its x86 baseline build runs it.
fn cv_cubic(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let (xs, ys) = (cv_taps(dw, sw), cv_taps(dh, sh));
    let mut rows = vec![0i32; sh * dw * 3];
    for (y, row) in rows.chunks_exact_mut(dw * 3).enumerate() {
        let line = &src[y * sw * 3..(y + 1) * sw * 3];
        for (d, (taps, alpha)) in xs.iter().enumerate() {
            for c in 0..3 {
                row[d * 3 + c] = (0..4)
                    .map(|k| i32::from(line[taps[k] * 3 + c]) * alpha[k])
                    .sum();
            }
        }
    }

    // Two 11-bit passes leave 22 fraction bits. VResizeCubicVec_32s8u takes
    // eight values at a time in float (unfused, rounded half to even); its
    // scalar tail rounds the integer sum half up.
    let shift = 2 * CV_COEF_BITS;
    let body = dw * 3 / 8 * 8;
    let mut out = vec![0u8; dh * dw * 3];
    for (line, (taps, beta)) in out.chunks_exact_mut(dw * 3).zip(&ys) {
        let b = beta.map(|v| v as f32 / (1u32 << shift) as f32);
        for (x, o) in line.iter_mut().enumerate() {
            let s = taps.map(|y| rows[y * dw * 3 + x]);
            let level = if x < body {
                let t = s[3] as f32 * b[3];
                let t = s[2] as f32 * b[2] + t;
                let t = s[1] as f32 * b[1] + t;
                (s[0] as f32 * b[0] + t).round_ties_even() as i64
            } else {
                let sum: i64 = (0..4).map(|k| i64::from(s[k]) * i64::from(beta[k])).sum();
                (sum + (1 << (shift - 1))) >> shift
            };
            *o = level.clamp(0, 255) as u8;
        }
    }
    out
}

/// Seconds each sampled frame stands for and the source frame indices:
/// bailingmm_utils_video.py v1 sampling (2 fps, at most `most` frames).
fn sample(total: u64, duration: f64, most: u64) -> (Vec<u64>, f64) {
    let fps = (total as f64 / duration).clamp(SOURCE_FPS.0, SOURCE_FPS.1);
    let max_frames = (most.min(total) / 2 * 2).max(1);
    let n = (total as f64 / fps * VIDEO_FPS)
        .max(1.0)
        .min(max_frames as f64)
        .min(total as f64) as u64;
    // np.linspace(0, total - 1, n, dtype=int): truncated, last exact.
    let step = if n > 1 {
        (total - 1) as f64 / (n - 1) as f64
    } else {
        0.0
    };
    let indices = (0..n)
        .map(|i| {
            if i + 1 == n && n > 1 {
                total - 1
            } else {
                (i as f64 * step) as u64
            }
        })
        .collect();
    (indices, n as f64 / total as f64 * fps)
}

/// An MP4/MOV clip: frames sampled, resized with OpenCV's bicubic and
/// packed in pairs. The bytes stay in memory: a seekable memfd on stdin.
#[cfg(target_os = "linux")]
pub fn video(data: &[u8], limits: Limits) -> Result<Visual, String> {
    use std::io::{Seek, Write};
    use std::os::fd::FromRawFd;
    let fd = unsafe { libc::memfd_create(c"ds4-ling32-video".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!("video memfd: {}", std::io::Error::last_os_error()));
    }
    let mut input = unsafe { std::fs::File::from_raw_fd(fd) };
    input
        .write_all(data)
        .and_then(|_| input.rewind())
        .map_err(|e| format!("video memfd: {e}"))?;
    Ok(Visual {
        id: source_id(data),
        ..video_file(input, limits)?
    })
}

#[cfg(not(target_os = "linux"))]
pub fn video(_: &[u8], _: Limits) -> Result<Visual, String> {
    Err("Ling video decoding requires Linux".into())
}

/// Frame count, content duration and size as torchcodec's exact scan reads
/// them: every packet; begin = min pts, end = max(pts + duration), in ticks.
#[cfg(target_os = "linux")]
fn probe(input: std::fs::File) -> Result<(u64, f64, u32, u32), String> {
    let probe = std::process::Command::new("ffprobe")
        .args(DEMUX)
        .args(["-select_streams", "v:0", "-of", "json"])
        .args([
            "-show_entries",
            "stream=width,height,time_base:packet=pts,dts,duration",
            "fd:",
        ])
        .stdin(input)
        .output()
        .map_err(|e| format!("ffprobe failed to start: {e}"))?;
    if !probe.status.success() {
        return Err("ffprobe rejected the video".into());
    }
    let meta: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap_or_default();
    let stream = &meta["streams"][0];
    let base = stream["time_base"].as_str().and_then(|t| t.split_once('/'));
    let (num, den) = base
        .and_then(|(n, d)| Some((n.parse::<f64>().ok()?, d.parse::<f64>().ok()?)))
        .unwrap_or((0.0, 0.0));
    let packets = meta["packets"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let (mut begin, mut end) = (i64::MAX, i64::MIN);
    for packet in packets {
        let Some(pts) = packet["pts"].as_i64().or_else(|| packet["dts"].as_i64()) else {
            continue;
        };
        begin = begin.min(pts);
        end = end.max(pts + packet["duration"].as_i64().unwrap_or(0));
    }
    let seconds = |ticks: i64| ticks as f64 * num / den;
    let duration = seconds(end) - seconds(begin);
    let size = |key: &str| {
        stream[key]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0)
    };
    let (width, height) = (size("width"), size("height"));
    if packets.is_empty() || begin > end || !(duration > 0.0) || width == 0 || height == 0 {
        return Err("video has no decodable frames".into());
    }
    Ok((packets.len() as u64, duration, height, width))
}

#[cfg(target_os = "linux")]
fn video_file(mut input: std::fs::File, limits: Limits) -> Result<Visual, String> {
    use std::io::Seek;
    let (total, duration, sh, sw) = probe(input.try_clone().map_err(|e| e.to_string())?)?;
    // The declared size bounds the decode: one frame here, one in ffmpeg.
    if u64::from(sh) * u64::from(sw) > SOURCE_MAX_PIXELS {
        return Err(format!(
            "video frames above {SOURCE_MAX_PIXELS} pixels are not accepted"
        ));
    }
    input.rewind().map_err(|e| e.to_string())?;
    let (indices, sampled_fps) = sample(total, duration, limits.frames);
    let n = indices.len();
    let (th, tw) = fetch_size(sh, sw, limits.min_pixels, limits.frame_pixels(n))?;
    let select = indices
        .iter()
        .map(|i| format!("eq(n\\,{i})"))
        .collect::<Vec<_>>()
        .join("+");
    let mut child = std::process::Command::new("ffmpeg")
        .args(DEMUX)
        .args(["-noautorotate", "-threads", "1", "-i", "fd:"])
        .args(["-map", "0:v:0", "-vf", &format!("select='{select}'")])
        .args([
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdin(input)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg failed to start: {e}"))?;
    let (sw, sh, tw, th) = (sw as usize, sh as usize, tw as usize, th as usize);
    let mut stdout = child.stdout.take().ok_or("ffmpeg has no output")?;
    let mut frame = vec![0u8; sw * sh * 3];
    let mut frames = Vec::with_capacity(n);
    // One sampled frame at a time: read, resize, pack.
    while frames.len() < n && std::io::Read::read_exact(&mut stdout, &mut frame).is_ok() {
        let pixels = if (sw, sh) == (tw, th) {
            frame.clone()
        } else {
            cv_cubic(&frame, sw, sh, tw, th)
        };
        frames.push(pack(&pixels, th as u32, tw as u32));
    }
    drop(stdout);
    let _ = child.kill();
    let _ = child.wait();
    if frames.len() != n {
        return Err(format!(
            "video decoded {} of {n} sampled frames",
            frames.len()
        ));
    }

    // Nominal times i / fps; an odd count repeats its last frame and time.
    let mut times: Vec<f64> = (0..n).map(|i| i as f64 / sampled_fps).collect();
    if n % 2 == 1 {
        times.push(times[n - 1]);
    }
    let mut pairs = Vec::with_capacity(n.div_ceil(2));
    let mut frames = frames.into_iter();
    while let Some(first) = frames.next() {
        pairs.push((first, frames.next()));
    }
    Ok(Visual {
        pairs,
        grid_h: th as u32 / PATCH,
        grid_w: tw as u32 / PATCH,
        timestamps: times.chunks(2).map(|t| (t[0] + t[1]) / 2.0).collect(),
        id: 0,
    })
}

/// The processor's literal media markers (processing_bailingmm2.py:417-443).
const MARKERS: [&str; 7] = [
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|video_start|>",
    "<|video_end|>",
    "<|placeholder|>",
];
/// Template wrappers the processor expands (processing_bailingmm2.py:315-318).
const WRAPPERS: [&str; 3] = [
    "<|vision_start|><|image_pad|><|vision_end|>",
    "<|video_start|><|video_pad|><|video_end|>",
    "<|vision_start|><|video_pad|><|vision_end|>",
];

/// A conversation string with its media markers made text
/// (`<|image_pad|>` -> `<\|image_pad|>`), as the processor escapes every
/// string before rendering: only template wrappers become media tokens.
pub fn escape(text: &str) -> String {
    MARKERS.iter().fold(text.to_owned(), |text, marker| {
        text.replace(marker, &format!("<\\{}", &marker[1..]))
    })
}

/// The rendered prompt escaped once more outside complete wrappers, which
/// catches markers joined across strings (processing_bailingmm2.py:319-326).
pub fn escape_rendered(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((at, wrapper)) = WRAPPERS
        .iter()
        .filter_map(|w| rest.find(w).map(|at| (at, *w)))
        .min()
    {
        out.push_str(&escape(&rest[..at]));
        out.push_str(wrapper);
        rest = &rest[at + wrapper.len()..];
    }
    out.push_str(&escape(rest));
    out
}

/// The processor's placeholder expansion on rendered tokens, in prompt
/// order: a still's `<|image_pad|>` becomes its rows plus the `\n` after
/// its `<|vision_end|>`; a video's `<|video_pad|>` becomes, per frame pair,
/// `<t.t seconds>` text and a `<|vision_start|>` rows `<|vision_end|>` block.
/// ponytail: the `\n` is its own token, so text opening with a newline after
/// a still tokenizes apart from the processor's single pass.
pub fn expand(
    tokens: &[i32],
    visuals: &[&Visual],
    mut text_ids: impl FnMut(&str) -> Result<Vec<i32>, String>,
) -> Result<Vec<i32>, String> {
    let mut out = Vec::with_capacity(tokens.len());
    let (mut used, mut newline) = (0usize, false);
    for &token in tokens {
        if token == VISION_END && newline {
            out.extend([VISION_END, NEWLINE]);
            newline = false;
            continue;
        }
        if token != IMAGE_PAD && token != VIDEO_PAD {
            out.push(token);
            continue;
        }
        let visual = visuals
            .get(used)
            .ok_or("more media placeholders than inputs")?;
        if visual.is_video() != (token == VIDEO_PAD) {
            return Err("media placeholder kind does not match its input".into());
        }
        used += 1;
        let rows = visual.pair_tokens() as usize;
        if token == IMAGE_PAD {
            out.extend(std::iter::repeat_n(IMAGE_PAD, rows));
            newline = true;
            continue;
        }
        for time in &visual.timestamps {
            out.extend(text_ids(&format!("<{time:.1} seconds>"))?);
            out.push(VISION_START);
            out.extend(std::iter::repeat_n(VIDEO_PAD, rows));
            out.push(VISION_END);
        }
    }
    if newline {
        return Err("image placeholder without <|vision_end|>".into());
    }
    if used != visuals.len() {
        return Err("media inputs without a placeholder".into());
    }
    Ok(out)
}

/// One placeholder run of an expanded prompt and the frame pair it shows.
pub struct Run<'a> {
    pub start: u32,
    pub first: &'a [u8],
    pub second: Option<&'a [u8]>,
    pub norm: Norm,
    pub grid_h: u32,
    pub grid_w: u32,
    /// The source file and the pair's place in it.
    pub id: u64,
}

/// Pair each placeholder run of `ids` with the next frame pair in prompt
/// order: a still takes one run, a video one per pair. Runs, kinds and
/// frame lengths must agree; the tower reads the frames by grid.
pub fn runs<'a>(ids: &[i32], visuals: &[&'a Visual]) -> Result<Vec<Run<'a>>, String> {
    let mut frames = visuals.iter().flat_map(|v| {
        v.pairs
            .iter()
            .enumerate()
            .map(move |(k, pair)| (*v, k, pair))
    });
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < ids.len() {
        let pad = ids[index];
        if pad != IMAGE_PAD && pad != VIDEO_PAD {
            index += 1;
            continue;
        }
        let start = index;
        while index < ids.len() && ids[index] == pad {
            index += 1;
        }
        let (visual, pair, (first, second)) = frames.next().ok_or("more media runs than frames")?;
        let values = (visual.grid_h * visual.grid_w) as usize * PATCH_VALUES;
        let fits = |frame: &[u8]| frame.len() == values;
        if visual.is_video() != (pad == VIDEO_PAD)
            || index - start != visual.pair_tokens() as usize
            || !fits(first)
            || !second.as_deref().is_none_or(fits)
        {
            return Err("media run does not match its frames".into());
        }
        out.push(Run {
            start: start as u32,
            first,
            second: second.as_deref(),
            norm: if visual.is_video() {
                Norm::Video
            } else {
                Norm::Image
            },
            grid_h: visual.grid_h,
            grid_w: visual.grid_w,
            id: visual.id.wrapping_add(pair as u64),
        });
    }
    if frames.next().is_some() {
        return Err("media frames without a placeholder run".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    // SHA-256 of the reference processor's tables (channel-major LE f32),
    // generated from the pinned HF processor code.
    const IMAGE_TABLE: &str = "5d23c0b115c373c73875b37dce36aa6a54af484dd4332d5f9d07d6ebecb20900";
    const VIDEO_TABLE: &str = "980e4820bb40b08c7be80427ae1a880d4bb2c459900a07d146fb17284d9af6e5";

    fn digest(table: &[[f32; 256]; 3]) -> String {
        let bytes: Vec<u8> = table
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    #[test]
    fn norm_tables_match() {
        assert_eq!(digest(norm_table(Norm::Image)), IMAGE_TABLE);
        assert_eq!(digest(norm_table(Norm::Video)), VIDEO_TABLE);
    }

    #[test]
    fn still_size_bounds_decode() {
        // A 16x16 JPEG decodes; the same bytes declaring 8000x8000 in SOF0
        // are refused from the header, before any pixel is allocated.
        let mut jpeg = Vec::new();
        image::DynamicImage::ImageRgb8(image::RgbImage::new(16, 16))
            .write_to(
                &mut std::io::Cursor::new(&mut jpeg),
                image::ImageFormat::Jpeg,
            )
            .unwrap();
        assert!(image(&jpeg).is_ok());
        let sof = jpeg.windows(2).position(|m| m == [0xFF, 0xC0]).unwrap();
        jpeg[sof + 5..sof + 9].copy_from_slice(&8000u16.to_be_bytes().repeat(2));
        let err = image(&jpeg).unwrap_err();
        assert!(err.contains("not accepted"), "{err}");
    }

    #[test]
    fn resize_matches_processor() {
        // (h, w) -> fetch stage -> processor stage, as the pinned processor sizes them.
        let cases = [
            ((28, 28), (64, 64), (64, 64)),
            ((10, 40), (32, 128), (32, 128)),
            ((1080, 1920), (1088, 1920), (1088, 1920)),
            ((1800, 2880), (1792, 2880), (1600, 2592)),
            ((3000, 4000), (3008, 4000), (1760, 2336)),
            ((8000, 8000), (4096, 4096), (2048, 2048)),
        ];
        for ((h, w), stage, last) in cases {
            let first = fetch_size(h, w, IMAGE_MIN_PIXELS, FETCH_MAX_PIXELS).unwrap();
            assert_eq!(first, stage, "{h}x{w}");
            assert_eq!(processor_size(first.0, first.1).unwrap(), last, "{h}x{w}");
        }
    }

    #[test]
    fn cubic_matches_opencv() {
        // cv2.resize(9x7 RGB of (i * 37 + 11) % 256, (4, 5), INTER_CUBIC):
        // saturated edges and an 8-lane body with a 4-value scalar tail.
        let src: Vec<u8> = (0..9 * 7 * 3)
            .map(|i| ((i * 37 + 11) % 256) as u8)
            .collect();
        let want = [
            82, 124, 168, 93, 105, 152, 52, 90, 142, 74, 77, 114, 129, 122, 136, 57, 96, 97, 0, 55,
            90, 210, 21, 79, 87, 124, 69, 21, 58, 95, 227, 16, 56, 161, 198, 43, 126, 88, 135, 255,
            5, 60, 191, 255, 0, 119, 162, 220, 212, 53, 90, 195, 191, 24, 155, 192, 186, 166, 127,
            164,
        ];
        assert_eq!(cv_cubic(&src, 9, 7, 4, 5), want);
    }

    #[test]
    fn video_sampling_matches() {
        // Frames sampled and their resized size, as bailingmm_utils_video.py computes them.
        let fps30 = |s: f64| ((s * 30.0) as u64, s);
        for ((total, duration), (h, w), n, size) in [
            (fps30(10.0), (720, 1280), 20, (512, 896)),
            (fps30(16.0), (1080, 1920), 32, (384, 704)),
            (fps30(7.7), (1080, 1920), 15, (576, 1056)),
            (fps30(0.5), (2304, 4096), 1, (2304, 4096)),
        ] {
            let (indices, _) = sample(total, duration, LIMITS_32.frames);
            assert_eq!(indices.len(), n);
            let max = LIMITS_32.frame_pixels(n);
            assert_eq!(fetch_size(h, w, LIMITS_32.min_pixels, max).unwrap(), size);
        }
        let (indices, fps) = sample(300, 10.0, LIMITS_32.frames);
        assert_eq!((indices[0], indices[19], fps), (0, 299, 2.0));
    }

    // Ling-3.3's budgets, sizes and rows as its processor computes them.
    #[test]
    fn ling33_video_budget_matches() {
        let at = |s: f64, fps: f64| ((s * fps) as u64, s);
        for ((total, duration), (h, w), n, size, rows) in [
            (at(10.0, 30.0), (720, 1280), 20, (704, 1280), 8_800),
            (at(60.0, 30.0), (1080, 1920), 120, (544, 992), 31_620),
            (at(300.0, 10.0), (1080, 1920), 512, (256, 480), 30_720),
            (at(30.0, 30.0), (960, 1920), 60, (736, 1472), 31_740),
            (at(2.0, 30.0), (2160, 3840), 4, (2176, 3840), 16_320),
            (at(5.0, 30.0), (64, 64), 10, (384, 384), 720),
            (at(4.5, 30.0), (2160, 3840), 9, (2048, 3616), 36_160),
            (at(0.5, 30.0), (2304, 4096), 1, (2304, 4096), 9_216),
        ] {
            let (indices, _) = sample(total, duration, LIMITS_33.frames);
            assert_eq!(indices.len(), n);
            let got = fetch_size(h, w, LIMITS_33.min_pixels, LIMITS_33.frame_pixels(n)).unwrap();
            assert_eq!(got, size, "{h}x{w} n={n}");
            let pairs = n.div_ceil(2) as u32;
            assert_eq!(pairs * (got.0 / 32) * (got.1 / 32), rows);
            assert!(rows <= LIMITS_33.rows);
        }
        // Past the tower's largest pair, which no odd count can exceed fourfold.
        let (h, w) = fetch_size(4320, 7680, 131_072.0, LIMITS_33.frame_pixels(3)).unwrap();
        assert!(h * w / (PATCH * PATCH) <= PAIR_PATCHES as u32);
        for n in 1..=512usize {
            let pairs = n.div_ceil(2) as f64;
            assert!(pairs * LIMITS_33.frame_pixels(n) / 1024.0 <= f64::from(LIMITS_33.rows));
        }
    }

    #[test]
    fn escape_whole_wrappers() {
        assert_eq!(escape("a<|image_pad|>b"), "a<\\|image_pad|>b");
        let wrapper = "<|vision_start|><|image_pad|><|vision_end|>";
        assert_eq!(
            escape_rendered(&format!("<|video_end|>{wrapper}<|image")),
            format!("<\\|video_end|>{wrapper}<|image")
        );
        assert_eq!(escape_rendered("x<|image_pad|>"), "x<\\|image_pad|>");
    }

    #[test]
    fn expand_newline_and_times() {
        let frame = |patches: usize| vec![0u8; patches * PATCH_VALUES];
        let still = Visual {
            pairs: vec![(frame(8), None)],
            grid_h: 4,
            grid_w: 2,
            timestamps: Vec::new(),
            id: 5,
        };
        let clip = Visual {
            pairs: vec![(frame(4), Some(frame(4))); 2],
            grid_h: 2,
            grid_w: 2,
            timestamps: vec![0.25, 1.25],
            id: 9,
        };
        let tokens = [
            1,
            VISION_START,
            IMAGE_PAD,
            VISION_END,
            2,
            157_160,
            VIDEO_PAD,
            157_161,
        ];
        let out = expand(&tokens, &[&still, &clip], |text| {
            Ok(vec![if text == "<0.2 seconds>" { 7 } else { 8 }])
        })
        .unwrap();
        let want = [
            1,
            VISION_START,
            IMAGE_PAD,
            IMAGE_PAD,
            VISION_END,
            NEWLINE,
            2,
            157_160,
            7,
            VISION_START,
            VIDEO_PAD,
            VISION_END,
            8,
            VISION_START,
            VIDEO_PAD,
            VISION_END,
            157_161,
        ];
        assert_eq!(out, want);
        let runs = runs(&out, &[&still, &clip]).unwrap();
        assert_eq!(
            runs.iter().map(|r| r.start).collect::<Vec<_>>(),
            [2, 10, 14]
        );
        // Each pair of a clip has its own name.
        assert_eq!(runs.iter().map(|r| r.id).collect::<Vec<_>>(), [5, 9, 10]);
        assert!(runs[0].second.is_none() && runs[2].second.is_some());
        assert!(super::runs(&out[..12], &[&still, &clip]).is_err());
    }
}
