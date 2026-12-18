//! Image input as mistral_common's image encoder prepares it and the Pixtral
//! part embeds it.
//!
//! ```text
//! bytes ─▶ RGB8 (alpha over white) ─▶ cv2 INTER_AREA to cols*28 x rows*28
//!       ─▶ (v / 255 - mean) / std ─▶ 14 px patches [2 rows][2 cols][588]
//!       ─▶ native tower ─▶ rows [rows * cols][5632] BF16, one per [IMG]
//! ```
use crate::nemo_chat::{image_grid, image_row_end, IMG};
use crate::vit_image::{self, Rgb};
use image::{DynamicImage, ImageDecoder, ImageReader};
use std::io::Cursor;

const PATCH: usize = 14;
// One [IMG] token: 2 x 2 patches.
const CELL: usize = 2 * PATCH;
#[cfg(test)]
const PATCH_VALUES: usize = 3 * PATCH * PATCH;
// mistral_common DATASET_MEAN and DATASET_STD (RGB).
const MEAN: [f32; 3] = [
    0.48145466_f64 as f32,
    0.4578275_f64 as f32,
    0.40821073_f64 as f32,
];
const STD: [f32; 3] = [
    0.26862954_f64 as f32,
    0.26130258_f64 as f32,
    0.27577711_f64 as f32,
];
const WHITE: u32 = 255;
// Decoded source pixels: 50 MB of RGB8.
const MAX_PIXELS: u64 = 1 << 24;

/// The pixel size the grid is computed from, read from the header.
pub fn size(data: &[u8]) -> Result<(u32, u32), String> {
    let (width, height) = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_dimensions()
        .map_err(|e| e.to_string())?;
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err("NemoChonk image exceeds 16,777,216 pixels".into());
    }
    Ok((width, height))
}

// PIL pastes a transparent image over white: DIV255(bg * (255 - a) + v * a).
fn over_white(value: u8, alpha: u8) -> u8 {
    let (v, a) = (u32::from(value), u32::from(alpha));
    let sum = WHITE * (WHITE - a) + v * a + 128;
    (((sum >> 8) + sum) >> 8) as u8
}

/// RGB8 as PIL opens it: no EXIF turn, transparent pixels white.
fn decode(data: &[u8]) -> Result<Rgb, String> {
    let (width, height) = size(data)?;
    let decoder = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_decoder()
        .map_err(|e| e.to_string())?;
    if !decoder.color_type().has_alpha() {
        return vit_image::decode(data);
    }
    // shortcut: 16-bit alpha rounds to 8 bits, use the high byte for PIL 16-bit parity.
    let rgba = DynamicImage::from_decoder(decoder)
        .map_err(|e| e.to_string())?
        .into_rgba8();
    let data = rgba
        .pixels()
        .flat_map(|p| [0, 1, 2].map(|c| over_white(p.0[c], p.0[3])))
        .collect();
    Ok(Rgb {
        width,
        height,
        data,
    })
}

/// One axis of cv2.resize(INTER_AREA): (destination, source, weight) in the
/// order OpenCV accumulates them.
fn taps(source: usize, target: usize, area: bool) -> Vec<(usize, usize, f32)> {
    let mut out = Vec::new();
    if area {
        // Box filter over the covered source cells, partial at both ends.
        let scale = source as f64 / target as f64;
        for d in 0..target {
            let (from, to) = (d as f64 * scale, (d + 1) as f64 * scale);
            let cell = scale.min(source as f64 - from);
            let last = (to.floor() as usize).min(source - 1);
            let first = (from.ceil() as usize).min(last);
            if first as f64 - from > 1e-3 {
                out.push((d, first - 1, ((first as f64 - from) / cell) as f32));
            }
            out.extend((first..last).map(|s| (d, s, (1.0 / cell) as f32)));
            if to - last as f64 > 1e-3 {
                let part = (to - last as f64).min(1.0).min(cell);
                out.push((d, last, (part / cell) as f32));
            }
        }
        return out;
    }
    // Any enlargement: two-tap interpolation with the area coefficient.
    let inverse = target as f64 / source as f64;
    let scale = 1.0 / inverse;
    for d in 0..target {
        let mut s = (d as f64 * scale).floor() as usize;
        let mut f = ((d + 1) as f64 - (s + 1) as f64 * inverse) as f32;
        f = if f <= 0.0 { 0.0 } else { f - f.floor() };
        if s >= source - 1 {
            (s, f) = (source - 1, 0.0);
        }
        out.push((d, (s + 1).min(source - 1), f));
        out.push((d, s, 1.0 - f));
    }
    out
}

/// cv2.resize(float32 RGB, INTER_AREA) -> [height][width][3] in 0..=255.
/// Sums are fused multiply-adds, as OpenCV's aarch64 build contracts them.
fn resize(src: &Rgb, width: usize, height: usize) -> Vec<f32> {
    let (sw, sh) = (src.width as usize, src.height as usize);
    if (sw, sh) == (width, height) {
        return src.data.iter().map(|&v| f32::from(v)).collect();
    }
    // True area resampling exists only when neither side grows.
    let area = sw >= width && sh >= height;
    let (across, down) = (taps(sw, width, area), taps(sh, height, area));
    let row_of = |y: usize| {
        let line = &src.data[y * sw * 3..(y + 1) * sw * 3];
        let mut row = vec![0f32; width * 3];
        for &(d, s, weight) in &across {
            for c in 0..3 {
                row[d * 3 + c] = f32::from(line[s * 3 + c]).mul_add(weight, row[d * 3 + c]);
            }
        }
        row
    };

    let mut out = vec![0f32; height * width * 3];
    // Consecutive taps share source rows: the last two resampled rows.
    let mut held: [(usize, Vec<f32>); 2] = [(usize::MAX, Vec::new()), (usize::MAX, Vec::new())];
    for &(d, s, weight) in &down {
        if held[0].0 != s {
            held.swap(0, 1);
        }
        if held[0].0 != s {
            held[0] = (s, row_of(s));
        }
        let target = &mut out[d * width * 3..(d + 1) * width * 3];
        for (acc, &v) in target.iter_mut().zip(&held[0].1) {
            *acc = v.mul_add(weight, *acc);
        }
    }
    out
}

/// One preprocessed image: `cols` x `rows` [IMG] tokens.
#[derive(Debug)]
pub struct Visual {
    pub cols: u32,
    pub rows: u32,
    // [3][rows * 28][cols * 28], normalized.
    pixels: Vec<f32>,
}

pub fn image(data: &[u8]) -> Result<Visual, String> {
    let rgb = decode(data)?;
    let (cols, rows) = image_grid(rgb.width, rgb.height);
    let (width, height) = (cols as usize * CELL, rows as usize * CELL);
    let resized = resize(&rgb, width, height);
    let mut pixels = vec![0f32; 3 * height * width];
    for (i, value) in resized.iter().enumerate() {
        let c = i % 3;
        pixels[c * height * width + i / 3] = (value / 255.0 - MEAN[c]) / STD[c];
    }
    Ok(Visual { cols, rows, pixels })
}

impl Visual {
    #[cfg(test)]
    fn pixels(&self) -> &[f32] {
        &self.pixels
    }

    /// Patch rows [2 rows * 2 cols][3 x 14 x 14], row-major: the patch
    /// convolution as one linear layer.
    pub fn patches(&self) -> Vec<f32> {
        let (width, height) = (self.cols as usize * CELL, self.rows as usize * CELL);
        let mut out = Vec::with_capacity(self.pixels.len());
        for top in (0..height).step_by(PATCH) {
            for left in (0..width).step_by(PATCH) {
                for c in 0..3 {
                    for y in top..top + PATCH {
                        let at = (c * height + y) * width + left;
                        out.extend_from_slice(&self.pixels[at..at + PATCH]);
                    }
                }
            }
        }
        out
    }
}

// Validate the full rendered grid before decoding any image.
pub(super) fn validate(ids: &[i32], images: &[crate::VisionInput<'_>]) -> Result<(), String> {
    let mut end = 0;
    for img in images {
        let (w, h) = size(img.data)?;
        let (cols, rows) = image_grid(w, h);
        let start = img.token_offset as usize;
        if start < end || ids.get(end..start).is_none_or(|gap| gap.contains(&IMG)) {
            return Err("invalid NemoChonk image offset".into());
        }
        end = start;
        for y in 0..rows {
            let next = end + cols as usize;
            let sep = image_row_end(y, rows);
            if ids.get(next) != Some(&sep) || !ids[end..next].iter().all(|&id| id == IMG) {
                return Err("NemoChonk image grid mismatch".into());
            }
            end = next + 1;
        }
    }
    if ids[end..].contains(&IMG) {
        return Err("missing NemoChonk image".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixtures() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/nemochonk")
    }

    fn reference() -> Value {
        serde_json::from_slice(&std::fs::read(fixtures().join("image.json")).unwrap()).unwrap()
    }

    // Every `stride`-th value, bit for bit.
    fn assert_samples(got: &[f32], case: &Value, name: &str) {
        let stride = case["stride"].as_u64().unwrap() as usize;
        let want = case["values"].as_array().unwrap();
        assert_eq!(got.len().div_ceil(stride), want.len(), "{name}");
        for (i, (got, want)) in got.iter().step_by(stride).zip(want).enumerate() {
            assert_eq!(*got, want.as_f64().unwrap() as f32, "{name} sample {i}");
        }
    }

    #[test]
    fn resize_is_opencv_area() {
        for case in reference()["resize"].as_array().unwrap() {
            let dim = |key: &str, i: usize| case[key][i].as_u64().unwrap() as usize;
            let (w, h) = (dim("src", 0), dim("src", 1));
            let mut data = Vec::with_capacity(w * h * 3);
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        data.push(((x * 7 + y * 13 + c * 29 + (x * y) % 31) % 256) as u8);
                    }
                }
            }
            let src = Rgb {
                width: w as u32,
                height: h as u32,
                data,
            };
            let got = resize(&src, dim("dst", 0), dim("dst", 1));
            assert_samples(&got, case, &format!("{w}x{h}"));
        }
    }

    #[test]
    fn images_are_mistral_common() {
        for case in reference()["images"].as_array().unwrap() {
            let name = case["file"].as_str().unwrap();
            let data = std::fs::read(fixtures().join(name)).unwrap();
            let visual = image(&data).unwrap();
            let grid = (visual.cols as u64, visual.rows as u64);
            assert_eq!(
                grid,
                (
                    case["grid"][0].as_u64().unwrap(),
                    case["grid"][1].as_u64().unwrap()
                )
            );
            assert_eq!(
                image_grid(size(&data).unwrap().0, size(&data).unwrap().1),
                (visual.cols, visual.rows)
            );
            assert_samples(visual.pixels(), case, name);
        }
    }

    #[test]
    fn patches_are_channel_major() {
        let (cols, rows) = (2usize, 1usize);
        let (width, height) = (cols * CELL, rows * CELL);
        let visual = Visual {
            cols: cols as u32,
            rows: rows as u32,
            pixels: (0..3 * height * width).map(|i| i as f32).collect(),
        };
        let patches = visual.patches();
        assert_eq!(patches.len(), 4 * cols * rows * PATCH_VALUES);
        // Patch (row 1, col 3), channel 2, pixel (5, 7).
        let patch = width / PATCH + 3;
        let got = patches[patch * PATCH_VALUES + 2 * PATCH * PATCH + 5 * PATCH + 7];
        assert_eq!(
            got,
            ((2 * height + PATCH + 5) * width + 3 * PATCH + 7) as f32
        );
    }

    #[test]
    fn spans_follow_the_rendered_grid() {
        let data = std::fs::read(fixtures().join("bars.png")).unwrap();
        // 112 x 84: 4 columns, 3 rows.
        let mut ids = vec![1, 3];
        for row in 0..3 {
            ids.extend([IMG; 4]);
            ids.push(if row < 2 { 12 } else { 13 });
        }
        ids.push(4);
        let input = |token_offset| crate::VisionInput {
            data: &data,
            token_offset,
        };
        validate(&ids, &[input(2)]).unwrap();
        ids[6] = 13;
        assert!(validate(&ids, &[input(2)]).is_err());
        ids[6] = 12;
        assert!(validate(&ids, &[input(3)]).is_err());
        assert!(validate(&ids, &[input(2), input(2)]).is_err());
        ids.push(IMG);
        assert!(validate(&ids, &[input(2)]).is_err());
    }
}
