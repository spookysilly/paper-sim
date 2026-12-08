//! Fitted Spot-Plate Press ink separation and color-spec parsing.
//!
//! Unmixes flat RGB/RGBA poster artwork into spot-ink coverage plates via
//! exact Moore-Penrose pseudoinverse (`A^+`) of the `3 x n` ink absorption
//! matrix `A[:, j] = 1 - ink_rgb[j]`, then routes `"K"` to `PageArtwork.line["K"]`
//! and non-`"K"` spot inks sequentially into `PageArtwork.spot` slots
//! `["S", "Y", "M", "C"]`.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde::Deserialize;

use crate::img::{GrayImg, RgbImg};
use crate::model::PageArtwork;

pub const SPOT_SLOTS: [&str; 4] = ["S", "Y", "M", "C"];
pub const UNMIX_FLOOR: f32 = 0.03;
pub const LOW_COVERAGE_WARN_THRESHOLD: f64 = 0.0005;

#[derive(Clone, Debug, PartialEq)]
pub struct SpotInk {
    pub name: String,
    pub rgb: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct SpotUnmixResult {
    pub artwork: PageArtwork,
    pub ink_coverage: Vec<(String, f64)>,
    pub warnings: Vec<String>,
}

fn normalize_rgb_f64(flag: &str, vals: [f64; 3]) -> Result<[f32; 3]> {
    for v in vals {
        if !v.is_finite() || !(0.0..=255.0).contains(&v) {
            bail!("{flag}: RGB component {v} must be finite and in 0..=255");
        }
    }
    let mx = vals[0].max(vals[1]).max(vals[2]);
    if mx > 1.0 {
        Ok([
            (vals[0] / 255.0) as f32,
            (vals[1] / 255.0) as f32,
            (vals[2] / 255.0) as f32,
        ])
    } else {
        Ok([vals[0] as f32, vals[1] as f32, vals[2] as f32])
    }
}

/// Parse a color specification into sRGB `[f32; 3]` in `0.0..=1.0`.
///
/// Accepts:
/// - 6-digit hex with or without `#` (`#e8dcbd`, `e8dcbd`, `#D8281E`)
/// - 3-digit hex with or without `#` (`#000`, `000`, `#f80`)
/// - Bracketed or bare comma-separated 3 numbers (`0.91,0.86,0.74`, `[0.91, 0.86, 0.74]`,
///   `[216, 40, 30]`, `216,40,30`); normalized by `/ 255.0` if `max > 1.0`.
pub fn parse_color_spec(flag: &str, raw: &str) -> Result<[f32; 3]> {
    let mut s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s = s[1..s.len() - 1].trim();
    }
    if s.is_empty() {
        bail!("{flag}: empty color specification");
    }

    // Comma-separated or bracketed numeric triplet.
    if s.contains(',') || s.starts_with('[') || s.ends_with(']') {
        let inner = if s.starts_with('[') || s.ends_with(']') {
            if !(s.starts_with('[') && s.ends_with(']')) {
                bail!("{flag}: unmatched brackets in color {raw:?}");
            }
            s[1..s.len() - 1].trim()
        } else {
            s
        };
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() != 3 {
            bail!(
                "{flag}: expected 3 comma-separated RGB values, got {} in {raw:?}",
                parts.len()
            );
        }
        let mut vals = [0.0_f64; 3];
        for (i, part) in parts.iter().enumerate() {
            vals[i] = part
                .parse::<f64>()
                .map_err(|_| anyhow!("{flag}: invalid RGB number {part:?} in {raw:?}"))?;
        }
        return normalize_rgb_f64(flag, vals);
    }

    // Hex string (3 or 6 ASCII hex digits, optional leading '#').
    let hex = s.strip_prefix('#').unwrap_or(s);
    if hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        let r = u8::from_str_radix(&hex[0..2], 16)
            .map_err(|_| anyhow!("{flag}: invalid hex color {raw:?}"))?;
        let g = u8::from_str_radix(&hex[2..4], 16)
            .map_err(|_| anyhow!("{flag}: invalid hex color {raw:?}"))?;
        let b = u8::from_str_radix(&hex[4..6], 16)
            .map_err(|_| anyhow!("{flag}: invalid hex color {raw:?}"))?;
        return Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
    }
    if hex.len() == 3 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        let r = u8::from_str_radix(&hex[0..1], 16)
            .map_err(|_| anyhow!("{flag}: invalid hex color {raw:?}"))?
            * 17;
        let g = u8::from_str_radix(&hex[1..2], 16)
            .map_err(|_| anyhow!("{flag}: invalid hex color {raw:?}"))?
            * 17;
        let b = u8::from_str_radix(&hex[2..3], 16)
            .map_err(|_| anyhow!("{flag}: invalid hex color {raw:?}"))?
            * 17;
        return Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
    }

    bail!(
        "{flag}: invalid color {raw:?} (expected #rrggbb, rrggbb, #rgb, or 3 comma-separated RGB values)"
    )
}

/// Custom deserializer for JSON objects that preserves exact source key order
/// (and retains duplicate keys so validation can reject them).
struct OrderedJsonObject(Vec<(String, serde_json::Value)>);

impl<'de> Deserialize<'de> for OrderedJsonObject {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrderedMapVisitor;

        impl<'de> Visitor<'de> for OrderedMapVisitor {
            type Value = OrderedJsonObject;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object mapping ink names to RGB colors")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entries = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, serde_json::Value>()? {
                    entries.push((k, v));
                }
                Ok(OrderedJsonObject(entries))
            }
        }

        deserializer.deserialize_map(OrderedMapVisitor)
    }
}

fn parse_json_color_value(ink_name: &str, val: &serde_json::Value) -> Result<[f32; 3]> {
    let flag = format!("--inks[{ink_name}]");
    match val {
        serde_json::Value::String(s) => parse_color_spec(&flag, s),
        serde_json::Value::Array(arr) => {
            if arr.len() != 3 {
                bail!(
                    "{flag}: expected 3-element RGB array, got {} element(s)",
                    arr.len()
                );
            }
            let mut vals = [0.0_f64; 3];
            for (i, elem) in arr.iter().enumerate() {
                let Some(n) = elem.as_f64() else {
                    bail!("{flag}: RGB array element {i} must be a number, got {elem}");
                };
                vals[i] = n;
            }
            normalize_rgb_f64(&flag, vals)
        }
        other => bail!("{flag}: expected color string or 3-element RGB array, got {other}"),
    }
}

/// Split shorthand `key=value` ink list on top-level commas (outside `[...]` and quotes).
fn split_top_level_commas(s: &str) -> Result<Vec<&str>> {
    let mut parts = Vec::new();
    let mut bracket_depth: usize = 0;
    let mut quote: Option<char> = None;
    let mut start = 0usize;

    for (idx, ch) in s.char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '[' => bracket_depth += 1,
            ']' => {
                if bracket_depth == 0 {
                    bail!("--inks: unmatched ']' in {s:?}");
                }
                bracket_depth -= 1;
            }
            ',' if bracket_depth == 0 => {
                parts.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }

    if quote.is_some() {
        bail!("--inks: unclosed quote in {s:?}");
    }
    if bracket_depth != 0 {
        bail!("--inks: unclosed '[' in {s:?}");
    }
    parts.push(&s[start..]);
    Ok(parts)
}

fn validate_inks(inks: &[SpotInk]) -> Result<()> {
    if inks.is_empty() {
        bail!("--inks must specify at least 1 ink");
    }
    let mut seen_exact: HashSet<&str> = HashSet::with_capacity(inks.len());
    let mut has_k = false;
    let mut non_k_count = 0usize;

    for ink in inks {
        if ink.name.is_empty() {
            bail!("--inks contains an empty ink name");
        }
        if !seen_exact.insert(ink.name.as_str()) {
            bail!("--inks contains duplicate ink name {:?}", ink.name);
        }
        if ink.name.eq_ignore_ascii_case("K") {
            if has_k {
                bail!(
                    "--inks contains multiple K inks (case-insensitive duplicate {:?})",
                    ink.name
                );
            }
            has_k = true;
        } else {
            non_k_count += 1;
        }

        for c in ink.rgb {
            if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                bail!(
                    "--inks ink {:?} has out-of-range RGB value {c} (expected 0..=1)",
                    ink.name
                );
            }
        }
        let dist_white =
            (1.0 - ink.rgb[0]).abs() + (1.0 - ink.rgb[1]).abs() + (1.0 - ink.rgb[2]).abs();
        if dist_white < 1e-6 {
            bail!(
                "--inks ink {:?} is pure white (zero absorption column); remove it or use a non-white ink color",
                ink.name
            );
        }
    }

    if non_k_count > SPOT_SLOTS.len() {
        bail!(
            "--inks supports at most 4 non-K spot inks (slots S, Y, M, C), got {non_k_count}"
        );
    }

    Ok(())
}

/// Parse `--inks` specification in either JSON object syntax (preserving exact source key order)
/// or compact `key=value` shorthand (`K=#000,R=#d8281e`, `K=[0,0,0],R=[216,40,30]`).
pub fn parse_inks_spec(raw: &str) -> Result<Vec<SpotInk>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("--inks must specify at least 1 ink");
    }

    let inks = if trimmed.starts_with('{') {
        let ordered: OrderedJsonObject = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing --inks JSON object {raw:?}"))?;
        let mut out = Vec::with_capacity(ordered.0.len());
        for (key, val) in ordered.0 {
            let name = key.trim().to_string();
            if name.is_empty() {
                bail!("--inks contains an empty ink name");
            }
            let rgb = parse_json_color_value(&name, &val)?;
            out.push(SpotInk { name, rgb });
        }
        out
    } else {
        let parts = split_top_level_commas(trimmed)?;
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            let entry = part.trim();
            if entry.is_empty() {
                bail!("--inks contains an empty entry in {raw:?}");
            }
            let Some((left, right)) = entry.split_once('=') else {
                bail!("--inks entry {entry:?} must be formatted as NAME=COLOR");
            };
            let name = left.trim().to_string();
            if name.is_empty() {
                bail!("--inks contains an empty ink name in entry {entry:?}");
            }
            let rgb = parse_color_spec(&format!("--inks[{name}]"), right.trim())?;
            out.push(SpotInk { name, rgb });
        }
        out
    };

    validate_inks(&inks)?;
    Ok(inks)
}

/// Compute the exact Moore-Penrose pseudoinverse `A^+` (`n x 3`) of a `3 x n` matrix `A`
/// given by its columns `a_cols` (`a_cols[j] = A[:, j]`).
///
/// Uses One-Sided Jacobi SVD in `f64` on `B = A^T` (`n x 3`), yielding `B U = W` with
/// mutually orthogonal columns `w_k`, so `A = U Sigma V^T` and `A^+ = V Sigma^+ U^T`.
pub fn compute_pinv_3xn(a_cols: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let n = a_cols.len();
    if n == 0 {
        return Vec::new();
    }

    // W = B = A^T (3 columns of length n).
    let mut w: [Vec<f64>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for (j, col) in a_cols.iter().enumerate() {
        w[0][j] = col[0] as f64;
        w[1][j] = col[1] as f64;
        w[2][j] = col[2] as f64;
    }

    // U = I_3 (stored row-major: u[row][col]).
    let mut u = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _sweep in 0..40 {
        let mut rotated = false;
        for &(p, q) in &PAIRS {
            let mut alpha = 0.0_f64;
            let mut beta = 0.0_f64;
            let mut gamma = 0.0_f64;
            for (&wp, &wq) in w[p].iter().zip(w[q].iter()) {
                alpha += wp * wp;
                beta += wq * wq;
                gamma += wp * wq;
            }
            if gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                continue;
            }
            rotated = true;
            let tau = (beta - alpha) / (2.0 * gamma);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            let (left, right) = w.split_at_mut(q);
            for (wp, wq) in left[p].iter_mut().zip(right[0].iter_mut()) {
                let old_p = *wp;
                let old_q = *wq;
                *wp = c * old_p - s * old_q;
                *wq = s * old_p + c * old_q;
            }
            for row in &mut u {
                let up = row[p];
                let uq = row[q];
                row[p] = c * up - s * uq;
                row[q] = s * up + c * uq;
            }
        }
        if !rotated {
            break;
        }
    }

    let mut sing = [0.0_f64; 3];
    for k in 0..3 {
        let norm2: f64 = w[k].iter().map(|&v| v * v).sum();
        sing[k] = norm2.sqrt();
    }
    let s_max = sing[0].max(sing[1]).max(sing[2]);
    let tol = 1e-6 * s_max;

    let mut pinv_f64 = vec![[0.0_f64; 3]; n];
    for k in 0..3 {
        let sk = sing[k];
        if sk > tol {
            let inv_sk2 = 1.0 / (sk * sk);
            for j in 0..n {
                let factor = w[k][j] * inv_sk2;
                pinv_f64[j][0] += factor * u[0][k];
                pinv_f64[j][1] += factor * u[1][k];
                pinv_f64[j][2] += factor * u[2][k];
            }
        }
    }

    pinv_f64
        .into_iter()
        .map(|row| [row[0] as f32, row[1] as f32, row[2] as f32])
        .collect()
}

/// Unmix flat RGB + alpha artwork into spot-ink coverage plates routed into `PageArtwork`.
pub fn unmix_artwork_rgb(
    rgb: &RgbImg,
    alpha: &GrayImg,
    inks: &[SpotInk],
    dpi: f32,
    name: &str,
) -> Result<SpotUnmixResult> {
    validate_inks(inks)?;
    let (w, h) = (rgb.w, rgb.h);
    let total_pixels = w * h;
    if rgb.data.len() != total_pixels * 3 {
        bail!(
            "rgb buffer length mismatch: expected {}, got {}",
            total_pixels * 3,
            rgb.data.len()
        );
    }
    if alpha.w != w || alpha.h != h || alpha.data.len() != total_pixels {
        bail!(
            "alpha dimensions {}x{} (len {}) do not match rgb {}x{}",
            alpha.w,
            alpha.h,
            alpha.data.len(),
            w,
            h
        );
    }

    let rgb_scale = if rgb.data.iter().copied().fold(0.0_f32, f32::max) > 1.0 {
        1.0 / 255.0
    } else {
        1.0
    };
    let al_scale = if alpha.data.iter().copied().fold(0.0_f32, f32::max) > 1.0 {
        1.0 / 255.0
    } else {
        1.0
    };

    let a_cols: Vec<[f32; 3]> = inks
        .iter()
        .map(|ink| [1.0 - ink.rgb[0], 1.0 - ink.rgb[1], 1.0 - ink.rgb[2]])
        .collect();
    let pinv = compute_pinv_3xn(&a_cols);

    let mut plates: Vec<GrayImg> = Vec::with_capacity(inks.len());
    let mut ink_coverage: Vec<(String, f64)> = Vec::with_capacity(inks.len());
    let mut warnings: Vec<String> = Vec::new();

    for (j, ink) in inks.iter().enumerate() {
        let p = pinv[j];
        let mut plate_data = vec![0.0_f32; total_pixels];

        if total_pixels >= 4096 {
            plate_data
                .par_iter_mut()
                .zip(rgb.data.par_chunks_exact(3))
                .zip(alpha.data.par_iter())
                .for_each(|((dst, px), &al)| {
                    let r = (px[0] * rgb_scale).clamp(0.0, 1.0);
                    let g = (px[1] * rgb_scale).clamp(0.0, 1.0);
                    let b = (px[2] * rgb_scale).clamp(0.0, 1.0);
                    let a = (al * al_scale).clamp(0.0, 1.0);
                    let d0 = 1.0 - (r * a + (1.0 - a));
                    let d1 = 1.0 - (g * a + (1.0 - a));
                    let d2 = 1.0 - (b * a + (1.0 - a));
                    let mut v = (d0 * p[0] + d1 * p[1] + d2 * p[2]).clamp(0.0, 1.0);
                    if v < UNMIX_FLOOR {
                        v = 0.0;
                    }
                    *dst = v;
                });
        } else {
            for ((dst, px), &al) in plate_data
                .iter_mut()
                .zip(rgb.data.chunks_exact(3))
                .zip(alpha.data.iter())
            {
                let r = (px[0] * rgb_scale).clamp(0.0, 1.0);
                let g = (px[1] * rgb_scale).clamp(0.0, 1.0);
                let b = (px[2] * rgb_scale).clamp(0.0, 1.0);
                let a = (al * al_scale).clamp(0.0, 1.0);
                let d0 = 1.0 - (r * a + (1.0 - a));
                let d1 = 1.0 - (g * a + (1.0 - a));
                let d2 = 1.0 - (b * a + (1.0 - a));
                let mut v = (d0 * p[0] + d1 * p[1] + d2 * p[2]).clamp(0.0, 1.0);
                if v < UNMIX_FLOOR {
                    v = 0.0;
                }
                *dst = v;
            }
        }

        let non_zero: usize = if total_pixels >= 8192 {
            plate_data.par_iter().filter(|&&v| v > 0.0).count()
        } else {
            plate_data.iter().filter(|&&v| v > 0.0).count()
        };
        let frac = if total_pixels == 0 {
            0.0
        } else {
            non_zero as f64 / total_pixels as f64
        };
        if frac < LOW_COVERAGE_WARN_THRESHOLD {
            warnings.push(format!(
                "ink {:?} has very low coverage ({:.4}% < 0.05%); verify --inks colors match artwork",
                ink.name,
                frac * 100.0
            ));
        }

        ink_coverage.push((ink.name.clone(), frac));
        plates.push(GrayImg::from_vec(w, h, plate_data));
    }

    let mut art = PageArtwork::blank(w, h, dpi);
    art.name = name.to_string();
    let mut slot_idx = 0usize;
    for (ink, plate) in inks.iter().zip(plates.into_iter()) {
        if ink.name.eq_ignore_ascii_case("K") {
            art.line.insert("K".to_string(), plate);
        } else {
            let slot = SPOT_SLOTS[slot_idx];
            slot_idx += 1;
            art.spot.insert(slot.to_string(), plate);
            art.spot_colors.insert(slot.to_string(), ink.rgb);
        }
    }

    Ok(SpotUnmixResult {
        artwork: art,
        ink_coverage,
        warnings,
    })
}

/// Load an RGBA artwork image from disk and unmix it into spot-ink plates.
pub fn load_and_unmix_artwork(
    art_path: &Path,
    inks: &[SpotInk],
    dpi: f32,
) -> Result<SpotUnmixResult> {
    let (rgb, alpha) = crate::img::load_rgba_image(art_path)?;
    let name = art_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("artwork");
    unmix_artwork_rgb(&rgb, &alpha, inks, dpi, name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn test_parse_color_spec_formats() {
        // 6-digit hex with and without '#'
        let c1 = parse_color_spec("--paper", "#e8dcbd").unwrap();
        let c2 = parse_color_spec("--paper", "e8dcbd").unwrap();
        assert!(approx_eq(c1[0], 0xe8 as f32 / 255.0, 1e-6));
        assert!(approx_eq(c1[1], 0xdc as f32 / 255.0, 1e-6));
        assert!(approx_eq(c1[2], 0xbd as f32 / 255.0, 1e-6));
        assert_eq!(c1, c2);

        // Uppercase hex with quotes
        let c3 = parse_color_spec("--paper", " '#D8281E' ").unwrap();
        assert!(approx_eq(c3[0], 216.0 / 255.0, 1e-6));
        assert!(approx_eq(c3[1], 40.0 / 255.0, 1e-6));
        assert!(approx_eq(c3[2], 30.0 / 255.0, 1e-6));

        // 3-digit hex with and without '#'
        let w = parse_color_spec("--paper", "#fff").unwrap();
        assert_eq!(w, [1.0, 1.0, 1.0]);
        let k = parse_color_spec("--paper", "000").unwrap();
        assert_eq!(k, [0.0, 0.0, 0.0]);
        let orange = parse_color_spec("--paper", "#f80").unwrap();
        assert!(approx_eq(orange[0], 1.0, 1e-6));
        assert!(approx_eq(orange[1], (8 * 17) as f32 / 255.0, 1e-6));
        assert!(approx_eq(orange[2], 0.0, 1e-6));

        // Float triplets (bare and bracketed)
        let f1 = parse_color_spec("--paper", "0.91,0.86,0.74").unwrap();
        let f2 = parse_color_spec("--paper", "[0.91, 0.86, 0.74]").unwrap();
        assert_eq!(f1, [0.91, 0.86, 0.74]);
        assert_eq!(f1, f2);

        // 0..255 triplets (bare and bracketed)
        let u1 = parse_color_spec("--paper", "216,40,30").unwrap();
        let u2 = parse_color_spec("--paper", "[216, 40, 30]").unwrap();
        assert_eq!(u1, u2);
        assert!(approx_eq(u1[0], 216.0 / 255.0, 1e-6));
        assert!(approx_eq(u1[1], 40.0 / 255.0, 1e-6));
        assert!(approx_eq(u1[2], 30.0 / 255.0, 1e-6));

        // Reject invalid inputs
        assert!(parse_color_spec("--paper", "").is_err());
        assert!(parse_color_spec("--paper", "#12345").is_err());
        assert!(parse_color_spec("--paper", "1,2").is_err());
        assert!(parse_color_spec("--paper", "[256, 0, 0]").is_err());
        assert!(parse_color_spec("--paper", "[-1, 0, 0]").is_err());
        assert!(parse_color_spec("--paper", "[0.1, 0.2, 0.3").is_err());
    }

    #[test]
    fn test_parse_inks_json_preserves_order_and_formats() {
        // Non-alphabetical order: K, R, B (alphabetical would be B, K, R)
        let inks =
            parse_inks_spec(r#"{"K":[0,0,0],"R":[216,40,30],"B":[36,62,142]}"#).unwrap();
        let names: Vec<&str> = inks.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, vec!["K", "R", "B"]);
        assert_eq!(inks[0].rgb, [0.0, 0.0, 0.0]);
        assert!(approx_eq(inks[1].rgb[0], 216.0 / 255.0, 1e-6));
        assert!(approx_eq(inks[2].rgb[2], 142.0 / 255.0, 1e-6));

        // JSON hex strings
        let inks_hex = parse_inks_spec(r##"{"K":"#000000","R":"#d8281e"}"##).unwrap();
        assert_eq!(inks_hex[0].name, "K");
        assert_eq!(inks_hex[1].name, "R");
        assert!(approx_eq(inks_hex[1].rgb[0], 216.0 / 255.0, 1e-6));
        assert!(approx_eq(inks_hex[1].rgb[1], 40.0 / 255.0, 1e-6));
        assert!(approx_eq(inks_hex[1].rgb[2], 30.0 / 255.0, 1e-6));

        // JSON float array
        let inks_flt = parse_inks_spec(r##"{"R":[0.85, 0.16, 0.12],"K":"#000"}"##).unwrap();
        assert_eq!(inks_flt[0].name, "R");
        assert_eq!(inks_flt[0].rgb, [0.85, 0.16, 0.12]);
        assert_eq!(inks_flt[1].name, "K");
    }

    #[test]
    fn test_parse_inks_shorthand_formats() {
        let a = parse_inks_spec("K=#000,R=#d8281e").unwrap();
        let b = parse_inks_spec("K=#000000,R=#d8281e").unwrap();
        let c = parse_inks_spec("K=[0,0,0],R=[216,40,30]").unwrap();
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert_eq!(a[0].name, "K");
        assert_eq!(a[1].name, "R");

        // Preserves user order in shorthand too
        let d = parse_inks_spec("Z=#243e8e,A=#d8281e,K=#000").unwrap();
        let names: Vec<&str> = d.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, vec!["Z", "A", "K"]);
    }

    #[test]
    fn test_parse_inks_validation_errors() {
        // Empty
        assert!(parse_inks_spec("").is_err());
        assert!(parse_inks_spec("{}").is_err());

        // Duplicate exact name (JSON & shorthand)
        assert!(parse_inks_spec(r##"{"K":"#000","K":"#111"}"##).is_err());
        assert!(parse_inks_spec("R=#d8281e,R=#243e8e").is_err());

        // Case-insensitive duplicate K
        assert!(parse_inks_spec(r##"{"K":"#000","k":"#111"}"##).is_err());
        assert!(parse_inks_spec("K=#000,k=#111").is_err());

        // Pure white ink
        let white_err = parse_inks_spec(r##"{"K":"#000","W":"#ffffff"}"##)
            .unwrap_err()
            .to_string();
        assert!(white_err.contains("white"), "unexpected err: {white_err}");

        // > 4 non-K inks
        let err = parse_inks_spec("K=#000,A=#f00,B=#0f0,C=#00f,D=#ff0,E=#0ff")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("at most 4 non-K spot inks") && err.contains("got 5"),
            "unexpected err: {err}"
        );

        // Exactly 4 non-K inks + K is allowed (5 inks total)
        let ok5 = parse_inks_spec("K=#000,A=#f00,B=#0f0,C=#00f,D=#ff0").unwrap();
        assert_eq!(ok5.len(), 5);

        // Empty shorthand entry
        assert!(parse_inks_spec("K=#000,,R=#d8281e").is_err());
        assert!(parse_inks_spec("K=#000,").is_err());
    }

    #[test]
    fn test_unmix_1_2_3_and_4_inks_and_slot_ordering() {
        // 1 ink: K only
        {
            let inks = parse_inks_spec("K=#000000").unwrap();
            let mut rgb = RgbImg::filled(4, 1, [1.0, 1.0, 1.0]);
            rgb.set(1, 0, [0.0, 0.0, 0.0]);
            rgb.set(2, 0, [0.5, 0.5, 0.5]);
            rgb.set(3, 0, [0.985, 0.985, 0.985]); // absorption 0.015 < 0.03 -> floored to 0
            let alpha = GrayImg::filled(4, 1, 1.0);
            let res = unmix_artwork_rgb(&rgb, &alpha, &inks, 300.0, "one").unwrap();
            assert!(res.artwork.spot.is_empty());
            let k = &res.artwork.line["K"];
            assert_eq!(k.get(0, 0), 0.0);
            assert!(approx_eq(k.get(1, 0), 1.0, 1e-5));
            assert!(approx_eq(k.get(2, 0), 0.5, 1e-5));
            assert_eq!(k.get(3, 0), 0.0, "values < UNMIX_FLOOR must be zeroed");
        }

        // 2 inks: K + R
        {
            let inks = parse_inks_spec(r#"{"K":[0,0,0],"R":[216,40,30]}"#).unwrap();
            let r_col = inks[1].rgb;
            let mut rgb = RgbImg::filled(3, 1, [1.0, 1.0, 1.0]);
            rgb.set(1, 0, [0.0, 0.0, 0.0]);
            rgb.set(2, 0, r_col);
            let alpha = GrayImg::filled(3, 1, 1.0);
            let res = unmix_artwork_rgb(&rgb, &alpha, &inks, 300.0, "two").unwrap();
            assert!(res.artwork.line.contains_key("K"));
            assert!(res.artwork.spot.contains_key("S"));
            assert_eq!(res.artwork.spot_colors["S"], r_col);

            let k = &res.artwork.line["K"];
            let s = &res.artwork.spot["S"];
            // White -> 0 on both
            assert_eq!(k.get(0, 0), 0.0);
            assert_eq!(s.get(0, 0), 0.0);
            // Pure K -> ~1 on K, 0 on S
            assert!(approx_eq(k.get(1, 0), 1.0, 1e-4));
            assert_eq!(s.get(1, 0), 0.0);
            // Pure R -> 0 on K, ~1 on S
            assert_eq!(k.get(2, 0), 0.0);
            assert!(approx_eq(s.get(2, 0), 1.0, 1e-4));
        }

        // 3 inks: K + R + B (linearly independent) -> verify exact order S=R, Y=B
        {
            let inks =
                parse_inks_spec(r#"{"K":[0,0,0],"R":[216,40,30],"B":[36,62,142]}"#).unwrap();
            let r_col = inks[1].rgb;
            let b_col = inks[2].rgb;
            let mut rgb = RgbImg::filled(4, 1, [1.0, 1.0, 1.0]);
            rgb.set(1, 0, [0.0, 0.0, 0.0]);
            rgb.set(2, 0, r_col);
            rgb.set(3, 0, b_col);
            let alpha = GrayImg::filled(4, 1, 1.0);
            let res = unmix_artwork_rgb(&rgb, &alpha, &inks, 300.0, "three").unwrap();
            assert_eq!(res.artwork.spot_colors["S"], r_col);
            assert_eq!(res.artwork.spot_colors["Y"], b_col);

            let k = &res.artwork.line["K"];
            let s = &res.artwork.spot["S"];
            let y = &res.artwork.spot["Y"];
            // Pure white
            assert_eq!((k.get(0, 0), s.get(0, 0), y.get(0, 0)), (0.0, 0.0, 0.0));
            // Pure K
            assert!(approx_eq(k.get(1, 0), 1.0, 1e-4));
            assert_eq!(s.get(1, 0), 0.0);
            assert_eq!(y.get(1, 0), 0.0);
            // Pure R
            assert_eq!(k.get(2, 0), 0.0);
            assert!(approx_eq(s.get(2, 0), 1.0, 1e-4));
            assert_eq!(y.get(2, 0), 0.0);
            // Pure B
            assert_eq!(k.get(3, 0), 0.0);
            assert_eq!(s.get(3, 0), 0.0);
            assert!(approx_eq(y.get(3, 0), 1.0, 1e-4));
        }

        // 4 non-K inks -> slots S, Y, M, C in exact user order + minimum-norm pinv check
        {
            let inks = parse_inks_spec(
                r##"{"Red":"#d8281e","Blue":"#243e8e","Green":"#1f8a4c","Gold":"#e5a812"}"##,
            )
            .unwrap();
            let a_cols: Vec<[f32; 3]> = inks
                .iter()
                .map(|i| [1.0 - i.rgb[0], 1.0 - i.rgb[1], 1.0 - i.rgb[2]])
                .collect();
            let pinv = compute_pinv_3xn(&a_cols);
            assert_eq!(pinv.len(), 4);

            // Verify A * A^+ = I_3 for full row rank 3 x 4 matrix
            for r in 0..3 {
                for c in 0..3 {
                    let sum: f32 = a_cols
                        .iter()
                        .zip(pinv.iter())
                        .map(|(a, p)| a[r] * p[c])
                        .sum();
                    let expected = if r == c { 1.0 } else { 0.0 };
                    assert!(
                        approx_eq(sum, expected, 1e-5),
                        "A * A^+ [{r},{c}] = {sum}, expected {expected}"
                    );
                }
            }

            // Unmix test image with white + a blended target color
            let target_px = [0.45_f32, 0.35, 0.55];
            let mut rgb = RgbImg::filled(2, 1, [1.0, 1.0, 1.0]);
            rgb.set(1, 0, target_px);
            let alpha = GrayImg::filled(2, 1, 1.0);
            let res = unmix_artwork_rgb(&rgb, &alpha, &inks, 300.0, "four").unwrap();

            assert!(!res.artwork.line.contains_key("K"));
            for (slot, ink) in SPOT_SLOTS.iter().zip(inks.iter()) {
                assert_eq!(
                    res.artwork.spot_colors[*slot], ink.rgb,
                    "slot {slot} must match user-ordered ink {:?}",
                    ink.name
                );
                // White pixel -> 0 on every slot
                assert_eq!(res.artwork.spot[*slot].get(0, 0), 0.0);
                // Non-white pixel bounded in [0, 1] and respects UNMIX_FLOOR
                let v = res.artwork.spot[*slot].get(1, 0);
                assert!((0.0..=1.0).contains(&v));
                assert!(v == 0.0 || v >= UNMIX_FLOOR);
            }

            // Verify raw pinv minimum-norm reconstruction: A @ (pinv @ (1 - px)) == 1 - px
            let d = [1.0 - target_px[0], 1.0 - target_px[1], 1.0 - target_px[2]];
            let raw_cov: Vec<f32> = pinv
                .iter()
                .map(|p| d[0] * p[0] + d[1] * p[1] + d[2] * p[2])
                .collect();
            for ch in 0..3 {
                let recon: f32 = (0..4).map(|j| a_cols[j][ch] * raw_cov[j]).sum();
                assert!(
                    approx_eq(recon, d[ch], 1e-5),
                    "channel {ch}: recon {recon} vs {}",
                    d[ch]
                );
            }
        }
    }

    #[test]
    fn test_low_coverage_warning_threshold() {
        let inks = parse_inks_spec(r##"{"K":"#000000","R":"#d8281e"}"##).unwrap();

        // 100 x 100 = 10,000 pixels. Threshold = 0.0005 => 5 pixels.
        // 4 red pixels -> 0.0004 < 0.0005 -> warns on R; 100 black pixels -> no warning on K.
        let mut rgb = RgbImg::filled(100, 100, [1.0, 1.0, 1.0]);
        for x in 0..100 {
            rgb.set(x, 0, [0.0, 0.0, 0.0]);
        }
        for x in 0..4 {
            rgb.set(x, 1, inks[1].rgb);
        }
        let alpha = GrayImg::filled(100, 100, 1.0);
        let res_warn = unmix_artwork_rgb(&rgb, &alpha, &inks, 300.0, "warn").unwrap();
        assert_eq!(res_warn.warnings.len(), 1);
        assert!(res_warn.warnings[0].contains("\"R\""));
        assert!(res_warn.ink_coverage[1].1 < LOW_COVERAGE_WARN_THRESHOLD);

        // Add 1 more red pixel -> 5 / 10,000 = 0.0005 >= 0.0005 -> no warning!
        rgb.set(4, 1, inks[1].rgb);
        let res_ok = unmix_artwork_rgb(&rgb, &alpha, &inks, 300.0, "ok").unwrap();
        assert!(
            res_ok.warnings.is_empty(),
            "expected no warnings at threshold, got {:?}",
            res_ok.warnings
        );
    }
}
