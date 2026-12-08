//! Enhanced vintage 4-color CMYK offset lithography & Silver Age Ben-Day comic process.
//!
//! Features:
//! - Crisp unscreened black keyline extraction (`keep_black_line`) so typography, rules,
//!   and comic outlines stay razor-sharp without muddy C/M/Y misregistration fringes.
//! - Cached 17×17×17 Gauss-Newton Murray-Davies 4-color separation LUT parameterized by
//!   actual ink colors, densities, UCR/GCR (`ucr`), and black generation start (`black_start`).
//! - Optional Silver Age Ben-Day tint quantization (`ben_day`) on flat low-gradient fills.
//! - Per-plate halftone rosette screening (`C`/`M`/`Y`/`K`) with dot gain & compensation.
//! - Deterministic plate misregistration + seeded random jitter (`plate_jitter_um`).
//! - Physical wet-on-wet ink trapping (`trapping`) in Y → M → C → K printing order.
//! - Optional coated-magazine ink gloss sheen (`sheen`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rand::Rng;
use rayon::prelude::*;

use crate::img::{
    gaussian_filter_gray, luminance_rgb, max_filter_gray, min_filter_gray, rng_for, shift_gray,
    smooth_noise, srgb_to_linear_rgb, BorderMode, GrayImg, RgbImg,
};
use crate::press::{compensate_gain, dot_gain_curve, ink_transmittance, screen, ScreenOpts};
use crate::processes::{composite_artwork_rgb, ProcessCtx};

const LUT_N: usize = 17;
const CMYK_PRINT_ORDER: [&str; 4] = ["Y", "M", "C", "K"];

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CmykLutKey {
    c: ([u32; 3], u32),
    m: ([u32; 3], u32),
    y: ([u32; 3], u32),
    k: ([u32; 3], u32),
    ucr: u32,
    black_start: u32,
}

type CmykLutCache = HashMap<CmykLutKey, Arc<Vec<[f32; 4]>>>;

static CMYK_LUT_CACHE: OnceLock<Mutex<CmykLutCache>> = OnceLock::new();

#[inline]
fn rgb_bits(rgb: [f32; 3]) -> [u32; 3] {
    [rgb[0].to_bits(), rgb[1].to_bits(), rgb[2].to_bits()]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn ink_trans_density(ink_rgb: [f32; 3], density: f32) -> [f32; 3] {
    let t = ink_transmittance(ink_rgb);
    let d = density.max(0.05);
    [t[0].powf(d), t[1].powf(d), t[2].powf(d)]
}

/// Solve 3×3 linear system `M * x = b` via Cramer's rule in f64; returns `None` if singular.
#[inline]
fn solve_3x3(m: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    Some([
        (c00 * b[0] + c10 * b[1] + c20 * b[2]) * inv_det,
        (c01 * b[0] + c11 * b[1] + c21 * b[2]) * inv_det,
        (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv_det,
    ])
}

/// Build or fetch cached 17×17×17 Gauss-Newton Murray-Davies CMYK separation LUT.
pub(crate) fn cmyk_separation_lut(
    c_ink: ([f32; 3], f32),
    m_ink: ([f32; 3], f32),
    y_ink: ([f32; 3], f32),
    k_ink: ([f32; 3], f32),
    ucr: f32,
    black_start: f32,
) -> Arc<Vec<[f32; 4]>> {
    let key = CmykLutKey {
        c: (rgb_bits(c_ink.0), c_ink.1.to_bits()),
        m: (rgb_bits(m_ink.0), m_ink.1.to_bits()),
        y: (rgb_bits(y_ink.0), y_ink.1.to_bits()),
        k: (rgb_bits(k_ink.0), k_ink.1.to_bits()),
        ucr: ucr.to_bits(),
        black_start: black_start.to_bits(),
    };
    let cache = CMYK_LUT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Arc::clone(hit);
        }
    }

    let t_f32 = [
        ink_trans_density(c_ink.0, c_ink.1),
        ink_trans_density(m_ink.0, m_ink.1),
        ink_trans_density(y_ink.0, y_ink.1),
        ink_trans_density(k_ink.0, k_ink.1),
    ];
    let mut om_t = [[0.0_f64; 3]; 4];
    for ink in 0..4 {
        for ch in 0..3 {
            om_t[ink][ch] = 1.0 - t_f32[ink][ch] as f64;
        }
    }

    let inv_ln10 = 1.0 / std::f64::consts::LN_10;
    let total = LUT_N * LUT_N * LUT_N;
    let step = 1.0_f32 / ((LUT_N - 1) as f32);
    let bs = (black_start as f64).clamp(0.0, 0.95);
    let ucr_c = (ucr as f64).clamp(0.0, 1.0);
    let k_scale = 0.35 + 0.65 * ucr_c;

    let lut: Vec<[f32; 4]> = (0..total)
        .into_par_iter()
        .map(|idx| {
            let ri = idx / (LUT_N * LUT_N);
            let gi = (idx / LUT_N) % LUT_N;
            let bi = idx % LUT_N;
            if ri == LUT_N - 1 && gi == LUT_N - 1 && bi == LUT_N - 1 {
                return [0.0, 0.0, 0.0, 0.0];
            }

            let srgb = [ri as f32 * step, gi as f32 * step, bi as f32 * step];
            let lin = srgb_to_linear_rgb(srgb);
            let tgt = [lin[0] as f64, lin[1] as f64, lin[2] as f64];

            let tmax = tgt[0].max(tgt[1]).max(tgt[2]);
            let dark = 1.0 - tmax.powf(1.0 / 2.2);
            let k_raw = ((dark - bs) / (1.0 - bs).max(0.05))
                .clamp(0.0, 1.0)
                .powf(1.15);
            let k_val = (k_raw * k_scale).clamp(0.0, 1.0);

            let mut a = [
                (1.0 - tgt[0].powf(1.0 / 2.2)).clamp(0.0, 1.0) * 0.75,
                (1.0 - tgt[1].powf(1.0 / 2.2)).clamp(0.0, 1.0) * 0.75,
                (1.0 - tgt[2].powf(1.0 / 2.2)).clamp(0.0, 1.0) * 0.75,
            ];
            let dt = [
                -tgt[0].clamp(1e-3, 1.0).log10(),
                -tgt[1].clamp(1e-3, 1.0).log10(),
                -tgt[2].clamp(1e-3, 1.0).log10(),
            ];
            let k_factor = [
                1.0 - k_val * om_t[3][0],
                1.0 - k_val * om_t[3][1],
                1.0 - k_val * om_t[3][2],
            ];

            for _ in 0..55 {
                let mut err = [0.0_f64; 3];
                for ch in 0..3 {
                    let r_val = (1.0 - a[0] * om_t[0][ch])
                        * (1.0 - a[1] * om_t[1][ch])
                        * (1.0 - a[2] * om_t[2][ch])
                        * k_factor[ch];
                    let d = -r_val.clamp(1e-3, 1.0).log10();
                    err[ch] = d - dt[ch];
                }

                let mut j = [[0.0_f64; 3]; 3];
                let mut m = [[0.0_f64; 3]; 3];
                for ink in 0..3 {
                    for ch in 0..3 {
                        let denom = (1.0 - a[ink] * om_t[ink][ch]).max(1e-3);
                        let jv = om_t[ink][ch] / denom * inv_ln10;
                        j[ink][ch] = jv;
                        m[ch][ink] = jv + if ch == ink { 1e-3 } else { 0.0 };
                    }
                }

                let step_a = match solve_3x3(m, err) {
                    Some(s) => s,
                    None => {
                        let mut fb = [0.0_f64; 3];
                        for ink in 0..3 {
                            let num =
                                j[ink][0] * err[0] + j[ink][1] * err[1] + j[ink][2] * err[2];
                            let den = j[ink][0] * j[ink][0]
                                + j[ink][1] * j[ink][1]
                                + j[ink][2] * j[ink][2]
                                + 1e-3;
                            fb[ink] = num / den;
                        }
                        fb
                    }
                };

                for ink in 0..3 {
                    a[ink] = (a[ink] - 0.8 * step_a[ink]).clamp(0.0, 1.0);
                }
            }

            [a[0] as f32, a[1] as f32, a[2] as f32, k_val as f32]
        })
        .collect();

    let arc = Arc::new(lut);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, Arc::clone(&arc));
    }
    arc
}

/// Trilinearly interpolate the 17×17×17 CMYK LUT for a single sRGB pixel.
#[inline]
pub(crate) fn sample_cmyk_lut(lut: &[[f32; 4]], rgb: [f32; 3]) -> [f32; 4] {
    let max_i = (LUT_N - 1) as f32;
    let rf = rgb[0].clamp(0.0, 1.0) * max_i;
    let gf = rgb[1].clamp(0.0, 1.0) * max_i;
    let bf = rgb[2].clamp(0.0, 1.0) * max_i;

    let r0 = (rf.floor() as usize).min(LUT_N - 2);
    let g0 = (gf.floor() as usize).min(LUT_N - 2);
    let b0 = (bf.floor() as usize).min(LUT_N - 2);
    let r1 = r0 + 1;
    let g1 = g0 + 1;
    let b1 = b0 + 1;

    let fr = rf - r0 as f32;
    let fg = gf - g0 as f32;
    let fb = bf - b0 as f32;

    let s_r = LUT_N * LUT_N;
    let c000 = lut[r0 * s_r + g0 * LUT_N + b0];
    let c001 = lut[r0 * s_r + g0 * LUT_N + b1];
    let c010 = lut[r0 * s_r + g1 * LUT_N + b0];
    let c011 = lut[r0 * s_r + g1 * LUT_N + b1];
    let c100 = lut[r1 * s_r + g0 * LUT_N + b0];
    let c101 = lut[r1 * s_r + g0 * LUT_N + b1];
    let c110 = lut[r1 * s_r + g1 * LUT_N + b0];
    let c111 = lut[r1 * s_r + g1 * LUT_N + b1];

    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let x00 = c000[ch] + (c001[ch] - c000[ch]) * fb;
        let x01 = c010[ch] + (c011[ch] - c010[ch]) * fb;
        let x10 = c100[ch] + (c101[ch] - c100[ch]) * fb;
        let x11 = c110[ch] + (c111[ch] - c110[ch]) * fb;
        let y0 = x00 + (x01 - x00) * fg;
        let y1 = x10 + (x11 - x10) * fg;
        out[ch] = (y0 + (y1 - y0) * fr).clamp(0.0, 1.0);
    }
    out
}

/// Compute per-pixel keyline routing weights in `[0.0, 1.0]` when `keep_black_line` is enabled.
///
/// Distinguishes crisp black typography, rules, hairlines, registration crosshairs, and comic
/// outlines (including their neutral anti-aliased edge pixels) from smooth continuous-tone dark
/// grayscale gradients and photo shadows:
/// 1. Flood-fills smooth continuous-tone neutral gradients (`contrast5 < 0.12`) from mid-dark
///    neutrals (`lum in [0.16, 0.65]`) into adjacent smooth dark neutrals (`lum < 0.20`), so
///    even a grayscale ramp framed by a crisp 2px black border never bleeds into the keyline.
/// 2. Detects sharp neutral black-to-light transitions and anti-aliased edge pixels (strictly
///    darker than their local 3×3 max, preventing flat gray backgrounds next to black rules
///    from triggering) plus crisp black outlines on colored fills.
/// 3. Runs a bounded geodesic BFS inward through connected dark neutral stroke cores up to
///    `~1.7 mm` (`~20 px` at 300 DPI), covering bold display type (e.g., 116pt headlines)
///    without jumping across background gaps or entering smooth dark shadows, then continues
///    unboundedly into connected genuine solid neutral-black graphic interiors (`cont_tone_dark == 0`,
///    `chroma < 0.05`, deep black `lum < 0.11` or flat uniform dark fill `contrast5 < 0.04`) so
///    wide solid black shapes never drop out to screened CMYK rosettes in their centers.
pub(crate) fn compute_keyline_weights(lum: &[f32], chroma: &[f32], w: usize, h: usize, ppmm: f32) -> Vec<f32> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    // Separate neutral-only luminance channels so colored dark fills (e.g. deep navy) and
    // colored-against-colored AA transitions do not masquerade as neutral black strokes.
    let mut neutral_dark = vec![1.0f32; n];
    let mut neutral_bright = vec![0.0f32; n];
    neutral_dark
        .par_iter_mut()
        .zip(neutral_bright.par_iter_mut())
        .enumerate()
        .for_each(|(i, (nd, nb))| {
            if chroma[i] < 0.06 {
                let l = lum[i];
                *nd = l;
                *nb = l;
            }
        });

    let lum_img = GrayImg {
        w,
        h,
        data: lum.to_vec(),
    };
    let chroma_img = GrayImg {
        w,
        h,
        data: chroma.to_vec(),
    };
    let neutral_dark_img = GrayImg {
        w,
        h,
        data: neutral_dark,
    };
    let neutral_bright_img = GrayImg {
        w,
        h,
        data: neutral_bright,
    };

    let min5_neut = min_filter_gray(&neutral_dark_img, 5);
    let max5_neut_bright = max_filter_gray(&neutral_bright_img, 5);
    let min5_lum = min_filter_gray(&lum_img, 5);
    let max5_lum = max_filter_gray(&lum_img, 5);
    let max3_lum = max_filter_gray(&lum_img, 3);
    let min5_chroma = min_filter_gray(&chroma_img, 5);
    let max5_chroma = max_filter_gray(&chroma_img, 5);

    // 1. Identify smooth continuous-tone dark regions (neutral or low-gradient colored photo
    //    shadows) connected to smooth mid-dark tones. Requiring small 5x5 chroma range (`chr5`)
    //    prevents sharp flat-color-to-black graphic edges (e.g. red against black) from leaking.
    let mut smooth_mid_dark = vec![0u8; n];
    let mut smooth_dark_domain = vec![0u8; n];
    smooth_mid_dark
        .par_iter_mut()
        .zip(smooth_dark_domain.par_iter_mut())
        .enumerate()
        .for_each(|(i, (mid, dom))| {
            let c5 = max5_lum.data[i] - min5_lum.data[i];
            let chr5 = max5_chroma.data[i] - min5_chroma.data[i];
            if c5 < 0.12 && chr5 < 0.08 {
                let l = lum[i];
                if chroma[i] < 0.30 && (0.16..=0.65).contains(&l) {
                    *mid = 1;
                }
                if chroma[i] < 0.14 && l < 0.20 {
                    *dom = 1;
                }
            }
        });

    let mut cont_tone_dark = vec![0u8; n];
    let mut stack: Vec<usize> = Vec::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if smooth_dark_domain[idx] == 0 {
                continue;
            }
            let touches_mid = smooth_mid_dark[idx] != 0
                || (x > 0 && smooth_mid_dark[idx - 1] != 0)
                || (x + 1 < w && smooth_mid_dark[idx + 1] != 0)
                || (y > 0 && smooth_mid_dark[idx - w] != 0)
                || (y + 1 < h && smooth_mid_dark[idx + w] != 0);
            if touches_mid {
                cont_tone_dark[idx] = 1;
                stack.push(idx);
            }
        }
    }
    while let Some(idx) = stack.pop() {
        let x = idx % w;
        let y = idx / w;
        if x > 0 {
            let nb = idx - 1;
            if smooth_dark_domain[nb] != 0 && cont_tone_dark[nb] == 0 {
                cont_tone_dark[nb] = 1;
                stack.push(nb);
            }
        }
        if x + 1 < w {
            let nb = idx + 1;
            if smooth_dark_domain[nb] != 0 && cont_tone_dark[nb] == 0 {
                cont_tone_dark[nb] = 1;
                stack.push(nb);
            }
        }
        if y > 0 {
            let nb = idx - w;
            if smooth_dark_domain[nb] != 0 && cont_tone_dark[nb] == 0 {
                cont_tone_dark[nb] = 1;
                stack.push(nb);
            }
        }
        if y + 1 < h {
            let nb = idx + w;
            if smooth_dark_domain[nb] != 0 && cont_tone_dark[nb] == 0 {
                cont_tone_dark[nb] = 1;
                stack.push(nb);
            }
        }
    }

    // 2. Classify dark stroke cores, sharp AA edges, and sharp outlines over color fills.
    let mut dark_core = vec![0u8; n];
    let mut aa_weight = vec![0.0f32; n];
    let mut edge_seed = vec![0u8; n];

    dark_core
        .par_iter_mut()
        .zip(aa_weight.par_iter_mut())
        .zip(edge_seed.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((dc, aaw), seed))| {
            if cont_tone_dark[i] != 0 {
                return;
            }
            let l = lum[i];
            let c = chroma[i];
            let m5n = min5_neut.data[i];
            let x5l = max5_lum.data[i];
            let x5nb = max5_neut_bright.data[i];
            let x3l = max3_lum.data[i];

            let is_core = l < 0.15 && c < 0.06;
            if is_core {
                *dc = 1;
            }

            // Sharp neutral AA edge or thin hairline stroke pixel:
            // Must be strictly darker than its local 3x3 max so flat gray backgrounds next to
            // a crisp black rule stay on the screened CMYK plates.
            if c < 0.08 && l < 0.96 {
                let drop3 = x3l - l;
                if drop3 > 0.015 {
                    let near_black_core = m5n < 0.16 && x5l > 0.50 && (x5l - m5n) > 0.30;
                    let thin_hairline_on_light =
                        m5n < 0.30 && x5nb > 0.78 && (x5nb - m5n) > 0.42;
                    if near_black_core || thin_hairline_on_light {
                        let ew = smoothstep(0.015, 0.045, drop3);
                        *aaw = ew;
                        if ew >= 0.25 {
                            *seed = 1;
                        }
                    }
                }
            }

            // Crisp black outline over medium/dark colored fills (e.g. comic ink on orange/cyan/purple)
            if is_core {
                let c_diff = x5l - m5n;
                if c_diff > 0.18 || (c_diff > 0.10 && max5_chroma.data[i] > 0.12) {
                    *seed = 1;
                }
            }
        });

    // 3. Bounded geodesic BFS inward through connected dark neutral stroke cores.
    //    `~1.7 mm` (~20 px at 300 DPI) comfortably spans thick display type stems (e.g. 116pt).
    let max_dist = (1.7 * ppmm).round().clamp(10.0, 40.0) as usize;
    let mut stroke_core = vec![0u8; n];
    let mut frontier: Vec<usize> = Vec::new();
    let mut next_frontier: Vec<usize> = Vec::new();

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if dark_core[idx] == 0 {
                continue;
            }
            let touches_seed = edge_seed[idx] != 0
                || (x > 0 && edge_seed[idx - 1] != 0)
                || (x + 1 < w && edge_seed[idx + 1] != 0)
                || (y > 0 && edge_seed[idx - w] != 0)
                || (y + 1 < h && edge_seed[idx + w] != 0);
            if touches_seed {
                stroke_core[idx] = 1;
                frontier.push(idx);
            }
        }
    }

    for _ in 0..max_dist {
        if frontier.is_empty() {
            break;
        }
        next_frontier.clear();
        for &idx in &frontier {
            let x = idx % w;
            let y = idx / w;
            if x > 0 {
                let nb = idx - 1;
                if dark_core[nb] != 0 && stroke_core[nb] == 0 {
                    stroke_core[nb] = 1;
                    next_frontier.push(nb);
                }
            }
            if x + 1 < w {
                let nb = idx + 1;
                if dark_core[nb] != 0 && stroke_core[nb] == 0 {
                    stroke_core[nb] = 1;
                    next_frontier.push(nb);
                }
            }
            if y > 0 {
                let nb = idx - w;
                if dark_core[nb] != 0 && stroke_core[nb] == 0 {
                    stroke_core[nb] = 1;
                    next_frontier.push(nb);
                }
            }
            if y + 1 < h {
                let nb = idx + w;
                if dark_core[nb] != 0 && stroke_core[nb] == 0 {
                    stroke_core[nb] = 1;
                    next_frontier.push(nb);
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    // 3b. Continue flood-filling unboundedly into connected solid neutral-black graphic interiors.
    //     Every pixel reached at distance < max_dist already expanded all of its `dark_core`
    //     neighbors above, so `frontier` holds the exact remaining boundary wave.
    let is_solid_black_interior = |nb: usize| -> bool {
        if dark_core[nb] == 0 || chroma[nb] >= 0.05 {
            return false;
        }
        let c5 = max5_lum.data[nb] - min5_lum.data[nb];
        (lum[nb] < 0.11 && c5 < 0.08) || c5 < 0.04
    };
    while let Some(idx) = frontier.pop() {
        let x = idx % w;
        let y = idx / w;
        if x > 0 {
            let nb = idx - 1;
            if stroke_core[nb] == 0 && is_solid_black_interior(nb) {
                stroke_core[nb] = 1;
                frontier.push(nb);
            }
        }
        if x + 1 < w {
            let nb = idx + 1;
            if stroke_core[nb] == 0 && is_solid_black_interior(nb) {
                stroke_core[nb] = 1;
                frontier.push(nb);
            }
        }
        if y > 0 {
            let nb = idx - w;
            if stroke_core[nb] == 0 && is_solid_black_interior(nb) {
                stroke_core[nb] = 1;
                frontier.push(nb);
            }
        }
        if y + 1 < h {
            let nb = idx + w;
            if stroke_core[nb] == 0 && is_solid_black_interior(nb) {
                stroke_core[nb] = 1;
                frontier.push(nb);
            }
        }
    }

    // 4. Combine stroke cores + AA edge weights with smooth chroma roll-off.
    let mut weights = vec![0.0f32; n];
    weights
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, slot)| {
            let line_w = if stroke_core[i] != 0 {
                1.0
            } else {
                aa_weight[i]
            };
            if line_w <= 0.0 {
                return;
            }
            let chr_w = 1.0 - smoothstep(0.05, 0.11, chroma[i]);
            *slot = (line_w * chr_w).clamp(0.0, 1.0);
        });

    weights
}

/// Separate full-color sRGB artwork into `(C, M, Y, K)` continuous coverage plates
/// plus optional unscreened black keyline mask `k_line`.
fn separate_cmyk(
    src: &RgbImg,
    ctx: &ProcessCtx<'_>,
) -> ([GrayImg; 4], Option<GrayImg>) {
    let (w, h) = (src.w, src.h);
    let n = w * h;
    let pr = &ctx.params.press;
    let cp = &ctx.params.cmyk;

    let ink_col = |k: &str, def: [f32; 3]| pr.ink_colors.get(k).copied().unwrap_or(def);
    let ink_den = |k: &str| pr.ink_density.get(k).copied().unwrap_or(1.0);

    let lut = cmyk_separation_lut(
        (ink_col("C", [0.0, 0.58, 0.84]), ink_den("C")),
        (ink_col("M", [0.84, 0.13, 0.45]), ink_den("M")),
        (ink_col("Y", [0.98, 0.86, 0.10]), ink_den("Y")),
        (ink_col("K", [0.12, 0.11, 0.11]), ink_den("K")),
        cp.ucr,
        cp.black_start,
    );

    let keep_line = cp.keep_black_line;
    let mut c_data = vec![0.0f32; n];
    let mut m_data = vec![0.0f32; n];
    let mut y_data = vec![0.0f32; n];
    let mut k_data = vec![0.0f32; n];
    let mut kl_data = if keep_line {
        vec![0.0f32; n]
    } else {
        Vec::new()
    };

    if keep_line {
        let mut lum = vec![0.0f32; n];
        let mut chroma = vec![0.0f32; n];
        lum.par_iter_mut()
            .zip(chroma.par_iter_mut())
            .zip(src.data.par_chunks_exact(3))
            .for_each(|((l, ch), px)| {
                let r = px[0].clamp(0.0, 1.0);
                let g = px[1].clamp(0.0, 1.0);
                let b = px[2].clamp(0.0, 1.0);
                *l = luminance_rgb([r, g, b]);
                *ch = r.max(g).max(b) - r.min(g).min(b);
            });

        let route_w = compute_keyline_weights(&lum, &chroma, w, h, ctx.ppmm);

        c_data
            .par_iter_mut()
            .zip(m_data.par_iter_mut())
            .zip(y_data.par_iter_mut())
            .zip(k_data.par_iter_mut())
            .zip(kl_data.par_iter_mut())
            .zip(src.data.par_chunks_exact(3))
            .enumerate()
            .for_each(|(i, (((((cd, md), yd), kd), kld), px))| {
                let rgb = [
                    px[0].clamp(0.0, 1.0),
                    px[1].clamp(0.0, 1.0),
                    px[2].clamp(0.0, 1.0),
                ];
                let route = route_w[i];
                if route >= 0.9999 {
                    let k_cov = ((1.0 - lum[i]) / 0.96).clamp(0.0, 1.0);
                    *kld = k_cov;
                    *cd = 0.0;
                    *md = 0.0;
                    *yd = 0.0;
                    *kd = 0.0;
                } else {
                    let cmyk = sample_cmyk_lut(&lut, rgb);
                    if route <= 1e-5 {
                        *kld = 0.0;
                        *cd = cmyk[0];
                        *md = cmyk[1];
                        *yd = cmyk[2];
                        *kd = cmyk[3];
                    } else {
                        let k_cov = ((1.0 - lum[i]) / 0.96).clamp(0.0, 1.0);
                        let keep_cmyk = 1.0 - route;
                        *kld = k_cov * route;
                        *cd = cmyk[0] * keep_cmyk;
                        *md = cmyk[1] * keep_cmyk;
                        *yd = cmyk[2] * keep_cmyk;
                        *kd = cmyk[3] * keep_cmyk;
                    }
                }
            });
    } else {
        c_data
            .par_iter_mut()
            .zip(m_data.par_iter_mut())
            .zip(y_data.par_iter_mut())
            .zip(k_data.par_iter_mut())
            .zip(src.data.par_chunks_exact(3))
            .for_each(|((((cd, md), yd), kd), px)| {
                let rgb = [
                    px[0].clamp(0.0, 1.0),
                    px[1].clamp(0.0, 1.0),
                    px[2].clamp(0.0, 1.0),
                ];
                let cmyk = sample_cmyk_lut(&lut, rgb);
                *cd = cmyk[0];
                *md = cmyk[1];
                *yd = cmyk[2];
                *kd = cmyk[3];
            });
    }

    let plates = [
        GrayImg { w, h, data: c_data },
        GrayImg { w, h, data: m_data },
        GrayImg { w, h, data: y_data },
        GrayImg { w, h, data: k_data },
    ];
    let k_line = if keep_line {
        Some(GrayImg {
            w,
            h,
            data: kl_data,
        })
    } else {
        None
    };
    (plates, k_line)
}

/// Apply subtle Silver Age Ben-Day tint quantization (toward 0/25/50/75/100% steps)
/// on flat low-gradient comic color fills while keeping smooth gradients readable.
fn apply_ben_day_quantization(src: &RgbImg, plates: &mut [GrayImg; 4]) {
    apply_ben_day_quantization_strength(src, plates, 1.0);
}

/// Parameterized Ben-Day tint quantization (`strength` in `0..=1`, where `1.0` matches `cmyk::render`).
pub(crate) fn apply_ben_day_quantization_strength(
    src: &RgbImg,
    plates: &mut [GrayImg; 4],
    strength: f32,
) {
    let (w, h) = (src.w, src.h);
    let s = strength.clamp(0.0, 2.0);
    if w < 3 || h < 3 || s <= 1e-5 {
        return;
    }

    let lum: Vec<f32> = src
        .data
        .par_chunks_exact(3)
        .map(|px| luminance_rgb([px[0], px[1], px[2]]))
        .collect();

    let mut flat_weight = vec![0.0f32; w * h];
    flat_weight
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for (x, slot) in row.iter_mut().enumerate() {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let gx = (lum[y * w + xp] - lum[y * w + xm]).abs();
                let gy = (lum[yp * w + x] - lum[ym * w + x]).abs();
                let grad = gx + gy;
                *slot = 1.0 - smoothstep(0.02, 0.11, grad);
            }
        });

    for plate in plates.iter_mut().take(3) {
        plate
            .data
            .par_iter_mut()
            .zip(flat_weight.par_iter())
            .for_each(|(v, &fw)| {
                if *v <= 0.015 {
                    return;
                }
                let snapped = (*v * 4.0).round() * 0.25;
                let blend = (0.36 * s * fw).clamp(0.0, 1.0);
                *v = (*v + (snapped - *v) * blend).clamp(0.0, 1.0);
            });
    }
}

/// Treat extracted black keyline with subtle vintage ink spread and edge roughness
/// while keeping typography and borders crisp.
pub(crate) fn treat_keyline(k_line: &GrayImg, ink_spread_um: f32, ppmm: f32, seed: i64) -> GrayImg {
    if !k_line.any_nonzero() {
        return k_line.clone();
    }
    let spread_px = (ink_spread_um / 1000.0 * ppmm * 0.35).clamp(0.0, 1.2);
    let blurred = if spread_px > 0.15 {
        gaussian_filter_gray(k_line, spread_px, spread_px, BorderMode::Reflect)
    } else {
        k_line.clone()
    };

    let mut rng = rng_for(seed, "cmyk_keyline_rough");
    let rough = smooth_noise(k_line.h, k_line.w, (0.06 * ppmm).max(0.55), (1.0, 1.0), &mut rng);
    let rough_amp = (ink_spread_um / 1000.0 * ppmm * 0.28).clamp(0.02, 0.22);

    let data: Vec<f32> = k_line
        .data
        .par_iter()
        .zip(blurred.data.par_iter())
        .zip(rough.data.par_iter())
        .map(|((&orig, &bl), &rv)| {
            // Slight spread gain plus micro-roughness only on edge pixels
            let base = (orig.max(bl * 1.08)).clamp(0.0, 1.0);
            if base <= 0.01 {
                return 0.0;
            }
            if orig >= 0.98 && bl >= 0.95 {
                return 1.0;
            }
            let edge_band = (base * (1.0 - base) * 4.0).clamp(0.0, 1.0);
            let perturbed = base + rv * rough_amp * edge_band;
            smoothstep(0.28, 0.72, perturbed).max(orig * 0.92).clamp(0.0, 1.0)
        })
        .collect();

    GrayImg {
        w: k_line.w,
        h: k_line.h,
        data,
    }
}

/// Apply directional slur to a screened coverage map when `slur_px >= 0.3`.
fn apply_slur(cov: &GrayImg, slur_px: f32, angle_deg: f32) -> GrayImg {
    if slur_px < 0.3 {
        return cov.clone();
    }
    let t = angle_deg.to_radians();
    let sx = (t.cos().abs() * slur_px).max(0.01);
    let sy = (t.sin().abs() * slur_px).max(0.01);
    let blurred = gaussian_filter_gray(cov, sy, sx, BorderMode::Reflect);
    let data: Vec<f32> = cov
        .data
        .par_iter()
        .zip(blurred.data.par_iter())
        .map(|(&a, &b)| a.max(0.55 * b))
        .collect();
    GrayImg {
        w: cov.w,
        h: cov.h,
        data,
    }
}

/// Render enhanced vintage 4-color CMYK offset / Ben-Day comic print onto linear-RGB `paper_lin`.
pub fn render(mut paper_lin: RgbImg, ctx: &ProcessCtx<'_>, notes: &mut Vec<String>) -> RgbImg {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 {
        return paper_lin;
    }

    let cp = &ctx.params.cmyk;
    let pr = &ctx.params.press;
    let src = composite_artwork_rgb(ctx.artwork, w, h, ctx.scale);

    // 1. Separate RGB -> (C, M, Y, K) + optional crisp black keyline
    let (mut plates, k_line_opt) = separate_cmyk(&src, ctx);

    // 2. Optional Silver Age Ben-Day tint quantization
    if cp.ben_day {
        apply_ben_day_quantization(&src, &mut plates);
    }

    // 3. Dot gain compensation + dot gain + halftone rosette screening
    let period_px = ctx.dpi / pr.lpi.max(1.0);
    if period_px < crate::press::MIN_SCREEN_PERIOD_PX && pr.screening == "am" {
        notes.push(format!(
            "cmyk: screen period {period_px:.2} px printed as continuous tone"
        ));
    }

    let names = ["C", "M", "Y", "K"];
    let default_angles = [15.0_f32, 75.0_f32, 0.0_f32, 45.0_f32];
    let mut screened_map: HashMap<&str, GrayImg> = HashMap::with_capacity(4);

    for (idx, &ink) in names.iter().enumerate() {
        let mut cov = std::mem::replace(&mut plates[idx], GrayImg::zeros(0, 0));
        if pr.dot_gain.abs() > 1e-5 {
            if pr.gain_compensation > 1e-5 && (pr.gain_compensation - 1.0).abs() > 1e-5 {
                let comp = compensate_gain(&cov, pr.dot_gain, pr.gain_compensation);
                cov = dot_gain_curve(&comp, pr.dot_gain);
            } else if pr.gain_compensation <= 1e-5 {
                cov = dot_gain_curve(&cov, pr.dot_gain);
            }
            // If gain_compensation == 1.0 and dot_gain > 0, compensate + curve is identity.
        }

        let angle_deg = pr
            .angles
            .get(ink)
            .copied()
            .unwrap_or(default_angles[idx]);
        let opts = ScreenOpts {
            period_px,
            angle_deg,
            shape: &pr.dot_shape,
            screening: &pr.screening,
            fm_dot_px: pr.fm_dot_um / 1000.0 * ctx.ppmm,
            seed: ctx.seed,
            ink,
            offset: (0.0, 0.0),
            s: None,
            roughness_px: pr.dot_roughness_um / 1000.0 * ctx.ppmm,
            min_dot: pr.min_dot,
            plug: pr.shadow_plug,
            dot_noise: pr.dot_noise,
            grid_drift: pr.grid_drift,
            gain_variation: pr.picture_gain_variation,
            alias: pr.scan_alias,
        };
        let mut sc = screen(&cov, &opts);
        if pr.dot_blur_um > 0.0 {
            let sbl = pr.dot_blur_um / 1000.0 * ctx.ppmm;
            if sbl > 0.2 {
                sc = gaussian_filter_gray(&sc, sbl, sbl, BorderMode::Reflect);
            }
        }
        screened_map.insert(ink, sc);
    }

    // 4. Merge crisp black keyline onto screened K plate
    if let Some(k_line) = k_line_opt {
        if k_line.any_nonzero() {
            let k_inked = treat_keyline(&k_line, pr.ink_spread_um, ctx.ppmm, ctx.seed);
            if let Some(k_scr) = screened_map.get_mut("K") {
                k_scr
                    .data
                    .par_iter_mut()
                    .zip(k_inked.data.par_iter())
                    .for_each(|(ks, &kl)| {
                        *ks = (1.0 - (1.0 - kl) * (1.0 - *ks)).clamp(0.0, 1.0);
                    });
            }
        }
    }

    // 5. Plate misregistration + seeded jitter + wet-on-wet trapping in Y -> M -> C -> K order
    let mut rng_ink = rng_for(ctx.seed, "cmyk_ink");
    let dv = if pr.density_variation > 0.0 {
        Some(smooth_noise(
            h,
            w,
            (pr.density_variation_mm * ctx.ppmm).max(2.0),
            (1.0, 1.0),
            &mut rng_ink,
        ))
    } else {
        None
    };

    const EXP_LUT_N: usize = 1024;
    const EXP_LUT_MAX: f32 = 3.0;
    const EXP_LUT_SCALE: f32 = (EXP_LUT_N as f32) / EXP_LUT_MAX;

    let mut wet_ink = vec![0.0f32; w * h];
    let trapping = cp.trapping.clamp(0.0, 1.0);
    let slur_px = pr.slur_um / 1000.0 * ctx.ppmm;

    for ink in CMYK_PRINT_ORDER {
        let Some(mut plate) = screened_map.remove(ink) else {
            continue;
        };

        // Plate shift: configured misregistration + deterministic jitter
        let [mx, my] = pr
            .misregistration_um
            .get(ink)
            .copied()
            .unwrap_or([0.0, 0.0]);
        let (jx, jy) = if cp.plate_jitter_um > 0.0 {
            let mut jrng = rng_for(ctx.seed, &format!("cmyk_jitter_{ink}"));
            (
                jrng.gen_range(-1.0_f32..=1.0_f32) * cp.plate_jitter_um,
                jrng.gen_range(-1.0_f32..=1.0_f32) * cp.plate_jitter_um,
            )
        } else {
            (0.0, 0.0)
        };
        let dx = (mx + jx) / 1000.0 * ctx.ppmm;
        let dy = (my + jy) / 1000.0 * ctx.ppmm;
        if dx.abs() >= 1e-3 || dy.abs() >= 1e-3 {
            plate = shift_gray(&plate, dx, dy, BorderMode::Constant(0.0));
        }
        if slur_px >= 0.3 {
            plate = apply_slur(&plate, slur_px, pr.slur_angle_deg);
        }

        let def_col = match ink {
            "C" => [0.0, 0.58, 0.84],
            "M" => [0.84, 0.13, 0.45],
            "Y" => [0.98, 0.86, 0.10],
            _ => [0.12, 0.11, 0.11],
        };
        let col = pr.ink_colors.get(ink).copied().unwrap_or(def_col);
        let t_rgb = ink_transmittance(col);
        let ln_t = [t_rgb[0].ln(), t_rgb[1].ln(), t_rgb[2].ln()];

        let mut exp_lut = [[0.0f32; 3]; EXP_LUT_N + 1];
        for (i, slot) in exp_lut.iter_mut().enumerate() {
            let d_val = (i as f64) * (EXP_LUT_MAX as f64 / EXP_LUT_N as f64);
            slot[0] = (ln_t[0] as f64 * d_val).exp() as f32;
            slot[1] = (ln_t[1] as f64 * d_val).exp() as f32;
            slot[2] = (ln_t[2] as f64 * d_val).exp() as f32;
        }

        let base_dens = pr.ink_density.get(ink).copied().unwrap_or(1.0);
        let grain = if pr.ink_grain > 0.0 {
            let g0 = smooth_noise(h, w, (0.05 * ctx.ppmm).max(0.5), (1.0, 1.0), &mut rng_ink);
            let g1 = smooth_noise(h, w, (2.0 * ctx.ppmm).max(2.0), (1.0, 1.0), &mut rng_ink);
            Some((g0, g1))
        } else {
            None
        };

        let dv_amt = pr.density_variation;
        let grain_amt = pr.ink_grain;

        paper_lin
            .data
            .par_chunks_exact_mut(w * 3)
            .zip(wet_ink.par_chunks_exact_mut(w))
            .enumerate()
            .for_each(|(y, (out_row, wet_row))| {
                let row_off = y * w;
                for (x, wet_slot) in wet_row.iter_mut().enumerate() {
                    let idx = row_off + x;
                    let raw_cov = plate.data[idx].clamp(0.0, 1.0);
                    if raw_cov <= 1e-5 {
                        continue;
                    }

                    let prev_wet = (*wet_slot).clamp(0.0, 1.0);
                    let eff_cov = (raw_cov * (1.0 - (1.0 - trapping) * prev_wet)).clamp(0.0, 1.0);
                    *wet_slot = (*wet_slot + eff_cov * 0.85).min(1.5);

                    let mut dens = base_dens;
                    if let Some(ref dv_img) = dv {
                        dens *= 1.0 + dv_amt * dv_img.data[idx];
                    }
                    if let Some((ref g0, ref g1)) = grain {
                        let g = 0.9 * g0.data[idx] + 0.35 * g1.data[idx];
                        dens *= (1.0 + grain_amt * g).clamp(0.35, 1.85);
                    }
                    dens = dens.clamp(0.05, EXP_LUT_MAX);

                    let pos = dens * EXP_LUT_SCALE;
                    let i = (pos as usize).min(EXP_LUT_N - 1);
                    let frac = pos - (i as f32);
                    let a = exp_lut[i];
                    let b = exp_lut[i + 1];
                    let tm0 = a[0] + (b[0] - a[0]) * frac;
                    let tm1 = a[1] + (b[1] - a[1]) * frac;
                    let tm2 = a[2] + (b[2] - a[2]) * frac;

                    let p = x * 3;
                    out_row[p] = (out_row[p] * (1.0 - eff_cov * (1.0 - tm0))).clamp(0.0, 1.0);
                    out_row[p + 1] =
                        (out_row[p + 1] * (1.0 - eff_cov * (1.0 - tm1))).clamp(0.0, 1.0);
                    out_row[p + 2] =
                        (out_row[p + 2] * (1.0 - eff_cov * (1.0 - tm2))).clamp(0.0, 1.0);
                }
            });
    }

    // 6. Coated-magazine glossy ink sheen modulation
    if cp.sheen > 0.0 {
        let mut srng = rng_for(ctx.seed, "cmyk_sheen");
        let mottle = smooth_noise(h, w, (9.0 * ctx.ppmm).max(2.0), (1.0, 1.0), &mut srng);
        let sheen = cp.sheen.clamp(0.0, 1.0);
        let inv_w = 1.0 / (w.saturating_sub(1).max(1) as f32);
        let inv_h = 1.0 / (h.saturating_sub(1).max(1) as f32);

        paper_lin
            .data
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, out_row)| {
                let ny = y as f32 * inv_h;
                let row_off = y * w;
                for x in 0..w {
                    let nx = x as f32 * inv_w;
                    let idx = row_off + x;
                    let ink_load = wet_ink[idx].clamp(0.0, 1.0);
                    // Broad soft diagonal specular band across the glossy sheet
                    let diag = 0.65 * nx + 0.35 * ny - 0.38;
                    let spec_band = (-diag * diag * 7.5).exp();
                    let lift = sheen
                        * (0.045 * ink_load * spec_band
                            + 0.012 * mottle.data[idx] * (0.25 + 0.75 * ink_load));
                    let p = x * 3;
                    out_row[p] = (out_row[p] + lift).clamp(0.0, 1.0);
                    out_row[p + 1] = (out_row[p + 1] + lift).clamp(0.0, 1.0);
                    out_row[p + 2] = (out_row[p + 2] + lift).clamp(0.0, 1.0);
                }
            });
    }

    paper_lin
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{PageArtwork, PressParams};

    fn make_artwork(src: RgbImg) -> PageArtwork {
        PageArtwork {
            size_px: (src.w, src.h),
            dpi: 300.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(src),
            name: "test".to_string(),
        }
    }

    fn base_params() -> PressParams {
        let mut p = PressParams::default();
        p.cmyk.enabled = true;
        p.press.lpi = 55.0;
        p.press.dot_gain = 0.14;
        p.press.gain_compensation = 0.5;
        p
    }

    #[test]
    fn test_cmyk_determinism() {
        let (w, h) = (64, 64);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in 8..56 {
            for x in 8..56 {
                src.set(x, y, [x as f32 / 64.0, y as f32 / 64.0, 0.35]);
            }
        }
        let art = make_artwork(src);
        let mut params = base_params();
        params.cmyk.ben_day = true;
        params.cmyk.plate_jitter_um = 20.0;
        params.cmyk.sheen = 0.12;
        let paper = RgbImg::filled(w, h, [0.92, 0.90, 0.85]);

        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 42,
            block: false,
        };
        let mut n1 = Vec::new();
        let mut n2 = Vec::new();
        let out1 = render(paper.clone(), &ctx, &mut n1);
        let out2 = render(paper, &ctx, &mut n2);
        assert_eq!(out1.data, out2.data);
    }

    #[test]
    fn test_cmyk_color_preservation() {
        let (w, h) = (96, 32);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        // Left: saturated red, Middle: cyan, Right: bright yellow
        for y in 4..28 {
            for x in 4..28 {
                src.set(x, y, [0.90, 0.14, 0.12]);
            }
            for x in 36..60 {
                src.set(x, y, [0.06, 0.65, 0.85]);
            }
            for x in 68..92 {
                src.set(x, y, [0.96, 0.86, 0.10]);
            }
        }
        let art = make_artwork(src);
        let params = base_params();
        let paper = RgbImg::filled(w, h, [0.95, 0.94, 0.91]);
        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 7,
            block: false,
        };
        let mut notes = Vec::new();
        let out = render(paper, &ctx, &mut notes);

        let mean_patch = |x0: usize, x1: usize| -> [f32; 3] {
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for y in 8..24 {
                for x in x0..x1 {
                    let px = out.get(x, y);
                    sum[0] += px[0];
                    sum[1] += px[1];
                    sum[2] += px[2];
                    cnt += 1.0;
                }
            }
            [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt]
        };

        let red = mean_patch(8, 24);
        let cyan = mean_patch(40, 56);
        let yellow = mean_patch(72, 88);

        assert!(
            red[0] > red[1] * 1.8 && red[0] > red[2] * 1.8,
            "red patch not red: {red:?}"
        );
        assert!(
            cyan[2] > cyan[0] * 1.8 && cyan[1] > cyan[0] * 1.5,
            "cyan patch not cyan: {cyan:?}"
        );
        assert!(
            yellow[0] > yellow[2] * 2.0 && yellow[1] > yellow[2] * 1.8,
            "yellow patch not yellow: {yellow:?}"
        );
    }

    #[test]
    fn test_cmyk_ucr_shifts_neutral_gray_to_k() {
        let (w, h) = (32, 32);
        let src = RgbImg::filled(w, h, [0.42, 0.42, 0.42]);
        let art = make_artwork(src.clone());

        let mut p_low = base_params();
        p_low.cmyk.ucr = 0.0;
        p_low.cmyk.black_start = 0.20;
        p_low.cmyk.keep_black_line = false;
        let ctx_low = ProcessCtx {
            artwork: &art,
            params: &p_low,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 1,
            block: false,
        };
        let (plates_low, _) = separate_cmyk(&src, &ctx_low);

        let mut p_high = p_low.clone();
        p_high.cmyk.ucr = 1.0;
        let ctx_high = ProcessCtx {
            artwork: &art,
            params: &p_high,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 1,
            block: false,
        };
        let (plates_high, _) = separate_cmyk(&src, &ctx_high);

        let k_low = plates_low[3].mean();
        let k_high = plates_high[3].mean();
        let cmy_low = plates_low[0].mean() + plates_low[1].mean() + plates_low[2].mean();
        let cmy_high = plates_high[0].mean() + plates_high[1].mean() + plates_high[2].mean();

        assert!(
            k_high > k_low + 0.15,
            "higher UCR should increase K plate: k_low={k_low}, k_high={k_high}"
        );
        assert!(
            cmy_high < cmy_low - 0.15,
            "higher UCR should reduce C+M+Y under-color: cmy_low={cmy_low}, cmy_high={cmy_high}"
        );
    }

    #[test]
    fn test_cmyk_misregistration_shifts_plates() {
        let (w, h) = (64, 64);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in 20..44 {
            for x in 20..44 {
                src.set(x, y, [0.05, 0.58, 0.84]); // Pure cyan square
            }
        }
        let art = make_artwork(src);
        let paper = RgbImg::filled(w, h, [0.95, 0.95, 0.95]);

        let mut p0 = base_params();
        p0.press.misregistration_um.insert("C".to_string(), [0.0, 0.0]);
        p0.cmyk.plate_jitter_um = 0.0;
        let ctx0 = ProcessCtx {
            artwork: &art,
            params: &p0,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 3,
            block: false,
        };
        let mut notes = Vec::new();
        let out0 = render(paper.clone(), &ctx0, &mut notes);

        let mut p1 = p0.clone();
        p1.press
            .misregistration_um
            .insert("C".to_string(), [500.0, 0.0]); // ~6px right shift
        let ctx1 = ProcessCtx {
            artwork: &art,
            params: &p1,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 3,
            block: false,
        };
        let out1 = render(paper, &ctx1, &mut notes);

        // Pixels just to the right of the original square (x=46..49, y=32) should now have cyan ink
        // (lower red channel than unshifted paper)
        let r_unshifted: f32 = (46..50).map(|x| out0.get(x, 32)[0]).sum::<f32>() / 4.0;
        let r_shifted: f32 = (46..50).map(|x| out1.get(x, 32)[0]).sum::<f32>() / 4.0;
        assert!(
            r_shifted < r_unshifted - 0.25,
            "expected shifted cyan plate at x=46..50: unshifted_r={r_unshifted}, shifted_r={r_shifted}"
        );
    }

    #[test]
    fn test_cmyk_keep_black_line_suppresses_aa_cmy_fringe() {
        let (w, h) = (64, 48);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);

        // 1. Crisp 2px horizontal black rule at y=10..12 flanked by neutral AA edge pixels
        for x in 8..56 {
            src.set(x, 8, [0.88, 0.88, 0.88]); // soft 2nd-ring AA
            src.set(x, 9, [0.45, 0.45, 0.45]); // 1st-ring AA
            src.set(x, 10, [0.05, 0.05, 0.05]); // solid black core
            src.set(x, 11, [0.05, 0.05, 0.05]); // solid black core
            src.set(x, 12, [0.72, 0.72, 0.72]); // 1st-ring AA
        }

        // 2. Thick 16px display-type stroke block at x=20..36, y=22..38 with AA border
        for y in 21..39 {
            for x in 19..37 {
                let on_border = y == 21 || y == 38 || x == 19 || x == 36;
                let v = if on_border { 0.55 } else { 0.05 };
                src.set(x, y, [v, v, v]);
            }
        }

        let art = make_artwork(src.clone());
        let mut params = base_params();
        params.cmyk.keep_black_line = true;
        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 11,
            block: false,
        };

        let (plates, k_line_opt) = separate_cmyk(&src, &ctx);
        let k_line = k_line_opt.expect("keep_black_line=true must produce k_line plate");

        // Check AA edge pixels along the horizontal rule (x=16..48)
        for &(y, expected_lum) in &[(8usize, 0.88f32), (9, 0.45), (12, 0.72)] {
            let expected_kl = ((1.0 - expected_lum) / 0.96).clamp(0.0, 1.0);
            for x in 16..48 {
                let c = plates[0].get(x, y);
                let m = plates[1].get(x, y);
                let yp = plates[2].get(x, y);
                let ks = plates[3].get(x, y);
                let kl = k_line.get(x, y);
                assert!(
                    c < 0.05 && m < 0.05 && yp < 0.05 && ks < 0.05,
                    "CMY/K_screened fringe not suppressed at AA edge ({x},{y}) lum={expected_lum}: C={c}, M={m}, Y={yp}, K_scr={ks}"
                );
                assert!(
                    (kl - expected_kl).abs() < 0.05,
                    "k_line should carry AA edge coverage at ({x},{y}): got {kl}, expected {expected_kl}"
                );
            }
        }

        // Check solid rule core (y=10..12) and interior of thick 16px stroke (center 28,30)
        for &(x, y) in &[(32usize, 10usize), (32, 11), (28, 30), (20, 22)] {
            assert!(
                plates[0].get(x, y) < 0.05
                    && plates[1].get(x, y) < 0.05
                    && plates[2].get(x, y) < 0.05
                    && plates[3].get(x, y) < 0.05,
                "CMY/K_screened should be suppressed on black stroke core ({x},{y})"
            );
            assert!(
                k_line.get(x, y) > 0.95,
                "k_line should be solid on black stroke core ({x},{y}): got {}",
                k_line.get(x, y)
            );
        }

        // Check AA border of the thick stroke block
        let bx = 19;
        let by = 30;
        assert!(
            plates[0].get(bx, by) < 0.05
                && plates[1].get(bx, by) < 0.05
                && plates[2].get(bx, by) < 0.05,
            "CMY fringe not suppressed on thick stroke AA border"
        );
        assert!(
            (k_line.get(bx, by) - ((1.0 - 0.55) / 0.96)).abs() < 0.05,
            "k_line should carry thick stroke AA border coverage: got {}",
            k_line.get(bx, by)
        );
    }

    #[test]
    fn test_cmyk_grayscale_ramp_no_seam() {
        let (w, h) = (256, 32);
        let mut src = RgbImg::zeros(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = 1.0 - (x as f32 / (w - 1) as f32);
                src.set(x, y, [v, v, v]);
            }
        }

        let art = make_artwork(src.clone());
        let mut params = base_params();
        params.cmyk.keep_black_line = true;
        params.press.density_variation = 0.0;
        params.press.ink_grain = 0.0;
        params.cmyk.plate_jitter_um = 0.0;
        let paper = RgbImg::filled(w, h, [0.95, 0.95, 0.95]);

        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 5,
            block: false,
        };

        // 1. Separation must not route smooth continuous-tone ramp to unscreened k_line
        let (_plates, k_line_opt) = separate_cmyk(&src, &ctx);
        let k_line = k_line_opt.expect("keep_black_line=true returns k_line");
        assert!(
            k_line.max() < 1e-4,
            "smooth grayscale ramp should not trigger k_line: max={}",
            k_line.max()
        );

        // 2. Rendered column-mean luminance across the 65%-95% region (x=166..243)
        //    must decrease smoothly without an abrupt step discontinuity around 80-85%.
        let mut notes = Vec::new();
        let out = render(paper, &ctx, &mut notes);

        let col_lum: Vec<f32> = (0..w)
            .map(|x| {
                let mut sum = 0.0f32;
                for y in 0..h {
                    sum += luminance_rgb(out.get(x, y));
                }
                sum / h as f32
            })
            .collect();

        // Average over 8px bins (spanning > 1.4 halftone screen periods at 55 LPI / 300 DPI)
        // across 65%..95% (x=166..246 -> 10 bins of 8px)
        let bins: Vec<f32> = (166..246)
            .step_by(8)
            .map(|x0| col_lum[x0..x0 + 8].iter().sum::<f32>() / 8.0)
            .collect();

        assert!(
            *bins.first().unwrap() > *bins.last().unwrap() + 0.04,
            "ramp should darken across 65%..95%: bins={bins:?}"
        );
        for pair in bins.windows(2) {
            let drop = pair[0] - pair[1];
            assert!(
                drop > -0.015 && drop < 0.045,
                "abrupt seam or reversal detected in 65%-95% grayscale ramp: bins={bins:?}, drop={drop}"
            );
        }
    }

    #[test]
    fn test_cmyk_keep_black_line_preserves_large_solid_black_interior() {
        let (w, h) = (160, 160);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        // Colored band along bottom half background to exercise both white and colored edges
        for y in 80..h {
            for x in 0..w {
                src.set(x, y, [0.92, 0.72, 0.24]);
            }
        }
        // Large 120x120 solid black rectangle (60 px from every edge to center (80, 80),
        // well beyond 2 * max_dist at 300 DPI)
        for y in 20..140 {
            for x in 20..140 {
                src.set(x, y, [0.03, 0.03, 0.03]);
            }
        }

        let art = make_artwork(src.clone());
        let mut params = base_params();
        params.cmyk.keep_black_line = true;
        params.press.density_variation = 0.0;
        params.press.ink_grain = 0.0;
        params.cmyk.plate_jitter_um = 0.0;
        let paper = RgbImg::filled(w, h, [0.95, 0.95, 0.95]);

        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 17,
            block: false,
        };

        // 1. Separation must route the deep center (80, 80) and entire interior to k_line
        let (plates, k_line_opt) = separate_cmyk(&src, &ctx);
        let k_line = k_line_opt.expect("keep_black_line=true must produce k_line plate");

        for y in (24..136).step_by(8) {
            for x in (24..136).step_by(8) {
                let c = plates[0].get(x, y);
                let m = plates[1].get(x, y);
                let yp = plates[2].get(x, y);
                let ks = plates[3].get(x, y);
                let kl = k_line.get(x, y);
                assert!(
                    kl > 0.95,
                    "solid black interior at ({x},{y}) dropped out of k_line: kl={kl}"
                );
                assert!(
                    c < 0.05 && m < 0.05 && yp < 0.05 && ks < 0.05,
                    "solid black interior at ({x},{y}) leaked to screened CMYK: C={c}, M={m}, Y={yp}, K_scr={ks}"
                );
            }
        }
        assert!(k_line.get(80, 80) > 0.95);
        assert!(
            plates[0].get(80, 80) < 0.05
                && plates[1].get(80, 80) < 0.05
                && plates[2].get(80, 80) < 0.05
                && plates[3].get(80, 80) < 0.05
        );

        // 2. Rendered center must stay deeply dark and neutral, matching near-edge black
        //    with no brownish CMYK halftone rosette drop-out.
        let mut notes = Vec::new();
        let out = render(paper, &ctx, &mut notes);

        let patch_stats = |x0: usize, x1: usize, y0: usize, y1: usize| -> ([f32; 3], f32, f32) {
            let mut sum = [0.0f32; 3];
            let mut max_lum = 0.0f32;
            let mut max_chroma = 0.0f32;
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let px = out.get(x, y);
                    sum[0] += px[0];
                    sum[1] += px[1];
                    sum[2] += px[2];
                    max_lum = max_lum.max(luminance_rgb(px));
                    let ch = px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]);
                    max_chroma = max_chroma.max(ch);
                    cnt += 1.0;
                }
            }
            ([sum[0] / cnt, sum[1] / cnt, sum[2] / cnt], max_lum, max_chroma)
        };

        let (center_rgb, center_max_lum, center_max_chroma) = patch_stats(72, 88, 72, 88);
        let (edge_rgb, _, _) = patch_stats(24, 36, 72, 88);

        let center_lum = luminance_rgb(center_rgb);
        let edge_lum = luminance_rgb(edge_rgb);
        let center_chroma = center_rgb[0].max(center_rgb[1]).max(center_rgb[2])
            - center_rgb[0].min(center_rgb[1]).min(center_rgb[2]);

        assert!(
            center_lum < 0.04 && center_max_lum < 0.05,
            "rendered solid black center is too bright / halftoned: mean_lum={center_lum}, max_lum={center_max_lum}, rgb={center_rgb:?}"
        );
        assert!(
            (center_lum - edge_lum).abs() < 0.01,
            "rendered solid black center diverges from near-edge black: center_lum={center_lum}, edge_lum={edge_lum}"
        );
        assert!(
            center_chroma < 0.015 && center_max_chroma < 0.02,
            "rendered solid black center has color/rosette shift: mean_chroma={center_chroma}, max_chroma={center_max_chroma}, rgb={center_rgb:?}"
        );
    }

    #[test]
    fn test_cmyk_keep_black_line_preserves_smooth_dark_shadow_next_to_border() {
        let (w, h) = (160, 64);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);

        // Crisp 2px black frame around x=16..144, y=12..52
        for y in 12..52 {
            for x in 16..144 {
                let on_frame = !(18..142).contains(&x) || !(14..50).contains(&y);
                if on_frame {
                    src.set(x, y, [0.02, 0.02, 0.02]);
                } else {
                    // Smooth dark grayscale gradient (lum 0.45 -> 0.02) touching the right border
                    let t = (x - 18) as f32 / (141 - 18) as f32;
                    let v = 0.45 * (1.0 - t) + 0.02 * t;
                    src.set(x, y, [v, v, v]);
                }
            }
        }

        let art = make_artwork(src.clone());
        let mut params = base_params();
        params.cmyk.keep_black_line = true;

        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 23,
            block: false,
        };

        let (plates, k_line_opt) = separate_cmyk(&src, &ctx);
        let k_line = k_line_opt.expect("keep_black_line=true must produce k_line plate");

        // Crisp black frame pixels must be routed to k_line
        for &(x, y) in &[(16usize, 32usize), (17, 32), (142, 32), (143, 32), (80, 12), (80, 51)] {
            assert!(
                k_line.get(x, y) > 0.95,
                "crisp black border at ({x},{y}) should route to k_line: got {}",
                k_line.get(x, y)
            );
            assert!(
                plates[0].get(x, y) < 0.05
                    && plates[1].get(x, y) < 0.05
                    && plates[2].get(x, y) < 0.05
                    && plates[3].get(x, y) < 0.05,
                "crisp black border at ({x},{y}) should not leak to screened CMYK"
            );
        }

        // Smooth dark shadow interior (including very dark end lum ~ 0.02..0.12 near the right border)
        // must remain halftoned (k_line == 0) and carried on screened CMYK plates.
        for y in 16..48 {
            for x in 110..141 {
                let kl = k_line.get(x, y);
                assert!(
                    kl < 1e-4,
                    "smooth dark gradient interior at ({x},{y}) bled into k_line: kl={kl}"
                );
            }
        }
        assert!(
            plates[3].get(136, 32) > 0.30,
            "smooth dark gradient interior should stay on screened K plate: got {}",
            plates[3].get(136, 32)
        );
    }

    #[test]
    fn test_cmyk_keep_black_line_preserves_colored_shadow_fading_to_black() {
        let (w, h) = (160, 64);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);

        // Crisp 2px black frame around a smooth sepia/navy shadow fading to near-black
        for y in 12..52 {
            for x in 16..144 {
                let on_frame = !(18..142).contains(&x) || !(14..50).contains(&y);
                if on_frame {
                    src.set(x, y, [0.02, 0.02, 0.02]);
                } else {
                    let t = (x - 18) as f32 / (141 - 18) as f32;
                    let r = 0.36 * (1.0 - t) + 0.02 * t;
                    let g = 0.22 * (1.0 - t) + 0.02 * t;
                    let b = 0.14 * (1.0 - t) + 0.025 * t;
                    src.set(x, y, [r, g, b]);
                }
            }
        }

        let art = make_artwork(src.clone());
        let mut params = base_params();
        params.cmyk.keep_black_line = true;
        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 19,
            block: false,
        };

        let (_plates, k_line_opt) = separate_cmyk(&src, &ctx);
        let k_line = k_line_opt.expect("keep_black_line=true must produce k_line");

        assert!(
            k_line.get(16, 32) > 0.95 && k_line.get(143, 32) > 0.95,
            "crisp black frame should stay on k_line"
        );
        for y in 16..48 {
            for x in 110..141 {
                let kl = k_line.get(x, y);
                assert!(
                    kl < 1e-4,
                    "smooth colored shadow fading to black at ({x},{y}) bled into k_line: kl={kl}"
                );
            }
        }
    }

    #[test]
    fn test_cmyk_keep_black_line_solid_black_next_to_saturated_red_aa_edge() {
        // Reproduces graphic artwork where a large solid black shape (e.g. vinyl record)
        // meets a saturated red fill across a 2px anti-aliased boundary.
        let (w, h) = (160, 120);
        let red = [0.78_f32, 0.125, 0.094];
        let black = [0.078_f32, 0.070, 0.063];
        let mut src = RgbImg::filled(w, h, red);

        for y in 16..104 {
            for x in 16..144 {
                let dist_edge = (x - 16).min(143 - x).min(y - 16).min(103 - y);
                let col = match dist_edge {
                    0 => [
                        red[0] * 0.65 + black[0] * 0.35,
                        red[1] * 0.65 + black[1] * 0.35,
                        red[2] * 0.65 + black[2] * 0.35,
                    ],
                    1 => [
                        red[0] * 0.25 + black[0] * 0.75,
                        red[1] * 0.25 + black[1] * 0.75,
                        red[2] * 0.25 + black[2] * 0.75,
                    ],
                    _ => black,
                };
                src.set(x, y, col);
            }
        }

        let art = make_artwork(src.clone());
        let mut params = base_params();
        params.cmyk.keep_black_line = true;
        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 23,
            block: false,
        };

        let (plates, k_line_opt) = separate_cmyk(&src, &ctx);
        let k_line = k_line_opt.expect("keep_black_line=true must produce k_line");

        for &(x, y) in &[(80usize, 60usize), (40, 40), (120, 80)] {
            assert!(
                k_line.get(x, y) > 0.90,
                "solid black interior next to red AA edge at ({x},{y}) must stay on k_line: got {}",
                k_line.get(x, y)
            );
            assert!(
                plates[0].get(x, y) < 0.05
                    && plates[1].get(x, y) < 0.05
                    && plates[2].get(x, y) < 0.05
                    && plates[3].get(x, y) < 0.05,
                "solid black interior next to red AA edge at ({x},{y}) must not leak to screened CMYK"
            );
        }
    }
}
