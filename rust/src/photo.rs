//! Stage 2 (Photo): period photographic tonal character, white-background cut-out matte,
//! residual dot gain, and separation into single-ink or 4-colour process plates via a
//! cached 33x33x33 Gauss-Newton Murray-Davies LUT.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rand::Rng;
use rayon::prelude::*;

use crate::img::{
    connected_components, gaussian_filter_gray, gaussian_filter_rgb, linear_to_srgb_rgb,
    luminance_rgb, resize_gray_lanczos, resize_rgb_lanczos, rng_for, smooth_noise,
    srgb_to_linear_rgb, BorderMode, GrayImg, RgbImg,
};
use crate::model::{PhotoItem, PhotoParams, PressStageParams};

const LUT_N: usize = 33;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ProcessLutKey {
    c: ([u32; 3], u32),
    m: ([u32; 3], u32),
    y: ([u32; 3], u32),
    k: ([u32; 3], u32),
}

type ProcessLutCache = HashMap<ProcessLutKey, Arc<Vec<[f32; 4]>>>;

static PROCESS_LUT_CACHE: OnceLock<Mutex<ProcessLutCache>> = OnceLock::new();

#[inline]
fn rgb_bits(rgb: [f32; 3]) -> [u32; 3] {
    [rgb[0].to_bits(), rgb[1].to_bits(), rgb[2].to_bits()]
}

#[inline]
fn tone_val(v: f32, p: &PhotoParams) -> f32 {
    let mut x = v.clamp(0.0, 1.0);
    if p.contrast != 1.0 {
        let s = (2.0 * x - 1.0).clamp(-0.999, 0.999);
        x = (0.5 + 0.5 * (p.contrast * s.atanh()).tanh()).clamp(0.0, 1.0);
    }
    if p.gamma != 1.0 {
        x = x.powf(p.gamma);
    }
    if p.highlight_rolloff > 0.0 {
        let t = ((x - 0.6) / 0.3).clamp(0.0, 1.0);
        let fade = ((1.0 - x) / 0.1).clamp(0.0, 1.0);
        x -= p.highlight_rolloff * 0.10 * t * t * (3.0 - 2.0 * t) * fade;
    }
    if p.black_floor > 0.0 {
        x = p.black_floor + (1.0 - p.black_floor) * x;
    }
    x
}

fn white_matte(img: &RgbImg, white: f32, light: f32) -> Option<GrayImg> {
    let w = img.w;
    let h = img.h;
    let n_pix = w * h;
    if n_pix == 0 {
        return None;
    }

    let v: Vec<f32> = img
        .data
        .par_chunks_exact(3)
        .map(|px| px[0].min(px[1]).min(px[2]))
        .collect();

    let white_cnt: usize = v.par_iter().filter(|&&val| val >= white).count();
    if (white_cnt as f64) / (n_pix as f64) < 0.02 {
        return None;
    }

    let light_mask: Vec<bool> = v.par_iter().map(|&val| val >= light).collect();
    let (lab, n) = connected_components(&light_mask, w, h, false);
    if n == 0 {
        return None;
    }

    let mut is_edge = vec![false; n as usize + 1];
    let mut any_edge = false;
    for x in 0..w {
        let lt = lab[x] as usize;
        if lt != 0 {
            is_edge[lt] = true;
            any_edge = true;
        }
        let lb = lab[(h - 1) * w + x] as usize;
        if lb != 0 {
            is_edge[lb] = true;
            any_edge = true;
        }
    }
    for y in 0..h {
        let ll = lab[y * w] as usize;
        if ll != 0 {
            is_edge[ll] = true;
            any_edge = true;
        }
        let lr = lab[y * w + (w - 1)] as usize;
        if lr != 0 {
            is_edge[lr] = true;
            any_edge = true;
        }
    }
    if !any_edge {
        return None;
    }

    let bgc_white_cnt: usize = (0..n_pix)
        .into_par_iter()
        .filter(|&i| {
            let l = lab[i] as usize;
            l != 0 && is_edge[l] && v[i] >= white
        })
        .count();
    if (bgc_white_cnt as f64) / (n_pix as f64) < 0.02 {
        return None;
    }

    let ramp_denom = (0.08 * (h.min(w) as f32)).max(2.0);
    let inv_span = 1.0 / (white - light);
    let mut keep = GrayImg::zeros(w, h);
    keep.data
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let dy = y.min(h - 1 - y);
            let row_off = y * w;
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let i = row_off + x;
                let l = lab[i] as usize;
                if l == 0 || !is_edge[l] {
                    *dst = 1.0;
                } else {
                    let t = ((v[i] - light) * inv_span).clamp(0.0, 1.0);
                    let fade_bg = t * t * (3.0 - 2.0 * t);
                    let d = dy.min(x.min(w - 1 - x)) as f32;
                    let ramp = (d / ramp_denom).clamp(0.0, 1.0);
                    *dst = (1.0 - fade_bg) * ramp;
                }
            }
        });

    let mut blurred = gaussian_filter_gray(&keep, 0.7, 0.7, BorderMode::Reflect);
    blurred.data.par_iter_mut().for_each(|x| {
        *x = x.clamp(0.0, 1.0);
    });
    Some(blurred)
}

fn treat(
    img: &RgbImg,
    p: &PhotoParams,
    ppmm: f32,
    rng: &mut impl Rng,
    matte: Option<&GrayImg>,
) -> RgbImg {
    let w = img.w;
    let h = img.h;
    if w == 0 || h == 0 {
        return img.clone();
    }

    let mut v = if p.softness_mm > 0.0 {
        let s = p.softness_mm * ppmm;
        if s > 0.25 {
            gaussian_filter_rgb(img, s, s, BorderMode::Reflect)
        } else {
            img.clone()
        }
    } else {
        img.clone()
    };

    if p.vignette > 0.0 {
        let inv_h = 1.0 / (h.saturating_sub(1).max(1) as f32);
        let inv_w = 1.0 / (w.saturating_sub(1).max(1) as f32);
        let vig_k = p.vignette * 0.6;
        v.data
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let yy = (y as f32 * inv_h - 0.5) * 2.0;
                let yy2 = yy * yy;
                let m_row = matte.map(|m| m.row(y));
                for x in 0..w {
                    let xx = (x as f32 * inv_w - 0.5) * 2.0;
                    let r2 = (xx * xx + yy2) * 0.5;
                    let mut vig = vig_k * (r2 * r2.sqrt());
                    if let Some(mr) = m_row {
                        vig *= mr[x];
                    }
                    let mul = 1.0 - vig;
                    let p3 = x * 3;
                    row[p3] *= mul;
                    row[p3 + 1] *= mul;
                    row[p3 + 2] *= mul;
                }
            });
    }

    const TONE_LUT_N: usize = 1024;
    let max_idx = (TONE_LUT_N - 1) as f32;
    let inv_max = 1.0 / max_idx;
    let mut tone_lut = [0.0f32; TONE_LUT_N];
    for (i, slot) in tone_lut.iter_mut().enumerate() {
        *slot = tone_val(i as f32 * inv_max, p);
    }
    v.data.par_iter_mut().for_each(|c| {
        let x = c.clamp(0.0, 1.0) * max_idx;
        let idx = (x as usize).min(TONE_LUT_N - 2);
        let frac = x - idx as f32;
        *c = tone_lut[idx] + frac * (tone_lut[idx + 1] - tone_lut[idx]);
    });

    if p.sepia > 0.0 {
        let sep = p.sepia;
        let inv = 1.0 - sep;
        v.data.par_chunks_exact_mut(3).for_each(|px| {
            let l = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            let wr = (l * 1.08 + 0.02).clamp(0.0, 1.0);
            let wg = (l * 0.97).clamp(0.0, 1.0);
            let wb = (l * 0.80 - 0.01).clamp(0.0, 1.0);
            px[0] = px[0] * inv + wr * sep;
            px[1] = px[1] * inv + wg * sep;
            px[2] = px[2] * inv + wb * sep;
        });
    }

    if p.grain > 0.0 {
        let sigma = (p.grain_um / 1000.0 * ppmm * 0.5).max(0.4);
        let n = smooth_noise(h, w, sigma, (1.0, 1.0), rng);
        let grain = p.grain;
        v.data
            .par_chunks_exact_mut(3)
            .zip(n.data.par_iter())
            .for_each(|(px, &nv)| {
                let l = (px[0] + px[1] + px[2]) * (1.0 / 3.0);
                let amp = grain
                    * 2.2
                    * ((l * (1.0 - l)).clamp(0.0, 0.25) + 0.01).sqrt()
                    * ((1.0 - l) / 0.06).clamp(0.0, 1.0);
                let delta = nv * amp;
                px[0] += delta;
                px[1] += delta;
                px[2] += delta;
            });
    }

    v.data.par_iter_mut().for_each(|c| {
        *c = c.clamp(0.0, 1.0);
    });
    v
}

#[inline]
fn ink_transmittance(ink_rgb: [f32; 3], density: f32) -> [f32; 3] {
    let lin = srgb_to_linear_rgb(ink_rgb);
    [
        lin[0].clamp(1e-3, 1.0).powf(density),
        lin[1].clamp(1e-3, 1.0).powf(density),
        lin[2].clamp(1e-3, 1.0).powf(density),
    ]
}

/// Solve 3x3 linear system `M * x = b` via Cramer's rule in f64; returns `None` if singular.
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

fn process_lut(
    c_ink: ([f32; 3], f32),
    m_ink: ([f32; 3], f32),
    y_ink: ([f32; 3], f32),
    k_ink: ([f32; 3], f32),
) -> Arc<Vec<[f32; 4]>> {
    let key = ProcessLutKey {
        c: (rgb_bits(c_ink.0), c_ink.1.to_bits()),
        m: (rgb_bits(m_ink.0), m_ink.1.to_bits()),
        y: (rgb_bits(y_ink.0), y_ink.1.to_bits()),
        k: (rgb_bits(k_ink.0), k_ink.1.to_bits()),
    };
    let cache = PROCESS_LUT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Arc::clone(hit);
        }
    }

    let t_f32 = [
        ink_transmittance(c_ink.0, c_ink.1),
        ink_transmittance(m_ink.0, m_ink.1),
        ink_transmittance(y_ink.0, y_ink.1),
        ink_transmittance(k_ink.0, k_ink.1),
    ];
    let mut om_t = [[0.0_f64; 3]; 4];
    for ink in 0..4 {
        for ch in 0..3 {
            om_t[ink][ch] = 1.0 - t_f32[ink][ch] as f64;
        }
    }
    let inv_ln10 = 1.0 / std::f64::consts::LN_10;
    let total = LUT_N * LUT_N * LUT_N;

    let lut: Vec<[f32; 4]> = (0..total)
        .into_par_iter()
        .map(|idx| {
            let ri = idx / (LUT_N * LUT_N);
            let gi = (idx / LUT_N) % LUT_N;
            let bi = idx % LUT_N;
            let step = 1.0 / ((LUT_N - 1) as f32);
            let srgb = [ri as f32 * step, gi as f32 * step, bi as f32 * step];
            let lin = srgb_to_linear_rgb(srgb);
            let tgt = [lin[0] as f64, lin[1] as f64, lin[2] as f64];

            let tmax = tgt[0].max(tgt[1]).max(tgt[2]);
            let dark = 1.0 - tmax.powf(1.0 / 2.2);
            let k_val = ((dark - 0.35) / 0.65).clamp(0.0, 1.0).powf(1.2) * 0.95;

            let mut a = [
                (1.0 - tgt[0].powf(1.0 / 2.2)).clamp(0.0, 1.0) * 0.8,
                (1.0 - tgt[1].powf(1.0 / 2.2)).clamp(0.0, 1.0) * 0.8,
                (1.0 - tgt[2].powf(1.0 / 2.2)).clamp(0.0, 1.0) * 0.8,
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

            for _ in 0..80 {
                let mut err = [0.0_f64; 3];
                for ch in 0..3 {
                    let r_val = (1.0 - a[0] * om_t[0][ch])
                        * (1.0 - a[1] * om_t[1][ch])
                        * (1.0 - a[2] * om_t[2][ch])
                        * k_factor[ch];
                    let d = -r_val.clamp(1e-3, 1.0).log10();
                    err[ch] = d - dt[ch];
                }

                // J[ink][ch] = d(D_ch) / d(a_ink); linear system uses J^T + 1e-3 * I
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

fn coverage_for(img: &RgbImg, ink_rgb: [f32; 3], density: f32) -> GrayImg {
    let t = ink_transmittance(ink_rgb, density);
    let tl = luminance_rgb(t);
    let inv_denom = 1.0 / (1.0 - tl).max(1e-3);
    let data: Vec<f32> = img
        .data
        .par_chunks_exact(3)
        .map(|px| {
            let lin = srgb_to_linear_rgb([
                px[0].clamp(0.0, 1.0),
                px[1].clamp(0.0, 1.0),
                px[2].clamp(0.0, 1.0),
            ]);
            let y_lin = luminance_rgb(lin);
            ((1.0 - y_lin) * inv_denom).clamp(0.0, 1.0)
        })
        .collect();
    GrayImg {
        w: img.w,
        h: img.h,
        data,
    }
}

fn separate(
    rgb: &RgbImg,
    process: &str,
    ink_colors: &HashMap<String, [f32; 3]>,
    ink: Option<&str>,
    ink_density: &HashMap<String, f32>,
) -> HashMap<String, GrayImg> {
    if let Some(ink_name) = ink {
        let col = ink_colors
            .get(ink_name)
            .copied()
            .unwrap_or([0.1, 0.1, 0.1]);
        let dens = ink_density.get(ink_name).copied().unwrap_or(1.0);
        let mut out = HashMap::new();
        out.insert(ink_name.to_string(), coverage_for(rgb, col, dens));
        return out;
    }

    if process != "process" {
        let col = ink_colors.get("K").copied().unwrap_or([0.12, 0.11, 0.11]);
        let dens = ink_density.get("K").copied().unwrap_or(1.0);
        let mut out = HashMap::new();
        out.insert("K".to_string(), coverage_for(rgb, col, dens));
        return out;
    }

    let c_ink = (
        ink_colors.get("C").copied().unwrap_or([0.0, 0.58, 0.84]),
        ink_density.get("C").copied().unwrap_or(1.0),
    );
    let m_ink = (
        ink_colors.get("M").copied().unwrap_or([0.84, 0.13, 0.45]),
        ink_density.get("M").copied().unwrap_or(1.0),
    );
    let y_ink = (
        ink_colors.get("Y").copied().unwrap_or([0.98, 0.86, 0.10]),
        ink_density.get("Y").copied().unwrap_or(1.0),
    );
    let k_ink = (
        ink_colors.get("K").copied().unwrap_or([0.12, 0.11, 0.11]),
        ink_density.get("K").copied().unwrap_or(1.0),
    );
    let lut = process_lut(c_ink, m_ink, y_ink, k_ink);

    let n_pix = rgb.w * rgb.h;
    let mut c_out = vec![0.0f32; n_pix];
    let mut m_out = vec![0.0f32; n_pix];
    let mut y_out = vec![0.0f32; n_pix];
    let mut k_out = vec![0.0f32; n_pix];

    let max_idx = (LUT_N - 1) as f32;
    let stride_r = LUT_N * LUT_N;

    c_out
        .par_iter_mut()
        .zip(m_out.par_iter_mut())
        .zip(y_out.par_iter_mut())
        .zip(k_out.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((dc, dm), dy), dk))| {
            let p3 = i * 3;
            let xr = rgb.data[p3].clamp(0.0, 1.0) * max_idx;
            let xg = rgb.data[p3 + 1].clamp(0.0, 1.0) * max_idx;
            let xb = rgb.data[p3 + 2].clamp(0.0, 1.0) * max_idx;

            let r0 = (xr.floor() as usize).min(LUT_N - 1);
            let g0 = (xg.floor() as usize).min(LUT_N - 1);
            let b0 = (xb.floor() as usize).min(LUT_N - 1);
            let r1 = (r0 + 1).min(LUT_N - 1);
            let g1 = (g0 + 1).min(LUT_N - 1);
            let b1 = (b0 + 1).min(LUT_N - 1);

            let fr = xr - r0 as f32;
            let fg = xg - g0 as f32;
            let fb = xb - b0 as f32;
            let wr0 = 1.0 - fr;
            let wg0 = 1.0 - fg;
            let wb0 = 1.0 - fb;

            let c000 = lut[r0 * stride_r + g0 * LUT_N + b0];
            let c001 = lut[r0 * stride_r + g0 * LUT_N + b1];
            let c010 = lut[r0 * stride_r + g1 * LUT_N + b0];
            let c011 = lut[r0 * stride_r + g1 * LUT_N + b1];
            let c100 = lut[r1 * stride_r + g0 * LUT_N + b0];
            let c101 = lut[r1 * stride_r + g0 * LUT_N + b1];
            let c110 = lut[r1 * stride_r + g1 * LUT_N + b0];
            let c111 = lut[r1 * stride_r + g1 * LUT_N + b1];

            let w000 = wr0 * wg0 * wb0;
            let w001 = wr0 * wg0 * fb;
            let w010 = wr0 * fg * wb0;
            let w011 = wr0 * fg * fb;
            let w100 = fr * wg0 * wb0;
            let w101 = fr * wg0 * fb;
            let w110 = fr * fg * wb0;
            let w111 = fr * fg * fb;

            *dc = c000[0] * w000
                + c001[0] * w001
                + c010[0] * w010
                + c011[0] * w011
                + c100[0] * w100
                + c101[0] * w101
                + c110[0] * w110
                + c111[0] * w111;
            *dm = c000[1] * w000
                + c001[1] * w001
                + c010[1] * w010
                + c011[1] * w011
                + c100[1] * w100
                + c101[1] * w101
                + c110[1] * w110
                + c111[1] * w111;
            *dy = c000[2] * w000
                + c001[2] * w001
                + c010[2] * w010
                + c011[2] * w011
                + c100[2] * w100
                + c101[2] * w101
                + c110[2] * w110
                + c111[2] * w111;
            *dk = c000[3] * w000
                + c001[3] * w001
                + c010[3] * w010
                + c011[3] * w011
                + c100[3] * w100
                + c101[3] * w101
                + c110[3] * w110
                + c111[3] * w111;
        });

    let mut out = HashMap::with_capacity(4);
    out.insert("C".to_string(), GrayImg::from_vec(rgb.w, rgb.h, c_out));
    out.insert("M".to_string(), GrayImg::from_vec(rgb.w, rgb.h, m_out));
    out.insert("Y".to_string(), GrayImg::from_vec(rgb.w, rgb.h, y_out));
    out.insert("K".to_string(), GrayImg::from_vec(rgb.w, rgb.h, k_out));
    out
}

// ============================================================================
// Stage 2 Entry Point: render_photos
// ============================================================================

/// Render page-sized continuous ink coverage maps and the photo-area mask.
#[allow(clippy::too_many_arguments)]
pub fn render_photos(
    items: &[PhotoItem],
    h: usize,
    w: usize,
    scale: f32,
    ppmm: f32,
    p: &PhotoParams,
    press: &PressStageParams,
    seed: i64,
    treat_on: bool,
) -> (HashMap<String, GrayImg>, Vec<bool>) {
    let mut rng = rng_for(seed, "photo");
    let mut maps: HashMap<String, GrayImg> = HashMap::new();
    let mut mask = vec![false; w * h];

    let g_res = press.dot_gain * (1.0 - press.gain_compensation);

    for it in items {
        let [bx, by, bw, bh] = it.box_px;
        let x0 = (bx * scale).round() as isize;
        let y0 = (by * scale).round() as isize;
        let x1 = ((bx + bw) * scale).round() as isize;
        let y1 = ((by + bh) * scale).round() as isize;
        let x0c = x0.max(0) as usize;
        let y0c = y0.max(0) as usize;
        let x1c = x1.min(w as isize).max(0) as usize;
        let y1c = y1.min(h as isize).max(0) as usize;
        if x1c <= x0c || y1c <= y0c {
            continue;
        }

        let target_w = (x1 - x0) as usize;
        let target_h = (y1 - y0) as usize;
        let mut img = if it.image.w != target_w || it.image.h != target_h {
            resize_rgb_lanczos(&it.image, target_w, target_h)
        } else {
            it.image.clone()
        };
        img.data.par_iter_mut().for_each(|v| {
            *v = v.clamp(0.0, 1.0);
        });

        let matte = white_matte(&img, 0.985, 0.88);
        let alpha: Option<GrayImg> = match (&it.alpha, &matte) {
            (Some(a_src), Some(m)) => {
                let mut a = if a_src.w != target_w || a_src.h != target_h {
                    resize_gray_lanczos(a_src, target_w, target_h)
                } else {
                    a_src.clone()
                };
                a.data
                    .par_iter_mut()
                    .zip(m.data.par_iter())
                    .for_each(|(av, &mv)| {
                        *av = av.clamp(0.0, 1.0) * mv;
                    });
                Some(a)
            }
            (None, Some(m)) => Some(m.clone()),
            (Some(a_src), None) => {
                let mut a = if a_src.w != target_w || a_src.h != target_h {
                    resize_gray_lanczos(a_src, target_w, target_h)
                } else {
                    a_src.clone()
                };
                a.data.par_iter_mut().for_each(|av| {
                    *av = av.clamp(0.0, 1.0);
                });
                Some(a)
            }
            (None, None) => None,
        };

        if treat_on {
            img = treat(&img, p, ppmm, &mut rng, matte.as_ref());
        }

        if g_res > 0.0 {
            img.data.par_chunks_exact_mut(3).for_each(|px| {
                let lin = srgb_to_linear_rgb([px[0], px[1], px[2]]);
                let y = luminance_rgb(lin).max(1e-4);
                let c = 1.0 - y;
                let y2 = 1.0 - (c + g_res * 4.0 * c * (1.0 - c)).clamp(0.0, 1.0);
                let ratio = y2 / y;
                let srgb = linear_to_srgb_rgb([
                    (lin[0] * ratio).clamp(0.0, 1.0),
                    (lin[1] * ratio).clamp(0.0, 1.0),
                    (lin[2] * ratio).clamp(0.0, 1.0),
                ]);
                px[0] = srgb[0];
                px[1] = srgb[1];
                px[2] = srgb[2];
            });
        }

        let seps = separate(
            &img,
            &press.process,
            &press.ink_colors,
            it.ink.as_deref(),
            &press.ink_density,
        );

        let sy0 = (y0c as isize - y0) as usize;
        let sx0 = (x0c as isize - x0) as usize;
        let copy_w = x1c - x0c;
        let copy_h = y1c - y0c;

        for (k, c) in seps {
            let m = maps.entry(k).or_insert_with(|| GrayImg::zeros(w, h));
            match &alpha {
                None => {
                    for dy in 0..copy_h {
                        let dst = &mut m.row_mut(y0c + dy)[x0c..x1c];
                        let src = &c.row(sy0 + dy)[sx0..sx0 + copy_w];
                        dst.copy_from_slice(src);
                    }
                }
                Some(a) => {
                    for dy in 0..copy_h {
                        let dst = &mut m.row_mut(y0c + dy)[x0c..x1c];
                        let src_c = &c.row(sy0 + dy)[sx0..sx0 + copy_w];
                        let src_a = &a.row(sy0 + dy)[sx0..sx0 + copy_w];
                        for x in 0..copy_w {
                            let av = src_a[x];
                            dst[x] = dst[x] * (1.0 - av) + src_c[x] * av;
                        }
                    }
                }
            }
        }

        match &alpha {
            None => {
                for dy in 0..copy_h {
                    let row = &mut mask[(y0c + dy) * w + x0c..(y0c + dy) * w + x1c];
                    row.fill(true);
                }
            }
            Some(a) => {
                for dy in 0..copy_h {
                    let row = &mut mask[(y0c + dy) * w + x0c..(y0c + dy) * w + x1c];
                    let src_a = &a.row(sy0 + dy)[sx0..sx0 + copy_w];
                    for x in 0..copy_w {
                        if src_a[x] > 0.01 {
                            row[x] = true;
                        }
                    }
                }
            }
        }
    }

    if treat_on && p.border_rough_um > 0.0 && !maps.is_empty() {
        // Compute tight bounding box of active photo mask; skip completely if empty.
        let mut min_x = w;
        let mut max_x = 0usize;
        let mut min_y = h;
        let mut max_y = 0usize;
        for y in 0..h {
            let row = &mask[y * w..(y + 1) * w];
            if let Some(first) = row.iter().position(|&b| b) {
                let last = row.iter().rposition(|&b| b).unwrap_or(first);
                if first < min_x {
                    min_x = first;
                }
                if last + 1 > max_x {
                    max_x = last + 1;
                }
                if y < min_y {
                    min_y = y;
                }
                max_y = y + 1;
            }
        }

        if min_x < max_x && min_y < max_y {
            let r = (p.border_rough_um / 1000.0 * ppmm).max(0.6);
            let pad = (4.0 * r).ceil() as usize + 4;
            let bx0 = min_x.saturating_sub(pad);
            let by0 = min_y.saturating_sub(pad);
            let bx1 = (max_x + pad).min(w);
            let by1 = (max_y + pad).min(h);
            let bw = bx1 - bx0;
            let bh = by1 - by0;

            let mut mask_f_data = vec![0.0f32; bw * bh];
            mask_f_data
                .par_chunks_exact_mut(bw)
                .enumerate()
                .for_each(|(dy, dst_row)| {
                    let src_row = &mask[(by0 + dy) * w + bx0..(by0 + dy) * w + bx1];
                    for (dst, &b) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst = if b { 1.0 } else { 0.0 };
                    }
                });
            let mask_f = GrayImg {
                w: bw,
                h: bh,
                data: mask_f_data,
            };

            let m = gaussian_filter_gray(&mask_f, r, r, BorderMode::Reflect);
            let n1 = smooth_noise(bh, bw, (0.6 * r).max(0.6), (1.0, 1.0), &mut rng);
            let n2 = smooth_noise(bh, bw, (3.0 * r).max(1.0), (1.0, 1.0), &mut rng);
            let rag: Vec<f32> = (0..(bw * bh))
                .into_par_iter()
                .map(|i| {
                    if m.data[i] > 0.98 {
                        1.0
                    } else {
                        let n = 0.6 * n1.data[i] + 0.4 * n2.data[i];
                        ((m.data[i] - 0.5 + 0.35 * n) / 0.08 + 0.5).clamp(0.0, 1.0)
                    }
                })
                .collect();

            for map in maps.values_mut() {
                map.data[by0 * w..by1 * w]
                    .par_chunks_exact_mut(w)
                    .enumerate()
                    .for_each(|(dy, row)| {
                        let rag_row = &rag[dy * bw..(dy + 1) * bw];
                        for (dst, &rv) in row[bx0..bx1].iter_mut().zip(rag_row.iter()) {
                            *dst *= rv;
                        }
                    });
            }
        }
    }

    (maps, mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tone_preserves_white_and_lifts_black() {
        let mut p = PhotoParams {
            contrast: 1.0,
            gamma: 1.1,
            highlight_rolloff: 0.3,
            black_floor: 0.08,
            ..Default::default()
        };
        assert!((tone_val(1.0, &p) - 1.0).abs() < 1e-6);
        assert!((tone_val(0.0, &p) - 0.08).abs() < 1e-6);
        p.contrast = 1.2;
        assert!((tone_val(1.0, &p) - 1.0).abs() < 1e-3);
        assert!((tone_val(0.0, &p) - 0.08).abs() < 1e-3);
        let mid = tone_val(0.5, &p);
        assert!(mid > 0.08 && mid < 1.0);
    }

    #[test]
    fn test_white_matte_silhouette() {
        let mut img = RgbImg::filled(64, 64, [1.0, 1.0, 1.0]);
        for y in 20..44 {
            for x in 20..44 {
                img.set(x, y, [0.2, 0.2, 0.2]);
            }
        }
        let m = white_matte(&img, 0.985, 0.88).expect("should detect white background");
        assert!(m.get(32, 32) > 0.99);
        assert!(m.get(0, 0) < 0.05);
    }

    #[test]
    fn test_process_lut_neutral_accuracy() {
        let press = PressStageParams::default();
        let lut = process_lut(
            (press.ink_colors["C"], 1.0),
            (press.ink_colors["M"], 1.0),
            (press.ink_colors["Y"], 1.0),
            (press.ink_colors["K"], 1.0),
        );
        assert_eq!(lut.len(), LUT_N * LUT_N * LUT_N);
        // White corner (32, 32, 32) should have near-zero ink coverage
        let white = lut[LUT_N * LUT_N * LUT_N - 1];
        for &c in &white {
            assert!(c < 1e-3, "white ink={white:?}");
        }
        // Mid-grey (16, 16, 16) should reproduce target linear reflectance closely
        let mid_idx = (16 * LUT_N + 16) * LUT_N + 16;
        let cov = lut[mid_idx];
        let t = [
            ink_transmittance(press.ink_colors["C"], 1.0),
            ink_transmittance(press.ink_colors["M"], 1.0),
            ink_transmittance(press.ink_colors["Y"], 1.0),
            ink_transmittance(press.ink_colors["K"], 1.0),
        ];
        let tgt = srgb_to_linear_rgb([0.5, 0.5, 0.5]);
        for ch in 0..3 {
            let mut r = 1.0f32;
            for ink in 0..4 {
                r *= 1.0 - cov[ink] * (1.0 - t[ink][ch]);
            }
            assert!(
                (r - tgt[ch]).abs() < 0.02,
                "ch={ch} reproduced={r} target={} cov={cov:?}",
                tgt[ch]
            );
        }
    }

    #[test]
    fn test_render_photos_bw_and_process() {
        let img = RgbImg::filled(40, 40, [0.4, 0.6, 0.3]);
        let item = PhotoItem {
            image: img,
            box_px: [10.0, 10.0, 40.0, 40.0],
            ink: None,
            alpha: None,
        };
        let p = PhotoParams {
            border_rough_um: 40.0,
            sepia: 0.2,
            ..Default::default()
        };

        let mut press = PressStageParams {
            process: "process".to_string(),
            ..Default::default()
        };
        let (maps, mask) = render_photos(
            std::slice::from_ref(&item),
            80,
            80,
            1.0,
            10.0,
            &p,
            &press,
            1,
            true,
        );
        assert_eq!(maps.len(), 4);
        assert!(mask[30 * 80 + 30]);
        assert!(!mask[0]);
        for k in ["C", "M", "Y", "K"] {
            assert!(maps.contains_key(k));
        }

        press.process = "bw".to_string();
        let (maps_bw, _) = render_photos(&[item], 80, 80, 1.0, 10.0, &p, &press, 1, true);
        assert_eq!(maps_bw.len(), 1);
        assert!(maps_bw["K"].get(30, 30) > 0.2);
        // Far outside photo box remains zero
        assert_eq!(maps_bw["K"].get(0, 0), 0.0);
        assert_eq!(maps_bw["K"].get(79, 79), 0.0);
    }

    #[test]
    fn test_treat_tone_lut_accuracy() {
        let p = PhotoParams {
            contrast: 1.15,
            gamma: 1.08,
            highlight_rolloff: 0.25,
            black_floor: 0.05,
            softness_mm: 0.0,
            vignette: 0.0,
            sepia: 0.0,
            grain: 0.0,
            ..Default::default()
        };
        let n = 257usize;
        let mut img = RgbImg::zeros(n, 1);
        for x in 0..n {
            let v = x as f32 / (n - 1) as f32;
            img.set(x, 0, [v, v, v]);
        }
        let mut rng = rng_for(7, "tone_lut");
        let treated = treat(&img, &p, 10.0, &mut rng, None);
        for x in 0..n {
            let v = x as f32 / (n - 1) as f32;
            let exact = tone_val(v, &p);
            let approx = treated.get(x, 0)[0];
            assert!(
                (approx - exact).abs() < 2e-5,
                "v={v}: exact={exact}, approx={approx}, err={}",
                (approx - exact).abs()
            );
        }
    }
}
