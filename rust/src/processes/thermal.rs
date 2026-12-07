//! Direct-thermal 1-bit dithered receipt printer simulation.
//!
//! Models 203 DPI POS thermal roll printing on smooth coated leuco-dye stock:
//! 1. Symmetric S-curve contrast pre-shaping.
//! 2. Downsampling to physical thermal head dot pitch (`dot_px`).
//! 3. Exact 1-bit dithering (`atkinson`, `floyd-steinberg`, or 8x8 `bayer`).
//! 4. Horizontal thermal printhead heat banding + thermal hysteresis.
//! 5. Vertical dead/weak and hot/stuck printhead nozzle streaks.
//! 6. Rounded-rectangular thermal dot burn profile with subtle neighbor heat bleed.
//! 7. Faded charcoal-slate leuco-dye compositing onto coated thermal paper.

use rand::Rng;
use rayon::prelude::*;

use crate::img::{
    gaussian_filter_1d, rand_normal, resize_cov, rng_for, smooth_noise, srgb_to_linear_rgb,
    BorderMode, GrayImg, RgbImg,
};
use crate::processes::{artwork_luminance, composite_artwork_rgb, ProcessCtx};

const BAYER8: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

/// Symmetric power S-curve contrast around 0.5 (preserves 0.0, 0.5, and 1.0 exactly).
#[inline]
pub(crate) fn contrast_shape(l: f32, c: f32) -> f32 {
    let x = l.clamp(0.0, 1.0);
    if (c - 1.0).abs() < 1e-4 {
        return x;
    }
    if x <= 0.5 {
        0.5 * (2.0 * x).powf(c)
    } else {
        1.0 - 0.5 * (2.0 * (1.0 - x)).powf(c)
    }
}

/// 1-bit dithering on `(gw, gh)` luminance `[0..1]`, returning burned dot map (`1.0` = burned, `0.0` = unheated).
pub(crate) fn dither_1bit(grid: &GrayImg, mode: &str) -> Vec<f32> {
    let (gw, gh) = (grid.w, grid.h);
    let n = gw * gh;
    if n == 0 {
        return Vec::new();
    }

    match mode.to_ascii_lowercase().as_str() {
        "bayer" => {
            let mut dots = vec![0.0f32; n];
            dots.par_chunks_exact_mut(gw)
                .enumerate()
                .for_each(|(y, out_row)| {
                    let src_row = grid.row(y);
                    let brow = &BAYER8[y & 7];
                    for x in 0..gw {
                        let thr = (brow[x & 7] as f32 + 0.5) * (1.0 / 64.0);
                        out_row[x] = if src_row[x] < thr { 1.0 } else { 0.0 };
                    }
                });
            dots
        }
        "floyd-steinberg" | "floyd_steinberg" | "fs" => {
            let mut buf = grid.data.clone();
            let mut dots = vec![0.0f32; n];
            for y in 0..gh {
                let row = y * gw;
                let next_row = (y + 1) * gw;
                let has_next = y + 1 < gh;
                for x in 0..gw {
                    let idx = row + x;
                    let old = buf[idx];
                    let new_val = if old < 0.5 { 0.0 } else { 1.0 };
                    dots[idx] = 1.0 - new_val;
                    let err = old - new_val;
                    if x + 1 < gw {
                        buf[idx + 1] += err * (7.0 / 16.0);
                    }
                    if has_next {
                        if x > 0 {
                            buf[next_row + x - 1] += err * (3.0 / 16.0);
                        }
                        buf[next_row + x] += err * (5.0 / 16.0);
                        if x + 1 < gw {
                            buf[next_row + x + 1] += err * (1.0 / 16.0);
                        }
                    }
                }
            }
            dots
        }
        _ => {
            // Classic Bill Atkinson error diffusion (diffuses 6/8 of quantization error)
            let mut buf = grid.data.clone();
            let mut dots = vec![0.0f32; n];
            for y in 0..gh {
                let row = y * gw;
                let row1 = (y + 1) * gw;
                let row2 = (y + 2) * gw;
                let has_y1 = y + 1 < gh;
                let has_y2 = y + 2 < gh;
                for x in 0..gw {
                    let idx = row + x;
                    let old = buf[idx];
                    let new_val = if old < 0.5 { 0.0 } else { 1.0 };
                    dots[idx] = 1.0 - new_val;
                    let err = (old - new_val) * 0.125;
                    if x + 1 < gw {
                        buf[idx + 1] += err;
                    }
                    if x + 2 < gw {
                        buf[idx + 2] += err;
                    }
                    if has_y1 {
                        if x > 0 {
                            buf[row1 + x - 1] += err;
                        }
                        buf[row1 + x] += err;
                        if x + 1 < gw {
                            buf[row1 + x + 1] += err;
                        }
                    }
                    if has_y2 {
                        buf[row2 + x] += err;
                    }
                }
            }
            dots
        }
    }
}

/// Render direct-thermal 1-bit dithered receipt onto linear-RGB thermal paper.
pub fn render(mut paper_lin: RgbImg, ctx: &ProcessCtx<'_>, notes: &mut Vec<String>) -> RgbImg {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 {
        return paper_lin;
    }

    let src = composite_artwork_rgb(ctx.artwork, w, h, ctx.scale);
    let lum = artwork_luminance(&src);
    let tp = &ctx.params.thermal;
    let mut rng = rng_for(ctx.seed, "thermal");

    // 1. Contrast pre-shaping
    let c_exp = tp.contrast.clamp(0.35, 4.0);
    let shaped = GrayImg {
        w,
        h,
        data: lum
            .data
            .par_iter()
            .map(|&l| contrast_shape(l, c_exp))
            .collect(),
    };

    // 2. Resample onto thermal printhead dot-pitch grid (gw, gh)
    let dot = tp.dot_px.clamp(1.0, 8.0);
    let gw = ((w as f32 / dot).round() as usize).max(1);
    let gh = ((h as f32 / dot).round() as usize).max(1);
    let grid = resize_cov(&shaped, gw, gh);

    // 3. Exact 1-bit dithering
    let dots = dither_1bit(&grid, &tp.dither);

    // 4. Horizontal print-head heat banding + mild thermal hysteresis
    let hb = tp.heat_banding.clamp(0.0, 1.5);
    let row_heat: Vec<f32> = if hb > 1e-4 {
        let mut raw_y = vec![0.0f32; gh];
        for v in &mut raw_y {
            *v = rand_normal(&mut rng);
        }
        let sm_y = gaussian_filter_1d(&raw_y, 2.5, BorderMode::Reflect);
        let mean = sm_y.iter().map(|&v| v as f64).sum::<f64>() / (gh as f64);
        let var = sm_y
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (gh as f64);
        let inv_std = 1.0 / (var.max(1e-8).sqrt() as f32);
        let phase: f32 = rng.gen_range(0.0..std::f32::consts::TAU);

        let mut heat = vec![1.0f32; gh];
        let mut prev_load = 0.0f32;
        for gy in 0..gh {
            let row_slice = &dots[gy * gw..(gy + 1) * gw];
            let load = row_slice.iter().sum::<f32>() / (gw as f32);
            let n_val = ((sm_y[gy] - mean as f32) * inv_std).clamp(-2.0, 2.0);
            let ripple = 0.25 * (gy as f32 * 0.92 + phase).sin();
            let hyst = 0.18 * (prev_load - 0.35);
            let line_var = n_val + ripple + hyst;
            heat[gy] = (1.0 + hb * 0.35 * line_var).clamp(0.55, 1.35);
            prev_load = 0.65 * prev_load + 0.35 * load;
        }
        heat
    } else {
        vec![1.0f32; gh]
    };

    // 5. Vertical dead/weak and hot/stuck printhead nozzle streaks
    let mut col_mult = vec![1.0f32; gw];
    let mut col_ghost = vec![0.0f32; gw];
    let ns = tp.nozzle_streaks.clamp(0.0, 2.0);
    if ns > 1e-4 && gw > 4 {
        let count_f = ns * (gw as f32 / 90.0).max(1.5);
        let n_streaks = (count_f.round() as usize).clamp(1, (gw / 8).max(1));
        for _ in 0..n_streaks {
            let cx = rng.gen_range(0..gw);
            if rng.gen::<f32>() < 0.70 {
                // Dead / weak thermal heating element -> faint white vertical streak through dark bars
                col_mult[cx] = rng.gen_range(0.15..=0.50);
                if cx + 1 < gw && rng.gen::<f32>() < 0.35 {
                    col_mult[cx + 1] = col_mult[cx + 1].min(rng.gen_range(0.72..=0.88));
                }
            } else {
                // Hot / stuck element -> slightly over-burned column with super faint ghost line
                col_mult[cx] = rng.gen_range(1.08..=1.22);
                col_ghost[cx] = (rng.gen_range(0.04..=0.10) * ns).clamp(0.0, 0.14);
            }
        }
    }

    // Build modulated thermal burn grid
    let mut burn_grid = vec![0.0f32; gw * gh];
    burn_grid
        .par_chunks_exact_mut(gw)
        .enumerate()
        .for_each(|(gy, row)| {
            let rh = row_heat[gy];
            let drow = &dots[gy * gw..(gy + 1) * gw];
            for gx in 0..gw {
                let b = (drow[gx] * rh * col_mult[gx]).max(col_ghost[gx]);
                row[gx] = b.clamp(0.0, 1.25);
            }
        });

    // Subtle coating micro-grain so burned leuco-dye feels chalky and tactile
    let coat_grain = smooth_noise(h, w, 0.7, (1.0, 1.0), &mut rng);

    // 6. Thermal leuco-dye color with receipt fade
    let fade = tp.fade.clamp(0.0, 0.85);
    let raw_ink_lin = srgb_to_linear_rgb(tp.ink_color);
    let faded_taupe_lin = srgb_to_linear_rgb([0.25, 0.24, 0.22]);
    let ink_t = [
        (raw_ink_lin[0] * (1.0 - fade) + faded_taupe_lin[0] * fade).clamp(1e-3, 1.0),
        (raw_ink_lin[1] * (1.0 - fade) + faded_taupe_lin[1] * fade).clamp(1e-3, 1.0),
        (raw_ink_lin[2] * (1.0 - fade) + faded_taupe_lin[2] * fade).clamp(1e-3, 1.0),
    ];
    let eff_strength = (1.0 - 0.22 * fade).clamp(0.45, 1.0);

    // 7. Upsample burned thermal dots to full resolution with rounded-rectangular dot profile
    //    and neighbor thermal bleed, then composite onto smooth thermal paper.
    let scale_x = gw as f32 / w as f32;
    let scale_y = gh as f32 / h as f32;
    let multi_px = dot > 1.15;

    paper_lin
        .data
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            let gy_f = (y as f32 + 0.5) * scale_y;
            let gy = (gy_f.floor() as usize).min(gh - 1);
            let fy = (gy_f - gy as f32).clamp(0.0, 1.0);
            let dy = (fy - 0.5).abs() * 2.0; // 0 at center, 1 at edge
            let ny = if fy < 0.5 {
                gy.saturating_sub(1)
            } else {
                (gy + 1).min(gh - 1)
            };
            let has_ny = ny != gy;

            let row_off = y * w;
            let rh = row_heat[gy];
            let drow = &dots[gy * gw..(gy + 1) * gw];
            let ndrow = &dots[ny * gw..(ny + 1) * gw];
            let brow = &burn_grid[gy * gw..(gy + 1) * gw];
            let nbrow = &burn_grid[ny * gw..(ny + 1) * gw];

            for x in 0..w {
                let gx_f = (x as f32 + 0.5) * scale_x;
                let gx = (gx_f.floor() as usize).min(gw - 1);
                let fx = (gx_f - gx as f32).clamp(0.0, 1.0);
                let dx = (fx - 0.5).abs() * 2.0;
                let nx = if fx < 0.5 {
                    gx.saturating_sub(1)
                } else {
                    (gx + 1).min(gw - 1)
                };
                let has_nx = nx != gx;

                let d_cur = drow[gx];
                let d_hx = if has_nx { drow[nx] } else { 0.0 };
                let d_vy = if has_ny { ndrow[gx] } else { 0.0 };
                let d_diag = if has_nx && has_ny { ndrow[nx] } else { 0.0 };
                let b_cur = brow[gx];
                let b_hx = if has_nx { brow[nx] } else { 0.0 };
                let b_vy = if has_ny { nbrow[gx] } else { 0.0 };
                let b_diag = if has_nx && has_ny { nbrow[nx] } else { 0.0 };

                // Keep spatial dot coverage separate from thermal head optical density so
                // horizontal heat banding modulates Beer-Lambert density instead of leaking
                // bright linear paper reflectance into solid blacks.
                let (cov, heat_dens) = if d_cur > 0.02 {
                    let cov_dot = if multi_px {
                        let r4 = (dx * dx * dx * dx + dy * dy * dy * dy).sqrt().sqrt();
                        let isolated_shape =
                            (1.0 - ((r4 - 0.72) / 0.42).clamp(0.0, 1.0)) * 0.16 + 0.84;
                        let bridge =
                            (0.55 * d_hx * dx + 0.55 * d_vy * dy + 0.25 * d_diag * dx * dy)
                                .clamp(0.0, 1.0);
                        (isolated_shape + (1.0 - isolated_shape) * bridge).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    (cov_dot, (rh * col_mult[gx]).clamp(0.05, 1.4))
                } else if col_ghost[gx] > 1e-4 {
                    (col_ghost[gx].clamp(0.0, 0.25), 0.75)
                } else {
                    let bleed = if multi_px {
                        let bleed_x = b_hx * (dx * dx) * 0.22;
                        let bleed_y = b_vy * (dy * dy) * 0.22;
                        let bleed_d = b_diag * (dx * dy) * 0.12;
                        (bleed_x + bleed_y + bleed_d).clamp(0.0, 0.55)
                    } else {
                        (0.08 * (b_hx + b_vy)).clamp(0.0, 0.55)
                    };
                    (bleed, (rh * col_mult[gx]).clamp(0.25, 1.25))
                };

                if cov <= 1e-5 && b_cur <= 1e-5 {
                    continue;
                }

                let grain = 1.0 + 0.04 * coat_grain.data[row_off + x].clamp(-1.5, 1.5);
                let dens = (heat_dens * eff_strength * grain).clamp(0.05, 1.5);
                let tm0 = ink_t[0].powf(dens);
                let tm1 = ink_t[1].powf(dens);
                let tm2 = ink_t[2].powf(dens);
                let p = x * 3;
                out_row[p] = (out_row[p] * (1.0 - cov * (1.0 - tm0))).clamp(0.0, 1.0);
                out_row[p + 1] = (out_row[p + 1] * (1.0 - cov * (1.0 - tm1))).clamp(0.0, 1.0);
                out_row[p + 2] = (out_row[p + 2] * (1.0 - cov * (1.0 - tm2))).clamp(0.0, 1.0);
            }
        });

    notes.push(format!(
        "thermal: dither={}, dot_px={:.1} ({gw}x{gh})",
        tp.dither, dot
    ));
    paper_lin
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::img::luminance_img;
    use crate::model::{PageArtwork, PressParams};

    fn make_gray_artwork(w: usize, h: usize, val: f32) -> PageArtwork {
        PageArtwork {
            size_px: (w, h),
            dpi: 203.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(RgbImg::filled(w, h, [val, val, val])),
            name: "gray".to_string(),
        }
    }

    fn make_gradient_artwork(w: usize, h: usize) -> PageArtwork {
        let mut data = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = (0.15 + 0.70 * (x as f32 / w as f32)).clamp(0.0, 1.0);
                let p = (y * w + x) * 3;
                data[p] = v;
                data[p + 1] = v;
                data[p + 2] = v;
            }
        }
        PageArtwork {
            size_px: (w, h),
            dpi: 203.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(RgbImg { w, h, data }),
            name: "grad".to_string(),
        }
    }

    #[test]
    fn test_thermal_determinism_and_dither_modes() {
        let (w, h) = (128, 128);
        let art_mid = make_gray_artwork(w, h, 0.50);
        let art_grad = make_gradient_artwork(w, h);
        let paper = RgbImg::filled(w, h, [0.92, 0.91, 0.88]);
        let paper_lum = luminance_img(&paper).mean();

        let modes = ["atkinson", "floyd-steinberg", "bayer"];
        let mut grad_outputs: Vec<RgbImg> = Vec::new();

        for mode in modes {
            let mut params = PressParams::default();
            params.thermal.enabled = true;
            params.thermal.dither = mode.to_string();
            params.thermal.dot_px = 2.0;
            params.thermal.contrast = 1.0;
            params.thermal.fade = 0.05;
            params.thermal.heat_banding = 0.12;
            params.thermal.nozzle_streaks = 0.20;

            let ctx_mid = ProcessCtx {
                artwork: &art_mid,
                params: &params,
                dpi: 203.0,
                ppmm: 203.0 / 25.4,
                scale: 1.0,
                seed: 203,
                block: false,
            };

            let out1 = render(paper.clone(), &ctx_mid, &mut Vec::new());
            let out2 = render(paper.clone(), &ctx_mid, &mut Vec::new());
            assert_eq!(out1.data, out2.data, "mode {mode} must be deterministic");
            assert!(
                out1.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
                "mode {mode} produced out-of-range values"
            );

            // Estimate effective dot coverage on 50% gray from mean darkening relative to bare paper
            let out_lum = luminance_img(&out1).mean();
            let approx_cov = 1.0 - (out_lum / paper_lum);
            assert!(
                (0.30..=0.65).contains(&approx_cov),
                "mode {mode}: expected ~30-65% midtone coverage on 50% gray, got {:.3}",
                approx_cov
            );

            // Render tonal gradient to verify distinct spatial dither patterns across all 3 modes
            let ctx_grad = ProcessCtx {
                artwork: &art_grad,
                params: &params,
                dpi: 203.0,
                ppmm: 203.0 / 25.4,
                scale: 1.0,
                seed: 203,
                block: false,
            };
            grad_outputs.push(render(paper.clone(), &ctx_grad, &mut Vec::new()));
        }

        // All 3 dither modes must produce distinct outputs on tonal gradients
        assert_ne!(
            grad_outputs[0].data, grad_outputs[1].data,
            "atkinson vs floyd-steinberg"
        );
        assert_ne!(
            grad_outputs[0].data, grad_outputs[2].data,
            "atkinson vs bayer"
        );
        assert_ne!(
            grad_outputs[1].data, grad_outputs[2].data,
            "floyd-steinberg vs bayer"
        );
    }
}
