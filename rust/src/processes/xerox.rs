//! Multi-generation Xerox / punk-zine photocopy simulation.
//!
//! Models compounding electrophotographic copy generations:
//! 1. Optical slit-lens softening and subtle per-generation feed skew/shift.
//! 2. Photoconductor gamma/contrast S-curve crush with midtone toner breakup.
//! 3. Xerographic edge effect (electric-field fringe boost and solid-black interior hollowing).
//! 4. Platen glass dust speckles that bloat and compound across subsequent generations.
//! 5. Vertical corona-wire and scanner-glass streaks.
//! 6. Irregular dark platen-lid border shadow around page margins.

use rand::Rng;
use rayon::prelude::*;

use crate::img::{
    gaussian_filter_1d, gaussian_filter_gray, rand_normal, rand_poisson, resize_bilinear_gray,
    resize_box_gray, rng_for, sample_bilinear_gray, smooth_noise, srgb_to_linear_rgb, BorderMode,
    GrayImg, RgbImg,
};
use crate::processes::{artwork_luminance, composite_artwork_rgb, ProcessCtx};

/// Fast Gaussian blur that downsamples for large sigmas (`> 3.5 px`) to stay fast at 300+ DPI.
fn fast_blur_gray(img: &GrayImg, sigma: f32) -> GrayImg {
    if sigma <= 1e-4 || img.w == 0 || img.h == 0 {
        return img.clone();
    }
    if sigma <= 3.5 || img.w < 16 || img.h < 16 {
        return gaussian_filter_gray(img, sigma, sigma, BorderMode::Reflect);
    }
    let f = (sigma / 2.2).floor().clamp(2.0, 8.0) as usize;
    let sw = (img.w / f).max(2);
    let sh = (img.h / f).max(2);
    let small = resize_box_gray(img, sw, sh);
    let sig_s = sigma / (f as f32);
    let blurred = gaussian_filter_gray(&small, sig_s, sig_s, BorderMode::Reflect);
    resize_bilinear_gray(&blurred, img.w, img.h)
}

/// Parallel bilinear affine rotation + translation around image center.
pub(crate) fn affine_skew_shift(
    img: &GrayImg,
    angle_rad: f32,
    dx: f32,
    dy: f32,
    oob_val: f32,
) -> GrayImg {
    let (w, h) = (img.w, img.h);
    if w == 0 || h == 0 || (angle_rad.abs() < 1e-6 && dx.abs() < 1e-4 && dy.abs() < 1e-4) {
        return img.clone();
    }
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let cos_a = angle_rad.cos();
    let sin_a = angle_rad.sin();
    let mode = BorderMode::Constant(oob_val);

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let ry = y as f32 - cy - dy;
            let ry_sin = ry * sin_a;
            let ry_cos = ry * cos_a;
            for (x, slot) in row.iter_mut().enumerate() {
                let rx = x as f32 - cx - dx;
                let sx = cx + rx * cos_a + ry_sin;
                let sy = cy - rx * sin_a + ry_cos;
                *slot = sample_bilinear_gray(img, sy, sx, mode);
            }
        });
    GrayImg { w, h, data: out }
}

/// Normalized logistic S-curve centered at `thr` with steepness `s`, mapping `[0, 1] -> [0, 1]`.
#[inline]
pub(crate) fn s_curve_contrast(x: f32, thr: f32, s: f32, s0: f32, inv_span: f32) -> f32 {
    let raw = 1.0 / (1.0 + (-s * (x - thr)).exp());
    ((raw - s0) * inv_span).clamp(0.0, 1.0)
}

/// Stamp a soft-edged circular toner speck (or void when `is_void`) onto `toner`.
pub(crate) fn stamp_speck(toner: &mut GrayImg, cx: f32, cy: f32, radius: f32, strength: f32, is_void: bool) {
    let (w, h) = (toner.w, toner.h);
    let r_pad = radius + 0.75;
    let y0 = (cy - r_pad).floor().max(0.0) as usize;
    let y1 = (cy + r_pad).ceil().min((h - 1) as f32) as usize;
    let x0 = (cx - r_pad).floor().max(0.0) as usize;
    let x1 = (cx + r_pad).ceil().min((w - 1) as f32) as usize;
    for y in y0..=y1 {
        let dy = y as f32 - cy;
        let row_off = y * w;
        for x in x0..=x1 {
            let dx = x as f32 - cx;
            let d = dx.hypot(dy);
            let cov = ((r_pad - d) / 0.9).clamp(0.0, 1.0);
            if cov > 0.0 {
                let slot = &mut toner.data[row_off + x];
                if is_void {
                    *slot = (*slot * (1.0 - cov * strength)).clamp(0.0, 1.0);
                } else {
                    let v = strength * cov;
                    if v > *slot {
                        *slot = v;
                    }
                }
            }
        }
    }
}

/// Run multi-generation Xerox degradation + platen border shadow on a normalized toner density map.
/// Returns `(degraded_toner, net_angle_rad, net_dx, net_dy)`.
pub(crate) fn run_xerox_generations(
    mut toner: GrayImg,
    xp: &crate::model::XeroxParams,
    ppmm: f32,
    seed: i64,
    block: bool,
) -> (GrayImg, f32, f32, f32) {
    let (w, h) = (toner.w, toner.h);
    let gens = xp.generations.clamp(1, 6);
    let gamma = xp.gamma.clamp(0.4, 2.5);
    let thr = xp.threshold.clamp(0.15, 0.85);
    let k = (xp.contrast * 1.45).max(1.0);
    // Logistic steepness per generation calibrated so 1 gen is punchy and 3-6 gens crush authentically.
    let s = k * 2.15;
    let s0 = 1.0 / (1.0 + (s * thr).exp());
    let s1 = 1.0 / (1.0 + (-s * (1.0 - thr)).exp());
    let inv_span = 1.0 / (s1 - s0).max(1e-5);
    let oob_val = if !block {
        (0.28 * xp.border_shadow).clamp(0.0, 0.55)
    } else {
        0.0
    };

    let area_mpx = (w as f64 * h as f64) / 1_000_000.0;
    let mut net_angle = 0.0f32;
    let mut net_dx = 0.0f32;
    let mut net_dy = 0.0f32;

    for gen in 0..gens {
        let mut rng = rng_for(seed, &format!("xerox_gen_{gen}"));

        // 1. Per-generation optical softening & micro-skew
        let blur_sig = (0.045 * ppmm).max(0.45);
        toner = gaussian_filter_gray(&toner, blur_sig, blur_sig, BorderMode::Reflect);

        if xp.skew_per_gen_deg > 0.01 {
            let sign = if gen % 2 == 0 { 1.0f32 } else { -1.0f32 };
            let mag = rng.gen_range(0.55..=1.05) * xp.skew_per_gen_deg;
            let angle_rad = (sign * mag).to_radians();
            let max_shift = 0.25 * ppmm;
            let dx = rng.gen_range(-max_shift..=max_shift);
            let dy = rng.gen_range(-max_shift..=max_shift);
            net_angle += angle_rad;
            net_dx += dx;
            net_dy += dy;
            toner = affine_skew_shift(&toner, angle_rad, dx, dy, oob_val);
        }

        // 2. Contrast / gamma crush & midtone toner breakup grain
        let fine_grain = smooth_noise(h, w, 0.55, (1.0, 1.0), &mut rng);
        let med_grain = smooth_noise(h, w, 1.8, (1.0, 1.0), &mut rng);
        let breakup = xp.midtone_breakup.max(0.0);

        toner
            .data
            .par_iter_mut()
            .zip(fine_grain.data.par_iter())
            .zip(med_grain.data.par_iter())
            .for_each(|((t, &fg), &mg)| {
                let tg = t.clamp(0.0, 1.0).powf(gamma);
                let grain = 0.65 * fg + 0.35 * mg;
                let mid_band = (4.0 * tg * (1.0 - tg)).max(0.0).sqrt();
                let perturbed = (tg + breakup * 0.35 * grain * mid_band).clamp(0.0, 1.0);
                *t = s_curve_contrast(perturbed, thr, s, s0, inv_span);
            });

        // 3. Xerographic edge effect: boost edges, subtly hollow/mottle heavy solid interiors
        let wide_sig = (0.9 * ppmm).max(2.0);
        let wide = fast_blur_gray(&toner, wide_sig);
        let mottle_amt = xp.toner_mottle.max(0.0);
        if mottle_amt > 1e-4 {
            let mottle_lo = smooth_noise(h, w, (1.5 * ppmm).max(3.0), (1.0, 1.0), &mut rng);
            let mottle_hi = smooth_noise(h, w, (0.35 * ppmm).max(1.2), (1.0, 1.0), &mut rng);
            toner
                .data
                .par_iter_mut()
                .zip(wide.data.par_iter())
                .zip(mottle_lo.data.par_iter())
                .zip(mottle_hi.data.par_iter())
                .for_each(|(((t, &wv), &ml), &mh)| {
                    let tv = *t;
                    let edge_boost = (tv - wv).clamp(0.0, 1.0) * 0.24 * mottle_amt;
                    let mut out_v = tv + edge_boost;
                    if tv > 0.7 && wv > 0.7 {
                        let solid = ((tv - 0.7) / 0.3).clamp(0.0, 1.0)
                            * ((wv - 0.7) / 0.3).clamp(0.0, 1.0);
                        let n = (0.65 * ml + 0.35 * mh).clamp(-1.6, 1.6);
                        let hollow = solid * mottle_amt * 0.25 * (0.55 + 0.45 * n).max(0.0);
                        out_v -= hollow;
                    }
                    *t = out_v.clamp(0.0, 1.0);
                });
        } else {
            // Even with toner_mottle == 0, keep subtle electrostatic fringe crisping
            toner
                .data
                .par_iter_mut()
                .zip(wide.data.par_iter())
                .for_each(|(t, &wv)| {
                    let edge_boost = (*t - wv).clamp(0.0, 1.0) * 0.08;
                    *t = (*t + edge_boost).clamp(0.0, 1.0);
                });
        }

        // 4. Platen dust & stray toner speckles (compounding across generations)
        if xp.speckle > 1e-4 {
            let lambda = (xp.speckle as f64 * 1650.0 * area_mpx) / (gens as f64);
            let n_specks = rand_poisson(&mut rng, lambda).min(8000);
            for _ in 0..n_specks {
                let cx = rng.gen_range(0.0..(w as f32));
                let cy = rng.gen_range(0.0..(h as f32));
                let u: f32 = rng.gen();
                let radius = if u < 0.72 {
                    rng.gen_range(0.45..=1.15)
                } else if u < 0.94 {
                    rng.gen_range(1.15..=2.0)
                } else {
                    rng.gen_range(2.0..=2.9)
                };
                let is_void = rng.gen::<f32>() < 0.12;
                let strength = rng.gen_range(0.55..=1.0);
                stamp_speck(&mut toner, cx, cy, radius, strength, is_void);
            }
        }

        // 5. Vertical corona-wire / scanner-glass streaks
        if xp.streaks > 1e-4 {
            let count_f = (xp.streaks * (w as f32 / 140.0).max(2.0)) / (gens as f32).sqrt();
            let n_streaks = (count_f.round() as usize).clamp(1, 24);
            let prof_sig = (8.0 * ppmm).max(10.0);
            for _ in 0..n_streaks {
                let cx = rng.gen_range(0..w);
                let half_w: isize = if rng.gen::<f32>() < 0.65 { 0 } else { 1 };
                let is_dropout = rng.gen::<f32>() < 0.25;
                let base_str = rng.gen_range(0.10..=0.40) * xp.streaks.clamp(0.0, 1.5);

                // Smooth intermittent Y profile
                let mut raw_y = vec![0.0f32; h];
                for v in &mut raw_y {
                    *v = rand_normal(&mut rng);
                }
                let smooth_y = gaussian_filter_1d(&raw_y, prof_sig, BorderMode::Reflect);
                let (mean_y, std_y) = {
                    let mean = smooth_y.iter().map(|&v| v as f64).sum::<f64>() / (h as f64);
                    let var = smooth_y
                        .iter()
                        .map(|&v| {
                            let d = v as f64 - mean;
                            d * d
                        })
                        .sum::<f64>()
                        / (h as f64);
                    (mean as f32, var.max(1e-8).sqrt() as f32)
                };
                let inv_std = 1.0 / std_y;

                for (y, &sy) in smooth_y.iter().enumerate() {
                    let mod_y = (0.55 + 0.45 * ((sy - mean_y) * inv_std)).clamp(0.0, 1.3);
                    if mod_y <= 0.05 {
                        continue;
                    }
                    let val = (base_str * mod_y).clamp(0.0, 0.85);
                    let row_off = y * w;
                    for dx in -half_w..=half_w {
                        let xx = cx as isize + dx;
                        if xx < 0 || (xx as usize) >= w {
                            continue;
                        }
                        let w_falloff = if dx == 0 { 1.0 } else { 0.48 };
                        let s_val = val * w_falloff;
                        let slot = &mut toner.data[row_off + xx as usize];
                        if is_dropout {
                            *slot = (*slot * (1.0 - s_val * 0.75)).clamp(0.0, 1.0);
                        } else {
                            *slot = (*slot + s_val * (1.0 - *slot * 0.5)).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
    }

    // 6. Dark scanner-lid / platen border shadow
    if !block && xp.border_shadow > 1e-4 {
        let mut brng = rng_for(seed, "xerox_border");
        let lo_n = smooth_noise(h, w, (3.2 * ppmm).max(5.0), (1.0, 1.0), &mut brng);
        let hi_n = smooth_noise(h, w, 1.2, (1.0, 1.0), &mut brng);

        // Make 1-2 edges noticeably deeper as if the book/original sat crooked under the copier lid
        let mut edge_w = [0.0f32; 4]; // left, right, top, bottom
        let heavy_a = brng.gen_range(0..4);
        let heavy_b = (heavy_a + brng.gen_range(1..=2)) % 4;
        let max_cap = (w.min(h) as f32 * 0.07).max(2.0);
        for (idx, slot) in edge_w.iter_mut().enumerate() {
            let mm = if idx == heavy_a {
                brng.gen_range(5.2..=8.2)
            } else if idx == heavy_b {
                brng.gen_range(3.6..=6.4)
            } else {
                brng.gen_range(1.6..=3.6)
            };
            *slot = (mm * ppmm).min(max_cap);
        }
        let bs = xp.border_shadow.clamp(0.0, 1.5);

        toner
            .data
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let row_off = y * w;
                let d_top = y as f32;
                let d_bot = (h - 1 - y) as f32;
                let f_top = (1.0 - d_top / edge_w[2].max(1.0)).clamp(0.0, 1.0);
                let f_bot = (1.0 - d_bot / edge_w[3].max(1.0)).clamp(0.0, 1.0);
                for (x, slot) in row.iter_mut().enumerate() {
                    let d_left = x as f32;
                    let d_right = (w - 1 - x) as f32;
                    let f_left = (1.0 - d_left / edge_w[0].max(1.0)).clamp(0.0, 1.0);
                    let f_right = (1.0 - d_right / edge_w[1].max(1.0)).clamp(0.0, 1.0);

                    let edge_f = f_left.max(f_right).max(f_top).max(f_bot);
                    if edge_f <= 0.0 {
                        continue;
                    }
                    let idx = row_off + x;
                    let n_lo = lo_n.data[idx];
                    let n_hi = hi_n.data[idx];
                    // Gritty ragged photocopier lid edge transition
                    let ragged = edge_f + 0.24 * n_lo + 0.14 * n_hi;
                    let mask = ((ragged - 0.18) / 0.42).clamp(0.0, 1.0);
                    if mask > 0.0 {
                        let grit = (0.82 + 0.18 * n_hi).clamp(0.45, 1.0);
                        let shadow_val = (mask * grit * bs).clamp(0.0, 0.96);
                        if shadow_val > *slot {
                            *slot = shadow_val;
                        }
                    }
                }
            });
    }

    (toner, net_angle, net_dx, net_dy)
}

/// Render multi-generation Xerox / photocopy simulation onto linear-RGB paper.
pub fn render(mut paper_lin: RgbImg, ctx: &ProcessCtx<'_>, notes: &mut Vec<String>) -> RgbImg {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 {
        return paper_lin;
    }

    let src = composite_artwork_rgb(ctx.artwork, w, h, ctx.scale);
    let lum = artwork_luminance(&src);
    let xp = &ctx.params.xerox;

    let toner_init = GrayImg {
        w,
        h,
        data: lum
            .data
            .par_iter()
            .map(|&l| (1.0 - l).clamp(0.0, 1.0))
            .collect(),
    };

    let gens = xp.generations.clamp(1, 6);
    let (toner, _, _, _) = run_xerox_generations(toner_init, xp, ctx.ppmm, ctx.seed, ctx.block);

    // 7. Composite semi-opaque xerographic toner onto linear-RGB paper
    let toner_lin = srgb_to_linear_rgb(xp.toner_color);
    paper_lin
        .data
        .par_chunks_exact_mut(3)
        .zip(toner.data.par_iter())
        .for_each(|(px, &t_raw)| {
            let t = t_raw.clamp(0.0, 1.0);
            if t > 1e-5 {
                let omt = 1.0 - t;
                for ch in 0..3 {
                    let p = px[ch];
                    px[ch] = (p * omt + (toner_lin[ch] * (0.85 + 0.15 * p)) * t).clamp(0.0, 1.0);
                }
            }
        });

    notes.push(format!("xerox: {gens} gen(s)"));
    paper_lin
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::img::luminance_img;
    use crate::model::{PageArtwork, PressParams};

    fn make_midtone_artwork(w: usize, h: usize) -> PageArtwork {
        let mut data = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                // Smooth midtone gradient around 0.5 with dark and light bars
                let v = if x < w / 6 {
                    0.92
                } else if x > (5 * w) / 6 {
                    0.08
                } else {
                    0.35 + 0.30 * (x as f32 / w as f32) + 0.05 * ((y as f32 * 0.2).sin())
                };
                let p = (y * w + x) * 3;
                data[p] = v;
                data[p + 1] = v;
                data[p + 2] = v;
            }
        }
        PageArtwork {
            size_px: (w, h),
            dpi: 300.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(RgbImg { w, h, data }),
            name: "test".to_string(),
        }
    }

    #[test]
    fn test_xerox_determinism_and_bounds() {
        let (w, h) = (128, 128);
        let art = make_midtone_artwork(w, h);
        let mut params = PressParams::default();
        params.xerox.enabled = true;
        params.xerox.generations = 3;

        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 42,
            block: false,
        };
        let paper = RgbImg::filled(w, h, [0.85, 0.84, 0.81]);

        let mut notes1 = Vec::new();
        let out1 = render(paper.clone(), &ctx, &mut notes1);
        let mut notes2 = Vec::new();
        let out2 = render(paper, &ctx, &mut notes2);

        assert_eq!(out1.data, out2.data);
        assert!(out1.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    }

    #[test]
    fn test_xerox_multi_generation_progression() {
        let (w, h) = (160, 160);
        // Flat 50% midtone field so contrast crush & midtone breakup + speckles directly raise variance
        let art = PageArtwork {
            size_px: (w, h),
            dpi: 300.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(RgbImg::filled(w, h, [0.50, 0.50, 0.50])),
            name: "mid".to_string(),
        };
        let paper = RgbImg::filled(w, h, [0.88, 0.88, 0.86]);

        let mut p1 = PressParams::default();
        p1.xerox.enabled = true;
        p1.xerox.generations = 1;
        p1.xerox.border_shadow = 0.0;
        let ctx1 = ProcessCtx {
            artwork: &art,
            params: &p1,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 99,
            block: true,
        };
        let out1 = render(paper.clone(), &ctx1, &mut Vec::new());

        let mut p4 = p1.clone();
        p4.xerox.generations = 4;
        let ctx4 = ProcessCtx {
            artwork: &art,
            params: &p4,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 99,
            block: true,
        };
        let out4 = render(paper, &ctx4, &mut Vec::new());

        let std1 = luminance_img(&out1).std();
        let std4 = luminance_img(&out4).std();
        assert!(
            std4 > std1 * 1.15,
            "expected gen=4 variance ({std4}) to exceed gen=1 ({std1})"
        );
        assert!(out4.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    }
}
