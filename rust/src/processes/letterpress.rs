//! Physical Letterpress & Woodblock relief print simulation.
//!
//! Models deep-impression relief printing on thick cotton rag stock:
//! 1. Clean 2-plate separation (lampblack primary + optional broadside vermilion accent).
//! 2. Outer-rim ink squash halo (ink forced toward the perimeter of metal/wood type faces).
//! 3. Anisotropic woodblock grain veins peeking through large solid inked areas.
//! 4. Uneven platen / hand-press impression pressure across the sheet.
//! 5. Directional raking-light deboss / emboss relief shading with recessed walls and cotton pillow rim.

use rayon::prelude::*;

use crate::img::{
    gaussian_filter_gray, gradient_gray, luminance_rgb, resize_bilinear_gray, resize_box_gray,
    rng_for, sample_bilinear_gray, shift_gray, smooth_noise, BorderMode, GrayImg, RgbImg,
};
use crate::press::ink_transmittance;
use crate::processes::{composite_artwork_rgb, ProcessCtx};

/// Fast Gaussian blur that downsamples for large sigmas (`> 3.5 px`).
pub(crate) fn fast_blur_gray(img: &GrayImg, sigma: f32) -> GrayImg {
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

/// Generate an anisotropic woodblock grain pore/vein mask in `[0, 1]` oriented along `angle_deg`.
pub(crate) fn build_woodgrain_mask(
    h: usize,
    w: usize,
    ppmm: f32,
    angle_deg: f32,
    rng: &mut impl rand::Rng,
) -> GrayImg {
    // Base elongated fiber noise (~18:1 aspect along X) + low-freq warp for annual-ring waves
    let fiber_base = smooth_noise(h, w, (0.14 * ppmm).max(0.9), (0.30, 5.4), rng);
    let warp = smooth_noise(h, w, (7.5 * ppmm).max(8.0), (1.0, 1.0), rng);

    let rad = angle_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let rotate = angle_deg.rem_euclid(180.0).min(180.0 - angle_deg.rem_euclid(180.0)) > 0.5;
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let ring_freq = std::f32::consts::TAU / (1.15 * ppmm).max(4.0);

    let mut data = vec![0.0f32; w * h];
    data.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let row_off = y * w;
            let ry = y as f32 - cy;
            for (x, slot) in row.iter_mut().enumerate() {
                let idx = row_off + x;
                let rx = x as f32 - cx;
                let v_coord = -rx * sin_a + ry * cos_a;
                let f_val = if rotate {
                    let sx = cx + rx * cos_a + ry * sin_a;
                    let sy = cy - rx * sin_a + ry * cos_a;
                    sample_bilinear_gray(&fiber_base, sy, sx, BorderMode::Reflect)
                } else {
                    fiber_base.data[idx]
                };
                let ring = ((v_coord * ring_freq) + 1.65 * warp.data[idx]).sin();
                // Sharp positive veins/pores where wood grain opens up
                let combined = 0.62 * f_val + 0.38 * ring;
                *slot = ((combined - 0.15) / 1.55).clamp(0.0, 1.0);
            }
        });

    GrayImg { w, h, data }
}

/// Separate artwork into `(black_cov, accent_cov)` plates.
pub(crate) fn separate_plates(src: &RgbImg, accent_color: Option<[f32; 3]>) -> (GrayImg, GrayImg) {
    let (w, h) = (src.w, src.h);
    let n = w * h;
    let mut black = vec![0.0f32; n];
    let mut accent = vec![0.0f32; n];

    if let Some(acc) = accent_color {
        let acc_lum = luminance_rgb(acc);
        let da = [acc[0] - acc_lum, acc[1] - acc_lum, acc[2] - acc_lum];
        let da_norm = (da[0] * da[0] + da[1] * da[1] + da[2] * da[2]).sqrt().max(1e-5);
        let d_white = [1.0 - acc[0], 1.0 - acc[1], 1.0 - acc[2]];
        let d_white_sq =
            (d_white[0] * d_white[0] + d_white[1] * d_white[1] + d_white[2] * d_white[2])
                .max(1e-4);

        black
            .par_iter_mut()
            .zip(accent.par_iter_mut())
            .zip(src.data.par_chunks_exact(3))
            .for_each(|((b_slot, a_slot), px)| {
                let r = px[0].clamp(0.0, 1.0);
                let g = px[1].clamp(0.0, 1.0);
                let b = px[2].clamp(0.0, 1.0);
                let lum = luminance_rgb([r, g, b]).clamp(0.0, 1.0);
                let raw_ink = (1.0 - lum).clamp(0.0, 1.0);
                if raw_ink < 0.015 {
                    return;
                }
                // Crisp relief-block tonal curve: lifts stray noise, deepens letterforms & blocks
                let shaped = ((raw_ink - 0.015) / 0.965).clamp(0.0, 1.0).powf(0.88);

                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let sat = if max_c > 1e-4 {
                    (max_c - min_c) / max_c
                } else {
                    0.0
                };

                let warm_delta = (r - g).min(r - b);
                let warm_w = ((warm_delta - 0.12) / 0.10).clamp(0.0, 1.0);

                let dp = [r - lum, g - lum, b - lum];
                let dp_norm = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
                let hue_w = if sat > 0.22 && dp_norm > 1e-4 {
                    let cos_hue = (dp[0] * da[0] + dp[1] * da[1] + dp[2] * da[2])
                        / (dp_norm * da_norm);
                    ((sat - 0.22) / 0.14).clamp(0.0, 1.0)
                        * ((cos_hue - 0.68) / 0.18).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                let w_acc = warm_w.max(hue_w);
                if w_acc > 1e-4 {
                    let proj = (((1.0 - r) * d_white[0]
                        + (1.0 - g) * d_white[1]
                        + (1.0 - b) * d_white[2])
                        / d_white_sq)
                        .clamp(0.0, 1.0);
                    *a_slot = (proj.powf(0.90) * w_acc).clamp(0.0, 1.0);
                    *b_slot = (shaped * (1.0 - w_acc)).clamp(0.0, 1.0);
                } else {
                    *b_slot = shaped;
                }
            });
    } else {
        black
            .par_iter_mut()
            .zip(src.data.par_chunks_exact(3))
            .for_each(|(b_slot, px)| {
                let lum = luminance_rgb([
                    px[0].clamp(0.0, 1.0),
                    px[1].clamp(0.0, 1.0),
                    px[2].clamp(0.0, 1.0),
                ])
                .clamp(0.0, 1.0);
                let raw_ink = (1.0 - lum).clamp(0.0, 1.0);
                if raw_ink >= 0.015 {
                    *b_slot = ((raw_ink - 0.015) / 0.965).clamp(0.0, 1.0).powf(0.88);
                }
            });
    }

    (
        GrayImg { w, h, data: black },
        GrayImg { w, h, data: accent },
    )
}

/// Prepare ink coverage and local density multiplier for one letterpress plate,
/// modeling outer-rim squash halo, slight edge roughness, woodblock grain, and platen pressure.
#[allow(clippy::too_many_arguments)]
fn apply_plate_ink(
    paper_lin: &mut RgbImg,
    cov: &GrayImg,
    ink_srgb: [f32; 3],
    squash_halo: f32,
    woodgrain: f32,
    wood_mask: Option<&GrayImg>,
    pressure_mult: &[f32],
    edge_noise: &GrayImg,
    ppmm: f32,
) {
    let (w, h) = (cov.w, cov.h);
    let sq = squash_halo.clamp(0.0, 1.5);

    // Slight physical press spread + rag-paper edge roughness
    let spread_sig = (0.015 * ppmm * sq).clamp(0.0, 1.2);
    let cov_ink: GrayImg = if spread_sig > 0.10 {
        let sp = gaussian_filter_gray(cov, spread_sig, spread_sig, BorderMode::Reflect);
        let gain = 0.82 + 0.18 * sq.min(1.0);
        let data = cov
            .data
            .par_iter()
            .zip(sp.data.par_iter())
            .zip(edge_noise.data.par_iter())
            .map(|((&c, &s), &en)| {
                let base = c.max(s * gain);
                let edge_band = (4.0 * base * (1.0 - base)).max(0.0);
                (base + 0.045 * sq * en * edge_band).clamp(0.0, 1.0)
            })
            .collect();
        GrayImg { w, h, data }
    } else {
        cov.clone()
    };

    // Inner core vs outer rim for wet-ink squash bead
    let inner_sig = (0.045 * ppmm).max(0.8);
    let inner = gaussian_filter_gray(&cov_ink, inner_sig, inner_sig, BorderMode::Reflect);

    // Large solid-block detector for woodgrain (keeps thin body text clean and readable)
    let solid_mask = if woodgrain > 1e-4 && wood_mask.is_some() {
        Some(fast_blur_gray(&cov_ink, (0.35 * ppmm).max(1.5)))
    } else {
        None
    };

    let t_rgb = ink_transmittance(ink_srgb);
    let ln_t = [t_rgb[0].ln(), t_rgb[1].ln(), t_rgb[2].ln()];

    paper_lin
        .data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, px)| {
            let c = cov_ink.data[i];
            if c <= 1e-5 {
                return;
            }
            let inn = inner.data[i];
            let rim = (c - 0.65 * inn).clamp(0.0, 1.0);
            let solid_interior = ((inn - 0.50) / 0.50).clamp(0.0, 1.0) * c;

            let mut dens = (1.0 - 0.18 * sq * solid_interior + 0.55 * sq * rim) * pressure_mult[i];
            let mut eff_c = c;

            if let (Some(ref sm), Some(wm)) = (&solid_mask, wood_mask) {
                let w_solid = ((sm.data[i] - 0.45) / 0.40).clamp(0.0, 1.0);
                if w_solid > 0.0 {
                    let pore = wm.data[i] * w_solid * woodgrain;
                    eff_c = (eff_c * (1.0 - 0.40 * pore)).clamp(0.0, 1.0);
                    dens *= (1.0 - 0.28 * pore).clamp(0.25, 1.0);
                }
            }

            dens = dens.clamp(0.10, 2.8);
            let tm0 = (ln_t[0] * dens).exp();
            let tm1 = (ln_t[1] * dens).exp();
            let tm2 = (ln_t[2] * dens).exp();

            px[0] = (px[0] * (1.0 - eff_c * (1.0 - tm0))).clamp(0.0, 1.0);
            px[1] = (px[1] * (1.0 - eff_c * (1.0 - tm1))).clamp(0.0, 1.0);
            px[2] = (px[2] * (1.0 - eff_c * (1.0 - tm2))).clamp(0.0, 1.0);
        });
}

/// Apply directional raking-light physical deboss indentation + cotton pillow rim onto `paper_lin`.
pub(crate) fn apply_deboss_relief(
    paper_lin: &mut RgbImg,
    press_mask: &GrayImg,
    depth: f32,
    width_um: f32,
    light_angle_deg: f32,
    ppmm: f32,
) {
    if depth <= 1e-4 || !press_mask.any_nonzero() {
        return;
    }
    let (w, h) = (paper_lin.w, paper_lin.h);
    let w_px = (width_um.clamp(0.0, 2000.0) / 1000.0 * ppmm).max(1.2);
    let depressed = fast_blur_gray(press_mask, w_px * 0.55);
    let wide = fast_blur_gray(press_mask, w_px * 1.8);

    // Height field: negative = pressed down into cotton paper; positive = subtle pillow rim
    let height = GrayImg {
        w,
        h,
        data: depressed
            .data
            .par_iter()
            .zip(wide.data.par_iter())
            .map(|(&d, &wd)| -d + 0.22 * (wd - d).max(0.0))
            .collect(),
    };

    let (gy, gx) = gradient_gray(&height);

    // Raking light vector pointing toward the light source (135 deg -> top-left (-0.707, -0.707))
    let rad = light_angle_deg.to_radians();
    let light_x = rad.cos();
    let light_y = -rad.sin();
    let gain = depth * (w_px * 1.35);
    let ao_gain = 0.06 * depth;

    paper_lin
        .data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, px)| {
            let nx = -gx.data[i];
            let ny = -gy.data[i];
            let ndotl = nx * light_x + ny * light_y;
            let dir_light = (ndotl * gain).clamp(-0.36, 0.34);
            let ao = ao_gain * depressed.data[i].clamp(0.0, 1.0);
            let shade = (1.0 + dir_light - ao).clamp(0.55, 1.38);
            px[0] = (px[0] * shade).clamp(0.0, 1.0);
            px[1] = (px[1] * shade).clamp(0.0, 1.0);
            px[2] = (px[2] * shade).clamp(0.0, 1.0);
        });
}

/// Render physical Letterpress & Woodblock relief print onto linear-RGB cotton rag paper.
pub fn render(mut paper_lin: RgbImg, ctx: &ProcessCtx<'_>, notes: &mut Vec<String>) -> RgbImg {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 {
        return paper_lin;
    }

    let src = composite_artwork_rgb(ctx.artwork, w, h, ctx.scale);
    let lp = &ctx.params.letterpress;
    let mut rng = rng_for(ctx.seed, "letterpress");

    // 1. Plate separation (primary black + optional broadside accent)
    let (black_cov, accent_raw) = separate_plates(&src, lp.accent_color);
    let has_black = black_cov.any_nonzero();
    let has_accent = lp.accent_color.is_some() && accent_raw.any_nonzero();

    // Subtle second-pass lockup registration shift for accent plate (+40, -30 um)
    let accent_cov = if has_accent {
        let dx = 0.040 * ctx.ppmm;
        let dy = -0.030 * ctx.ppmm;
        shift_gray(&accent_raw, dx, dy, BorderMode::Constant(0.0))
    } else {
        accent_raw
    };

    // 2. Broad platen / hand-press impression pressure variation
    let pressure_mult: Vec<f32> = if lp.plate_pressure_var > 1e-4 {
        let p_noise = smooth_noise(h, w, (35.0 * ctx.ppmm).max(8.0), (1.0, 1.0), &mut rng);
        let pv = lp.plate_pressure_var;
        p_noise
            .data
            .par_iter()
            .map(|&v| (1.0 + pv * 0.35 * v).clamp(0.55, 1.35))
            .collect()
    } else {
        vec![1.0f32; w * h]
    };

    // 3. Shared woodblock grain mask & fine edge-roughness noise
    let wood_mask = if lp.woodgrain > 1e-4 && (has_black || has_accent) {
        Some(build_woodgrain_mask(
            h,
            w,
            ctx.ppmm,
            lp.woodgrain_angle_deg,
            &mut rng,
        ))
    } else {
        None
    };
    let edge_noise = if lp.squash_halo > 1e-4 && (has_black || has_accent) {
        smooth_noise(h, w, (0.08 * ctx.ppmm).max(0.8), (1.0, 1.0), &mut rng)
    } else {
        GrayImg::zeros(w, h)
    };

    // 4. Composite ink plates onto cotton rag paper
    if has_black {
        apply_plate_ink(
            &mut paper_lin,
            &black_cov,
            lp.ink_color,
            lp.squash_halo,
            lp.woodgrain,
            wood_mask.as_ref(),
            &pressure_mult,
            &edge_noise,
            ctx.ppmm,
        );
    }
    if has_accent {
        if let Some(acc_col) = lp.accent_color {
            apply_plate_ink(
                &mut paper_lin,
                &accent_cov,
                acc_col,
                lp.squash_halo,
                lp.woodgrain,
                wood_mask.as_ref(),
                &pressure_mult,
                &edge_noise,
                ctx.ppmm,
            );
        }
    }

    // 5. Physical cotton-rag deboss / emboss directional relief lighting
    if lp.deboss > 1e-4 && (has_black || has_accent) {
        let press_data: Vec<f32> = black_cov
            .data
            .par_iter()
            .zip(accent_cov.data.par_iter())
            .zip(pressure_mult.par_iter())
            .map(|((&b, &a), &pm)| (b.max(a) * pm).clamp(0.0, 1.25))
            .collect();
        let press_mask = GrayImg {
            w,
            h,
            data: press_data,
        };
        apply_deboss_relief(
            &mut paper_lin,
            &press_mask,
            lp.deboss,
            lp.deboss_width_um,
            lp.light_angle_deg,
            ctx.ppmm,
        );
    }

    notes.push(format!(
        "letterpress: deboss={:.2}, plates={}",
        lp.deboss,
        if has_accent { "black+accent" } else { "black" }
    ));
    paper_lin
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::model::{PageArtwork, PressParams};

    fn make_square_artwork(w: usize, h: usize) -> PageArtwork {
        let mut img = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in (h / 4)..(3 * h / 4) {
            for x in (w / 4)..(3 * w / 4) {
                img.set(x, y, [0.02, 0.02, 0.02]);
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
            source_rgb: Some(img),
            name: "square".to_string(),
        }
    }

    #[test]
    fn test_letterpress_determinism_and_deboss_relief() {
        let (w, h) = (128, 128);
        let art = make_square_artwork(w, h);
        let paper = RgbImg::filled(w, h, [0.86, 0.82, 0.72]);

        let mut p_deb = PressParams::default();
        p_deb.letterpress.enabled = true;
        p_deb.letterpress.deboss = 0.9;
        p_deb.letterpress.deboss_width_um = 180.0;
        p_deb.letterpress.light_angle_deg = 135.0;
        p_deb.letterpress.plate_pressure_var = 0.0;
        p_deb.letterpress.squash_halo = 0.3;

        let ctx_deb = ProcessCtx {
            artwork: &art,
            params: &p_deb,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 7,
            block: false,
        };
        let out1 = render(paper.clone(), &ctx_deb, &mut Vec::new());
        let out2 = render(paper.clone(), &ctx_deb, &mut Vec::new());
        assert_eq!(out1.data, out2.data);
        assert!(out1.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        // Compare against flat (deboss = 0.0)
        let mut p_flat = p_deb.clone();
        p_flat.letterpress.deboss = 0.0;
        let ctx_flat = ProcessCtx {
            artwork: &art,
            params: &p_flat,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 7,
            block: false,
        };
        let out_flat = render(paper, &ctx_flat, &mut Vec::new());

        // Measure bare-paper rim just outside the left edge (x = 30..32) vs right edge (x = 96..98)
        let mean_band = |img: &RgbImg, x0: usize, x1: usize| -> f32 {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for y in 44..84 {
                for x in x0..x1 {
                    let px = img.get(x, y);
                    sum += luminance_rgb(px);
                    cnt += 1;
                }
            }
            sum / cnt as f32
        };

        let left_deb = mean_band(&out1, 29, 32);
        let right_deb = mean_band(&out1, 96, 99);
        let left_flat = mean_band(&out_flat, 29, 32);
        let right_flat = mean_band(&out_flat, 96, 99);

        let asym_deb = right_deb - left_deb;
        let asym_flat = (right_flat - left_flat).abs();
        assert!(
            asym_deb > 0.08,
            "expected right bevel ({right_deb}) noticeably brighter than left shadow ({left_deb}), diff={asym_deb}"
        );
        assert!(
            asym_flat < 0.02,
            "expected flat render to be nearly symmetric, asym_flat={asym_flat}"
        );
    }

    #[test]
    fn test_letterpress_black_and_vermilion_separation() {
        let (w, h) = (128, 96);
        let mut img = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        // Left block: black; Right block: vivid vermilion
        for y in 20..76 {
            for x in 16..54 {
                img.set(x, y, [0.03, 0.03, 0.03]);
            }
            for x in 74..112 {
                img.set(x, y, [0.85, 0.14, 0.10]);
            }
        }
        let art = PageArtwork {
            size_px: (w, h),
            dpi: 300.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(img),
            name: "two-color".to_string(),
        };
        let mut params = PressParams::default();
        params.letterpress.enabled = true;
        params.letterpress.accent_color = Some([0.74, 0.15, 0.10]);

        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 11,
            block: false,
        };
        let paper = RgbImg::filled(w, h, [0.88, 0.85, 0.78]);
        let out = render(paper, &ctx, &mut Vec::new());

        let blk = out.get(35, 48);
        let red = out.get(93, 48);
        assert!(
            blk[0] < 0.05 && blk[1] < 0.05 && blk[2] < 0.05,
            "black block should stay dark: {blk:?}"
        );
        assert!(
            red[0] > red[1] * 3.0 && red[0] > red[2] * 3.0 && red[0] > 0.25,
            "vermilion block should render vivid red: {red:?}"
        );
    }
}
