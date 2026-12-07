//! Aniline-purple spirit duplicator ("Ditto" / mimeograph) simulation.
//!
//! Models 1960s–70s alcohol-spirit hectograph / mimeo printing:
//! 1. Dual-scale capillary alcohol bleed with anisotropic paper-fiber wicking.
//! 2. Uneven spirit-roller moisture/fade across the drum and sheet.
//! 3. Progressive edge washout near page margins.
//! 4. Translucent methyl-violet aniline dye transmittance with subtle indigo-violet
//!    sheen in heavy solids and bright lavender-violet feathered halos.

use rayon::prelude::*;

use crate::img::{
    gaussian_filter_1d, gaussian_filter_gray, rand_normal, resize_bilinear_gray, resize_box_gray,
    rng_for, smooth_noise, BorderMode, GrayImg, RgbImg,
};
use crate::press::ink_transmittance;
use crate::processes::{artwork_luminance, composite_artwork_rgb, ProcessCtx};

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

/// Render aniline-purple spirit-duplicator ("Ditto") print onto linear-RGB paper.
pub fn render(mut paper_lin: RgbImg, ctx: &ProcessCtx<'_>, notes: &mut Vec<String>) -> RgbImg {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 {
        return paper_lin;
    }

    let src = composite_artwork_rgb(ctx.artwork, w, h, ctx.scale);
    let lum = artwork_luminance(&src);
    let mp = &ctx.params.mimeograph;
    let mut rng = rng_for(ctx.seed, "mimeograph");

    let raw = GrayImg {
        w,
        h,
        data: lum
            .data
            .par_iter()
            .map(|&l| (1.0 - l).clamp(0.0, 1.0))
            .collect(),
    };

    // 1. Soft capillary aniline bleed into fibrous paper (core + outer feathered halo)
    let bleed_px = (mp.bleed_um.clamp(0.0, 2000.0) / 1000.0 * ctx.ppmm).max(0.0);
    let sig1 = (bleed_px * 0.55).max(0.5);
    let sig2 = (bleed_px * 1.65).max(1.2);
    let core = fast_blur_gray(&raw, sig1);
    let halo = fast_blur_gray(&raw, sig2);

    // Anisotropic fiber-wicking noise (stretched ~3.5:1 along horizontal paper grain)
    let wick_amt = mp.fiber_wick.max(0.0);
    let wick_coarse = if wick_amt > 1e-4 {
        Some(smooth_noise(
            h,
            w,
            (0.35 * ctx.ppmm).max(1.1),
            (0.55, 1.92),
            &mut rng,
        ))
    } else {
        None
    };
    let wick_fine = if wick_amt > 1e-4 {
        Some(smooth_noise(
            h,
            w,
            (0.12 * ctx.ppmm).max(0.65),
            (0.55, 1.92),
            &mut rng,
        ))
    } else {
        None
    };

    // 2. Uneven spirit-drum moisture / fade field + subtle roller banding
    let fade_2d = smooth_noise(h, w, (30.0 * ctx.ppmm).max(8.0), (1.0, 1.0), &mut rng);
    let band_x: Vec<f32> = {
        let mut raw_x = vec![0.0f32; w];
        for v in &mut raw_x {
            *v = rand_normal(&mut rng);
        }
        let sm = gaussian_filter_1d(&raw_x, (6.0 * ctx.ppmm).max(3.0), BorderMode::Reflect);
        let mean = sm.iter().map(|&v| v as f64).sum::<f64>() / (w as f64);
        let var = sm
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (w as f64);
        let inv_std = 1.0 / (var.max(1e-8).sqrt() as f32);
        sm.into_iter()
            .map(|v| ((v - mean as f32) * inv_std).clamp(-2.0, 2.0))
            .collect()
    };

    // 3. Aniline dye transmittance: base methyl-violet, deeper indigo-purple sheen in solids,
    //    and brighter lavender-violet in feathered halos.
    let base_col = mp.dye_color;
    let deep_col = [
        (base_col[0] * 0.72).clamp(0.0, 1.0),
        (base_col[1] * 0.64).clamp(0.0, 1.0),
        (base_col[2] * 0.94).clamp(0.0, 1.0),
    ];
    let halo_col = [
        (base_col[0] * 1.12).clamp(0.0, 1.0),
        (base_col[1] * 1.08).clamp(0.0, 1.0),
        (base_col[2] * 1.08).clamp(0.0, 1.0),
    ];
    let t_base = ink_transmittance(base_col);
    let t_deep = ink_transmittance(deep_col);
    let t_halo = ink_transmittance(halo_col);

    let spirit_fade = mp.spirit_fade.max(0.0);
    let edge_washout = if !ctx.block {
        mp.edge_washout.max(0.0)
    } else {
        0.0
    };
    let decay_px = (12.0 * ctx.ppmm).min(0.25 * w.min(h) as f32).max(2.0);
    let inv_decay = 1.0 / decay_px;
    let density = mp.density.clamp(0.1, 2.5);
    let inv_h = 1.0 / (h.max(1) as f32);

    paper_lin
        .data
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            let row_off = y * w;
            let y_frac = y as f32 * inv_h;
            let dy_edge = y.min(h - 1 - y) as f32;

            for (x, &bx) in band_x.iter().enumerate() {
                let idx = row_off + x;
                let c_core = core.data[idx];
                let c_halo = halo.data[idx];
                if c_core <= 1e-5 && c_halo <= 1e-5 {
                    continue;
                }

                let wick_n = match (&wick_coarse, &wick_fine) {
                    (Some(wc), Some(wf)) => {
                        (0.60 * wc.data[idx] + 0.40 * wf.data[idx]).clamp(-1.8, 1.8)
                    }
                    _ => 0.0,
                };
                // Bias anisotropic fiber wicking toward capillary edge/halo zones so large
                // solid fills stay softly mottled rather than heavily striated.
                let edge_zone = (c_halo - 0.85 * c_core).max(0.0);
                let wick_weight = (edge_zone + 0.06 * c_core).min(c_halo);
                let cov = (0.72 * c_core
                    + 0.34 * c_halo
                    + 0.34 * wick_weight * wick_amt * 0.65 * wick_n)
                    .clamp(0.0, 1.0);
                if cov <= 1e-5 {
                    continue;
                }

                // Spirit-drum moisture / fade modulation
                let f2 = fade_2d.data[idx];
                let fade_field = (0.50 + 0.30 * f2 + 0.14 * bx + 0.12 * (y_frac - 0.5))
                    .clamp(0.0, 1.25);
                let spirit_mult = (1.0 - spirit_fade * (0.45 + 0.55 * fade_field)).clamp(0.25, 1.15);

                // Margin edge washout
                let wash_mult = if edge_washout > 1e-4 {
                    let dx_edge = x.min(w - 1 - x) as f32;
                    let dist = dx_edge.min(dy_edge);
                    let edge_f = (-dist * inv_decay).exp();
                    let mod_edge = (edge_f * (1.0 + 0.25 * f2)).clamp(0.0, 1.0);
                    (1.0 - edge_washout * 0.65 * mod_edge).clamp(0.25, 1.0)
                } else {
                    1.0
                };

                let transfer = spirit_mult * wash_mult;
                // Spirit fade lowers dye concentration (optical density) in the alcohol while
                // keeping wet capillary coverage mostly continuous, preserving vivid aniline hue.
                let eff_cov = (cov * (0.82 + 0.18 * transfer).clamp(0.35, 1.0)).clamp(0.0, 1.0);
                let eff_dens = (density * transfer).clamp(0.12, 2.5);

                // Subtle indigo-violet sheen in dense cores vs brighter lavender bleeding halos
                let heavy = ((eff_cov * transfer - 0.42) / 0.58).clamp(0.0, 1.0);
                let light = ((0.38 - eff_cov) / 0.38).clamp(0.0, 1.0);

                let p = x * 3;
                for ch in 0..3 {
                    let t_hi = t_base[ch] + (t_deep[ch] - t_base[ch]) * (0.42 * heavy);
                    let t_eff = t_hi + (t_halo[ch] - t_hi) * (0.35 * light);
                    let tm = t_eff.clamp(1e-3, 1.0).powf(eff_dens);
                    out_row[p + ch] = (out_row[p + ch] * (1.0 - eff_cov * (1.0 - tm))).clamp(0.0, 1.0);
                }
            }
        });

    notes.push(format!(
        "mimeograph: bleed={:.0}um, fade={:.2}",
        mp.bleed_um, mp.spirit_fade
    ));
    paper_lin
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::img::luminance_rgb;
    use crate::model::{PageArtwork, PressParams};

    fn make_black_square_artwork(w: usize, h: usize) -> PageArtwork {
        let mut img = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in (h / 4)..(3 * h / 4) {
            for x in (w / 4)..(3 * w / 4) {
                img.set(x, y, [0.0, 0.0, 0.0]);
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
            name: "mimeo_sq".to_string(),
        }
    }

    #[test]
    fn test_mimeograph_determinism_violet_hue_and_bleed() {
        let (w, h) = (128, 128);
        let art = make_black_square_artwork(w, h);
        let mut params = PressParams::default();
        params.mimeograph.enabled = true;
        params.mimeograph.dye_color = [0.40, 0.16, 0.68];
        params.mimeograph.bleed_um = 140.0;

        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 1968,
            block: false,
        };
        let paper = RgbImg::filled(w, h, [0.88, 0.85, 0.78]);

        let out1 = render(paper.clone(), &ctx, &mut Vec::new());
        let out2 = render(paper, &ctx, &mut Vec::new());
        assert_eq!(out1.data, out2.data);
        assert!(out1.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        // Center of black patch must be unmistakably purple/violet (B > G and R > G)
        let center = out1.get(w / 2, h / 2);
        assert!(
            center[2] > center[1] * 2.5 && center[0] > center[1] * 1.5,
            "expected violet hue (B > G and R > G) on mimeo patch, got {center:?}"
        );

        // Capillary bleed expands dye slightly outside crisp square edge (x = 31, just left of x = 32)
        let near_edge = out1.get(w / 4 - 2, h / 2);
        let far_paper = out1.get(4, h / 2);
        assert!(
            luminance_rgb(near_edge) < luminance_rgb(far_paper) - 0.03,
            "expected capillary bleed outside square edge ({near_edge:?}) to be darker than far paper ({far_paper:?})"
        );
    }
}
