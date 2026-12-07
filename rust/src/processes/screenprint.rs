//! Opaque Silkscreen / Serigraph poster printing engine.
//!
//! Features:
//! - Flat posterized CIE Lab spot-color separation with paper threshold & chroma guard
//!   (so warm opaque cream ink is preserved cleanly while white/near-white stays bare stock).
//! - Underbase hole-filling & morphological trapping of darker layers beneath lighter overprints
//!   so opaque light ink prints physically ON TOP of dark floods with zero registration gaps.
//! - Woven silkscreen mesh-edge micro-serration (`mesh_lpi`, `mesh_roughness`).
//! - Per-layer hand-pulled screen misregistration (`misregistration_um`).
//! - Anisotropic squeegee pull streaking (`squeegee_streak`, `squeegee_angle_deg`) and subtle
//!   paper-tooth micro-pinholes.
//! - Opaque plastisol/acrylic overprint compositing in linear RGB (NOT subtractive multiply!)
//!   plus subtle raised-ink perimeter bevel (`ink_thickness`).

use rayon::prelude::*;

use crate::img::{
    binary_fill_holes, gaussian_filter_gray, luminance_rgb, max_filter_gray, rgb_to_lab, rng_for,
    sample_bilinear_gray, shift_gray, smooth_noise, srgb_to_linear_rgb, BorderMode, GrayImg,
    RgbImg,
};
use crate::model::ScreenLayer;
use crate::processes::{composite_artwork_rgb, ProcessCtx};

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn weighted_lab_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = 1.1 * (a[0] - b[0]);
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    (dl * dl + da * da + db * db).sqrt()
}

/// Separate sRGB artwork into flat posterized spot-color layer masks using CIE Lab distance.
pub(crate) fn separate_spot_layers(
    src: &RgbImg,
    layers: &[ScreenLayer],
    paper_threshold: f32,
) -> Vec<GrayImg> {
    let (w, h) = (src.w, src.h);
    let n_layers = layers.len();
    let n_pix = w * h;

    let layer_labs: Vec<[f64; 3]> = layers
        .iter()
        .map(|l| rgb_to_lab([l.color[0] as f64, l.color[1] as f64, l.color[2] as f64]))
        .collect();
    let white_lab = rgb_to_lab([1.0, 1.0, 1.0]);
    let paper_idx = n_layers; // sentinel candidate index representing bare paper

    // Parallel row-wise separation for lock-free writes
    let row_masks: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row_out = vec![0.0f32; w * n_layers];
            let src_row = &src.data[y * w * 3..(y + 1) * w * 3];

            for x in 0..w {
                let p = x * 3;
                let r = src_row[p].clamp(0.0, 1.0);
                let g = src_row[p + 1].clamp(0.0, 1.0);
                let b = src_row[p + 2].clamp(0.0, 1.0);

                let lum = luminance_rgb([r, g, b]);
                let chroma = r.max(g).max(b) - r.min(g).min(b);

                // Unprinted stock guard: bright low-chroma pixels stay bare paper,
                // while bright warm/saturated spot inks (e.g. opaque cream) are kept.
                if lum >= paper_threshold && chroma < 0.14 {
                    continue;
                }

                let px_lab = rgb_to_lab([r as f64, g as f64, b as f64]);

                let mut best_idx = 0usize;
                let mut best_d = f64::INFINITY;
                let mut second_idx = paper_idx;
                let mut second_d = f64::INFINITY;

                for (j, &llab) in layer_labs.iter().enumerate() {
                    let d = weighted_lab_dist(px_lab, llab);
                    if d < best_d {
                        second_d = best_d;
                        second_idx = best_idx;
                        best_d = d;
                        best_idx = j;
                    } else if d < second_d {
                        second_d = d;
                        second_idx = j;
                    }
                }

                // Allow near-white low-chroma fringe pixels to compete cleanly with bare paper
                if chroma < 0.20 && lum > (paper_threshold - 0.14) {
                    let d_white = weighted_lab_dist(px_lab, white_lab) + 8.0;
                    if d_white < best_d {
                        second_d = best_d;
                        second_idx = best_idx;
                        best_d = d_white;
                        best_idx = paper_idx;
                    } else if d_white < second_d {
                        second_d = d_white;
                        second_idx = paper_idx;
                    }
                }

                if n_layers == 1 && second_d.is_infinite() {
                    if best_idx < n_layers {
                        row_out[best_idx * w + x] = 1.0;
                    }
                    continue;
                }

                let lab_of = |idx: usize| -> [f64; 3] {
                    if idx < n_layers {
                        layer_labs[idx]
                    } else {
                        white_lab
                    }
                };
                let best_lab = lab_of(best_idx);
                let second_lab = lab_of(second_idx);
                let d_pair = weighted_lab_dist(best_lab, second_lab).max(1e-6);
                let d_sum_raw =
                    weighted_lab_dist(px_lab, best_lab) + weighted_lab_dist(px_lab, second_lab);

                let gap = (second_d - best_d).max(0.0);
                let (w_best, w_second) = if d_sum_raw > d_pair * 1.12 {
                    // Out-of-palette hue far from the Lab segment between the top two inks:
                    // snap cleanly to the nearest spot ink so flat fills stay solid.
                    (1.0_f32, 0.0_f32)
                } else {
                    let tau = 2.0_f64;
                    let wb = (1.0 / (1.0 + (-gap / tau).exp())) as f32;
                    let ws = 1.0 - wb;
                    if wb >= 0.95 {
                        (1.0_f32, 0.0_f32)
                    } else {
                        (wb, ws)
                    }
                };

                if best_idx < n_layers {
                    row_out[best_idx * w + x] = w_best;
                }
                if second_idx < n_layers && w_second > 0.05 && gap < 8.0 {
                    row_out[second_idx * w + x] = w_second;
                }
            }

            row_out
        })
        .collect();

    let mut masks: Vec<Vec<f32>> = (0..n_layers).map(|_| vec![0.0f32; n_pix]).collect();
    for (y, row_out) in row_masks.into_iter().enumerate() {
        for j in 0..n_layers {
            masks[j][y * w..(y + 1) * w].copy_from_slice(&row_out[j * w..(j + 1) * w]);
        }
    }

    masks
        .into_iter()
        .map(|data| GrayImg { w, h, data })
        .collect()
}

/// Flood-fill and morphologically trap darker underbase layers underneath lighter overprint
/// layers printed after them (`j > i`), preventing white registration gaps when lighter opaque
/// screens shift slightly on top of a dark flood.
pub(crate) fn apply_underbase_trapping(masks: &mut [GrayImg], layers: &[ScreenLayer], ppmm: f32) {
    let n_layers = masks.len();
    if n_layers < 2 {
        return;
    }
    let (w, h) = (masks[0].w, masks[0].h);
    let n_pix = w * h;
    if n_pix == 0 {
        return;
    }

    let layer_lums: Vec<f32> = layers.iter().map(|l| luminance_rgb(l.color)).collect();
    let trap_r = (0.35 * ppmm).round().clamp(2.0, 6.0) as usize;
    let kernel_size = 2 * trap_r + 1;

    // Snapshot original masks so trapping of earlier layers only looks at original lighter motifs
    let orig_masks: Vec<GrayImg> = masks.to_vec();

    for i in 0..(n_layers - 1) {
        let darker_lum = layer_lums[i];
        let lighter_indices: Vec<usize> = ((i + 1)..n_layers)
            .filter(|&j| layer_lums[j] > darker_lum + 0.08)
            .collect();
        if lighter_indices.is_empty() || !orig_masks[i].any_nonzero() {
            continue;
        }

        // Combined coverage of all later lighter layers
        let lighter_cov: Vec<f32> = (0..n_pix)
            .into_par_iter()
            .map(|idx| {
                let mut m = 0.0f32;
                for &j in &lighter_indices {
                    let v = orig_masks[j].data[idx];
                    if v > m {
                        m = v;
                    }
                }
                m
            })
            .collect();

        // 1. Interior hole fill: if a lighter motif sits completely enclosed inside darker layer i,
        //    flood darker layer i solid underneath it!
        let dark_bool: Vec<bool> = orig_masks[i].data.par_iter().map(|&v| v > 0.35).collect();
        let filled = binary_fill_holes(&dark_bool, w, h);

        // 2. Boundary morphological trap: dilate darker layer i by ~3-5px into adjacent lighter motifs
        let dilated = max_filter_gray(&orig_masks[i], kernel_size);

        masks[i]
            .data
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, dst)| {
                let lc = lighter_cov[idx];
                if lc <= 0.01 {
                    return;
                }
                let mut val = *dst;
                if filled[idx] && !dark_bool[idx] {
                    val = val.max(lc);
                }
                if lc > 0.75 {
                    let d = dilated.data[idx];
                    if d > 0.5 {
                        val = val.max(d * lc);
                    }
                }
                *dst = val.clamp(0.0, 1.0);
            });
    }
}

/// Perturb stencil mask edges against a woven silkscreen mesh grid (`mesh_lpi`, `mesh_roughness`)
/// to create authentic diagonal/curved micro-serration while keeping solid interiors crisp.
pub(crate) fn apply_mesh_edge_tooth(
    mask: &GrayImg,
    mesh_lpi: f32,
    mesh_roughness: f32,
    dpi: f32,
    layer_idx: usize,
    seed: i64,
) -> GrayImg {
    if mesh_roughness <= 0.0 || mesh_lpi <= 0.0 || !mask.any_nonzero() {
        return mask.clone();
    }

    let (w, h) = (mask.w, mask.h);
    let blurred = gaussian_filter_gray(mask, 0.6, 0.6, BorderMode::Reflect);
    let period = (dpi / mesh_lpi.max(10.0)).max(1.5);
    let angle = (7.5_f32 + (layer_idx as f32) * 3.0).to_radians();
    let ct = angle.cos() / period;
    let st = angle.sin() / period;
    let rough = mesh_roughness.clamp(0.0, 1.0);

    let mut rng = rng_for(seed, &format!("screen_mesh_{layer_idx}"));
    let edge_noise = smooth_noise(h, w, (period * 0.45).max(0.65), (1.0, 1.0), &mut rng);

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f32;
            let row_off = y * w;
            for (x, slot) in row.iter_mut().enumerate() {
                let idx = row_off + x;
                let mb = blurred.data[idx];
                if mb <= 0.03 {
                    *slot = 0.0;
                    continue;
                }
                if mb >= 0.97 {
                    *slot = 1.0;
                    continue;
                }
                let xf = x as f32;
                let u = xf * ct - yf * st;
                let v = xf * st + yf * ct;
                let mesh =
                    0.5 * ((std::f32::consts::TAU * u).cos() + (std::f32::consts::TAU * v).cos());
                let pert = mb + rough * 0.42 * mesh + rough * 0.11 * edge_noise.data[idx];
                *slot = smoothstep(0.36, 0.64, pert);
            }
        });

    GrayImg { w, h, data: out }
}

/// Generate directional squeegee pull streak noise stretched ~12:1 along `angle_deg`.
pub(crate) fn squeegee_streak_field(
    h: usize,
    w: usize,
    angle_deg: f32,
    ppmm: f32,
    layer_idx: usize,
    seed: i64,
) -> GrayImg {
    let mut rng = rng_for(seed, &format!("screen_squeegee_{layer_idx}"));
    let sigma = (0.32 * ppmm).max(0.8);
    let norm_ang = angle_deg.rem_euclid(180.0);

    // Fast path for standard vertical (90 deg) or horizontal (0/180 deg) squeegee pulls
    if (norm_ang - 90.0).abs() <= 12.0 {
        return smooth_noise(h, w, sigma, (12.0, 1.0), &mut rng);
    }
    if norm_ang <= 12.0 || (180.0 - norm_ang) <= 12.0 {
        return smooth_noise(h, w, sigma, (1.0, 12.0), &mut rng);
    }

    // General oblique pull angle: generate an anisotropic field and sample rotated
    let side = w.max(h);
    let base = smooth_noise(side, side, sigma, (1.0, 12.0), &mut rng);
    let rad = norm_ang.to_radians();
    let ca = rad.cos();
    let sa = rad.sin();
    let cx = (w as f32) * 0.5;
    let cy = (h as f32) * 0.5;
    let sc = (side as f32) * 0.5;

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let dy = y as f32 - cy;
            for (x, slot) in row.iter_mut().enumerate() {
                let dx = x as f32 - cx;
                let rx = dx * ca + dy * sa + sc;
                let ry = -dx * sa + dy * ca + sc;
                *slot = sample_bilinear_gray(&base, ry, rx, BorderMode::Wrap);
            }
        });
    GrayImg { w, h, data: out }
}

/// Render opaque silkscreen / serigraph print onto linear-RGB `paper_lin`.
pub fn render(mut paper_lin: RgbImg, ctx: &ProcessCtx<'_>, notes: &mut Vec<String>) -> RgbImg {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 {
        return paper_lin;
    }

    let sp = &ctx.params.screenprint;
    if sp.layers.is_empty() {
        return paper_lin;
    }

    let src = composite_artwork_rgb(ctx.artwork, w, h, ctx.scale);

    // 1. Flat posterized CIE Lab spot-color separation
    let mut masks = separate_spot_layers(&src, &sp.layers, sp.paper_threshold);

    // 2. Underbase hole-filling & morphological trapping of darker layers beneath lighter ones
    apply_underbase_trapping(&mut masks, &sp.layers, ctx.ppmm);

    let streak_amt = sp.squeegee_streak.clamp(0.0, 1.0);
    let thickness = sp.ink_thickness.clamp(0.0, 1.0);
    let lx = -std::f32::consts::FRAC_1_SQRT_2;
    let ly = -std::f32::consts::FRAC_1_SQRT_2;

    // 3. Per-layer mesh serration, misregistration, squeegee streaking & opaque overprint
    for (j, layer) in sp.layers.iter().enumerate() {
        let mut mask = apply_mesh_edge_tooth(
            &masks[j],
            sp.mesh_lpi,
            sp.mesh_roughness,
            ctx.dpi,
            j,
            ctx.seed,
        );

        let dx = layer.misregistration_um[0] / 1000.0 * ctx.ppmm;
        let dy = layer.misregistration_um[1] / 1000.0 * ctx.ppmm;
        if dx.abs() >= 1e-3 || dy.abs() >= 1e-3 {
            mask = shift_gray(&mask, dx, dy, BorderMode::Constant(0.0));
        }

        if !mask.any_nonzero() {
            continue;
        }

        let streak = if streak_amt > 0.0 {
            Some(squeegee_streak_field(
                h,
                w,
                sp.squeegee_angle_deg,
                ctx.ppmm,
                j,
                ctx.seed,
            ))
        } else {
            None
        };

        let mut trng = rng_for(ctx.seed, &format!("screen_tooth_{j}"));
        let tooth = smooth_noise(h, w, (0.12 * ctx.ppmm).max(0.55), (1.0, 1.0), &mut trng);

        let ink_lin = srgb_to_linear_rgb(layer.color);
        let opacity = layer.opacity.clamp(0.0, 1.0);

        paper_lin
            .data
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, out_row)| {
                let row_off = y * w;
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);

                for x in 0..w {
                    let idx = row_off + x;
                    let m = mask.data[idx].clamp(0.0, 1.0);

                    // Raised-ink directional edge bevel
                    let bevel = if thickness > 0.0 {
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(w - 1);
                        let gx = mask.data[y * w + xp] - mask.data[y * w + xm];
                        let gy = mask.data[yp * w + x] - mask.data[ym * w + x];
                        (gx * lx + gy * ly).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };

                    if m <= 1e-4 && bevel.abs() <= 0.04 {
                        continue;
                    }

                    let p = x * 3;
                    if m > 1e-4 {
                        let st = streak.as_ref().map(|s| s.data[idx]).unwrap_or(0.0);
                        let tt = tooth.data[idx];

                        let ink_mod = (1.0 + streak_amt * 0.065 * st + 0.025 * tt).clamp(0.84, 1.16);
                        // Subtle kraft-paper pinholes only where squeegee pressure is lowest
                        let pinhole = if streak_amt > 0.0 && st < -0.55 && tt < -0.75 {
                            ((-0.55 - st) * (-0.75 - tt) * streak_amt * 0.20).clamp(0.0, 0.30)
                        } else {
                            0.0
                        };
                        let squeegee_cov =
                            (1.0 - pinhole + streak_amt * 0.025 * st).clamp(0.70, 1.0);
                        let alpha_eff = (m * opacity * squeegee_cov).clamp(0.0, 1.0);
                        let inv_a = 1.0 - alpha_eff;

                        for ch in 0..3 {
                            let ink_c = (ink_lin[ch] * ink_mod).clamp(0.0, 1.0);
                            out_row[p + ch] =
                                (out_row[p + ch] * inv_a + ink_c * alpha_eff).clamp(0.0, 1.0);
                        }
                    }

                    if thickness > 0.0 && bevel.abs() > 0.04 {
                        // Highlight on lit ink lip, subtle drop shadow on opposite edge
                        let rim = if m > 0.15 {
                            thickness * 0.08 * bevel
                        } else if bevel < 0.0 {
                            thickness * 0.05 * bevel
                        } else {
                            0.0
                        };
                        if rim != 0.0 {
                            for ch in 0..3 {
                                let base = out_row[p + ch];
                                let delta = if rim > 0.0 {
                                    rim * (0.35 + 0.65 * (1.0 - base))
                                } else {
                                    rim * (0.35 + 0.65 * base)
                                };
                                out_row[p + ch] = (base + delta).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            });
    }

    notes.push(format!(
        "screenprint: {} opaque layers ({:.0} LPI mesh)",
        sp.layers.len(),
        sp.mesh_lpi
    ));
    paper_lin
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::img::linear_to_srgb_rgb;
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

    fn poster_params() -> PressParams {
        let mut p = PressParams::default();
        p.screenprint.enabled = true;
        p.screenprint.layers = vec![
            ScreenLayer {
                name: "deep-navy".to_string(),
                color: [0.08, 0.11, 0.19],
                opacity: 0.96,
                misregistration_um: [0.0, 0.0],
            },
            ScreenLayer {
                name: "vermilion".to_string(),
                color: [0.85, 0.21, 0.13],
                opacity: 0.94,
                misregistration_um: [180.0, -140.0],
            },
            ScreenLayer {
                name: "opaque-cream".to_string(),
                color: [0.96, 0.88, 0.60],
                opacity: 0.95,
                misregistration_um: [-150.0, 170.0],
            },
        ];
        p
    }

    #[test]
    fn test_screenprint_determinism() {
        let (w, h) = (64, 64);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in 6..58 {
            for x in 6..58 {
                src.set(x, y, [0.08, 0.11, 0.19]);
            }
        }
        for y in 18..46 {
            for x in 18..46 {
                src.set(x, y, [0.96, 0.88, 0.60]);
            }
        }
        let art = make_artwork(src);
        let params = poster_params();
        let paper = RgbImg::filled(w, h, [0.70, 0.56, 0.37]); // kraft paper in linear RGB
        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 77,
            block: false,
        };
        let mut n1 = Vec::new();
        let mut n2 = Vec::new();
        let out1 = render(paper.clone(), &ctx, &mut n1);
        let out2 = render(paper, &ctx, &mut n2);
        assert_eq!(out1.data, out2.data);
    }

    #[test]
    fn test_screenprint_opaque_cream_over_dark_navy() {
        // Opaque cream [0.96, 0.88, 0.60] (opacity 0.95) printed OVER dark navy [0.08, 0.11, 0.19]
        // must render bright (lum > 0.65), proving opaque coverage rather than subtractive multiply!
        let (w, h) = (80, 80);
        let mut src = RgbImg::filled(w, h, [0.08, 0.11, 0.19]); // solid deep navy background
        for y in 20..60 {
            for x in 20..60 {
                src.set(x, y, [0.96, 0.88, 0.60]); // opaque cream motif inside navy
            }
        }
        let art = make_artwork(src);
        let params = poster_params();
        let paper = RgbImg::filled(w, h, [0.68, 0.54, 0.35]); // kraft linear RGB
        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 11,
            block: false,
        };
        let mut notes = Vec::new();
        let out = render(paper, &ctx, &mut notes);

        // Verify dark navy exterior is dark
        let navy_lin = out.get(8, 8);
        let navy_lum = luminance_rgb(navy_lin);
        assert!(
            navy_lum < 0.08,
            "navy exterior should be dark, got lum={navy_lum}, rgb={navy_lin:?}"
        );

        // Verify cream interior printed OVER navy is bright (both linear and sRGB lum > 0.65)
        let mut lin_sum = 0.0f32;
        let mut srgb_sum = 0.0f32;
        let mut cnt = 0.0f32;
        for y in 28..52 {
            for x in 28..52 {
                let px_lin = out.get(x, y);
                lin_sum += luminance_rgb(px_lin);
                srgb_sum += luminance_rgb(linear_to_srgb_rgb(px_lin));
                cnt += 1.0;
            }
        }
        let cream_lum_lin = lin_sum / cnt;
        let cream_lum_srgb = srgb_sum / cnt;
        assert!(
            cream_lum_lin > 0.65 && cream_lum_srgb > 0.80,
            "opaque cream over dark navy must be bright: lin_lum={cream_lum_lin}, srgb_lum={cream_lum_srgb}"
        );

        // Also verify underbase trapping prevented any bare-paper kraft gap where cream shifted
        // Cream shifted by [-150, +170] um (~[-1.8, +2.0] px), so x=59, y=35 was vacated by cream
        // and MUST still be covered by dark navy (NOT bright kraft paper lum ~0.55)!
        let vacated = out.get(59, 35);
        assert!(
            luminance_rgb(vacated) < 0.12,
            "trapped navy underbase should prevent bare-paper gap at shifted edge, got {vacated:?}"
        );
    }

    #[test]
    fn test_screenprint_white_stays_bare_paper() {
        let (w, h) = (32, 32);
        let art = make_artwork(RgbImg::filled(w, h, [1.0, 1.0, 1.0]));
        let params = poster_params();
        let paper = RgbImg::filled(w, h, [0.70, 0.56, 0.37]);
        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 5,
            block: false,
        };
        let mut notes = Vec::new();
        let out = render(paper.clone(), &ctx, &mut notes);
        assert_eq!(out.data, paper.data);
    }

    #[test]
    fn test_screenprint_out_of_palette_flat_fill_no_partial_split_or_dotted_halo() {
        let (w, h) = (64, 64);
        // Flat out-of-palette cyan fill with a dark hairline across the middle
        let mut src = RgbImg::filled(w, h, [0.0, 0.72, 0.85]);
        for x in 0..w {
            src.set(x, h / 2, [0.02, 0.02, 0.04]);
        }
        let params = poster_params();
        let masks = separate_spot_layers(&src, &params.screenprint.layers, params.screenprint.paper_threshold);

        // Flat cyan pixels away from the hairline must snap cleanly to a single solid layer
        // (no partial 65/35 split between opaque-cream and deep-navy).
        let navy_cyan = masks[0].get(16, 16);
        let cream_cyan = masks[2].get(16, 16);
        assert!(
            (navy_cyan == 0.0 && cream_cyan == 1.0) || (navy_cyan == 1.0 && cream_cyan == 0.0),
            "out-of-palette cyan should posterize cleanly to one layer, got navy={navy_cyan}, cream={cream_cyan}"
        );

        // Partial lighter coverage (lc <= 0.75) must NOT receive morphological dark trapping dilation
        let mut test_masks = vec![
            GrayImg::zeros(w, h),
            GrayImg::zeros(w, h),
            GrayImg::filled(w, h, 0.5),
        ];
        for y in 28..36 {
            for x in 28..36 {
                test_masks[0].set(x, y, 1.0);
                test_masks[2].set(x, y, 0.0);
            }
        }
        apply_underbase_trapping(&mut test_masks, &params.screenprint.layers, 300.0 / 25.4);
        assert_eq!(
            test_masks[0].get(26, 32),
            0.0,
            "morphological dilation must not extend under partial lighter coverage (lc=0.5 <= 0.75)"
        );
    }
}
