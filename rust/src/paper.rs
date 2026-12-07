//! Stage 1 (Paper): procedural sheet formation, octave DoG bands, fibres, inclusions,
//! exemplar texture-bank quilting, ageing, foxing, show-through, edge wear, and creases.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{bail, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::img::{
    binary_dilation_iter, binary_erosion_iter, component_bboxes, connected_components,
    draw_ellipse_fill, draw_polygon_fill, draw_polyline_aliased_max, draw_polyline_max,
    gaussian_filter_gray, gaussian_filter_rgb, l1_distance_inside, load_npz_bank, luminance_rgb,
    median_f32_mut, median_filter_gray, rand_normal, rand_poisson, resize_bilinear_gray,
    resize_rgb_lanczos, rng_for, smooth_noise, srgb_to_linear_rgb, uniform_filter_gray,
    BorderMode, GrayImg, RgbImg, TextureBank,
};
use crate::model::{resolve_bank_path, PaperParams};

/// sRGB of strongly aged paper.
pub const AGED: [f32; 3] = [0.80, 0.66, 0.44];
/// sRGB of foxing.
pub const FOX: [f32; 3] = [0.62, 0.42, 0.26];
/// Reference octave DoG sigmas in pixels.
pub const OCTAVE_SIGMA_PX: [f32; 7] = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];

static BANK_CACHE: OnceLock<Mutex<HashMap<String, Arc<TextureBank>>>> = OnceLock::new();

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InclusionsResult {
    pub area_cm2: f64,
    pub noise: f64,
    pub dark_per_cm2: f64,
    pub light_per_cm2: f64,
    pub dark_contrast: Option<f64>,
    pub dark_size_mm: Option<f64>,
    pub long_per_cm2: Option<f64>,
}

// ============================================================================
// Octave DoG Bands & Inclusion Measurement
// ============================================================================

/// Difference-of-Gaussians band at scale `s` px.
pub fn dog(a: &GrayImg, s: f32) -> GrayImg {
    if a.w == 0 || a.h == 0 {
        return a.clone();
    }
    let g2 = gaussian_filter_gray(a, 2.0 * s, 2.0 * s, BorderMode::Reflect);
    if s >= 0.35 {
        let g1 = gaussian_filter_gray(a, s, s, BorderMode::Reflect);
        let data: Vec<f32> = g1
            .data
            .par_iter()
            .zip(g2.data.par_iter())
            .map(|(&x, &y)| x - y)
            .collect();
        GrayImg {
            w: a.w,
            h: a.h,
            data,
        }
    } else {
        let data: Vec<f32> = a
            .data
            .par_iter()
            .zip(g2.data.par_iter())
            .map(|(&x, &y)| x - y)
            .collect();
        GrayImg {
            w: a.w,
            h: a.h,
            data,
        }
    }
}

/// Std of each DoG band of `rel` (lightness / paper - 1) over pixels whose whole band support is bare.
pub fn measure_bands(
    rel: &GrayImg,
    bare: &[bool],
    sigmas_px: &[f32],
    min_px: usize,
) -> Vec<Option<f64>> {
    let w = rel.w;
    let h = rel.h;
    assert_eq!(bare.len(), w * h, "measure_bands: bare mask length mismatch");
    if w == 0 || h == 0 {
        return vec![None; sigmas_px.len()];
    }

    // Fill ink holes with local paper mean so filters near excluded ink do not ring.
    let r_masked = GrayImg {
        w,
        h,
        data: rel
            .data
            .par_iter()
            .zip(bare.par_iter())
            .map(|(&v, &b)| if b { v } else { 0.0 })
            .collect(),
    };
    let bare_f = GrayImg {
        w,
        h,
        data: bare
            .par_iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect(),
    };
    let wf = gaussian_filter_gray(&bare_f, 3.0, 3.0, BorderMode::Reflect);
    let rf = gaussian_filter_gray(&r_masked, 3.0, 3.0, BorderMode::Reflect);
    let r = GrayImg {
        w,
        h,
        data: (0..(w * h))
            .into_par_iter()
            .map(|i| {
                if bare[i] {
                    rel.data[i]
                } else {
                    rf.data[i] / wf.data[i].max(1e-3)
                }
            })
            .collect(),
    };

    let dist = l1_distance_inside(bare, w, h);
    let thrs: Vec<u32> = sigmas_px
        .iter()
        .map(|&s| {
            let rad = ((2.5 * 2.0 * s).ceil() as isize).max(0) as usize + 1;
            if rad > 1 {
                rad.min(200) as u32
            } else {
                0
            }
        })
        .collect();
    let counts: Vec<usize> = thrs
        .iter()
        .map(|&thr| dist.par_iter().filter(|&&d| d > thr).count())
        .collect();

    let mut out = vec![None; sigmas_px.len()];
    let Some(last_valid) = counts.iter().rposition(|&c| c >= min_px) else {
        return out;
    };

    // Semigroup cascade: reuse G(2*s) from octave k as G(s) for octave k+1, and compute
    // G(2*s) = G(sqrt(3)*s) * G(s) for s >= 0.8 (where discrete Gaussian variance matches
    // continuous s^2 to < 1e-4). At s < 0.8 (e.g. s = 0.5), blur directly from `r` (tiny
    // radius) so discrete sampling variance stays exact, then cascade from G(2*s).
    let sqrt3 = 3.0_f32.sqrt();
    let mut cached: Option<(f32, GrayImg)> = None;

    for idx in 0..=last_valid {
        let count = counts[idx];
        if count < min_px {
            continue;
        }
        let s = sigmas_px[idx];
        let thr = thrs[idx];

        let (g1_owned, g2) = if s < 0.35 {
            let g2 = gaussian_filter_gray(&r, 2.0 * s, 2.0 * s, BorderMode::Reflect);
            (None, g2)
        } else {
            let g1 = match cached.take() {
                Some((cs, img)) if (cs - s).abs() <= 1e-5 * s.max(1.0) => img,
                Some((cs, img)) if cs >= 0.8 && cs < s => {
                    let ds = (s * s - cs * cs).sqrt();
                    gaussian_filter_gray(&img, ds, ds, BorderMode::Reflect)
                }
                _ => gaussian_filter_gray(&r, s, s, BorderMode::Reflect),
            };
            let g2 = if s >= 0.8 {
                let ds = s * sqrt3;
                gaussian_filter_gray(&g1, ds, ds, BorderMode::Reflect)
            } else {
                gaussian_filter_gray(&r, 2.0 * s, 2.0 * s, BorderMode::Reflect)
            };
            (Some(g1), g2)
        };

        let g1_data: &[f32] = match &g1_owned {
            Some(g1) => &g1.data,
            None => &r.data,
        };

        let (sum, sum2): (f64, f64) = g1_data
            .par_iter()
            .zip(g2.data.par_iter())
            .zip(dist.par_iter())
            .fold(
                || (0.0_f64, 0.0_f64),
                |(acc0, acc1), ((&x, &y), &d)| {
                    if d > thr {
                        let vf = (x - y) as f64;
                        (acc0 + vf, acc1 + vf * vf)
                    } else {
                        (acc0, acc1)
                    }
                },
            )
            .reduce(|| (0.0, 0.0), |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1));
        let mean = sum / count as f64;
        let var = (sum2 / count as f64 - mean * mean).max(0.0);
        out[idx] = Some(var.sqrt());

        cached = Some((2.0 * s, g2));
    }
    out
}

/// Reflect index matching `numpy.pad(..., mode="reflect")` (does not repeat the edge pixel).
#[inline]
fn numpy_reflect_idx(i: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if i < len {
        return i;
    }
    let period = 2 * (len - 1);
    let m = i % period;
    if m < len {
        m
    } else {
        period - m
    }
}

/// Sum of independent band-limited noises scaled so each DoG band reads `amps[i]`.
fn synth_bands(
    h: usize,
    w: usize,
    ppmm: f32,
    sigma_mm: &[f32],
    amps: &[f32],
    rng: &mut impl Rng,
) -> GrayImg {
    if h == 0 || w == 0 {
        return GrayImg::zeros(w, h);
    }

    // Pre-draw per-band seeds sequentially for 100% deterministic RNG consumption.
    let mut specs: Vec<(f32, f32, i64)> = Vec::new();
    for (&smm, &a) in sigma_mm.iter().zip(amps.iter()) {
        if a == 0.0 {
            continue;
        }
        let s = smm * ppmm;
        if s < 0.25 {
            continue;
        }
        let sub_seed = rng.gen_range(0..(1i64 << 31));
        specs.push((s, a, sub_seed));
    }

    if specs.is_empty() {
        return GrayImg::zeros(w, h);
    }

    let bands: Vec<(GrayImg, f32)> = specs
        .into_par_iter()
        .map(|(s, a, sub_seed)| {
            let att = (s / 0.5).min(1.0);
            let mut sub = rng_for(sub_seed, "band");
            let base_seed: u64 = sub.gen();
            let f = ((s / 2.5) as isize).max(1) as usize;
            let hs = h.div_ceil(f) + 2;
            let ws = w.div_ceil(f) + 2;

            let mut n = GrayImg::zeros(ws, hs);
            n.data
                .par_chunks_exact_mut(ws)
                .enumerate()
                .for_each(|(y, row)| {
                    let mut row_rng = ChaCha8Rng::seed_from_u64(base_seed);
                    row_rng.set_stream(y as u64);
                    for v in row.iter_mut() {
                        *v = rand_normal(&mut row_rng);
                    }
                });

            let bnd_small = dog(&n, (s / f as f32).max(0.35));

            // Directly resample + apply machine-direction 1.6x stretch + sharpening power in one pass.
            let bnd = if s >= 1.5 {
                let target_core = ((w as f32 / 1.6) as usize).max(8);
                let core_w = target_core.min(w);
                let stretched_w = target_core * 16 / 10 + 2;
                let scale_stretch = core_w as f32 / stretched_w as f32;
                let max_core = (core_w - 1) as f32;

                if f == 1 {
                    let x_map: Vec<(usize, usize, f32)> = (0..w)
                        .map(|x| {
                            let xr = if x < stretched_w {
                                x
                            } else {
                                numpy_reflect_idx(x, stretched_w)
                            };
                            let sx = ((xr as f32 + 0.5) * scale_stretch - 0.5).clamp(0.0, max_core);
                            let x0 = sx.floor() as usize;
                            let x1 = (x0 + 1).min(core_w - 1);
                            (x0, x1, sx - x0 as f32)
                        })
                        .collect();
                    let mut shaped = vec![0.0f32; w * h];
                    shaped
                        .par_chunks_exact_mut(w)
                        .enumerate()
                        .for_each(|(y, dst_row)| {
                            let src_row = bnd_small.row(y);
                            for (dst, &(x0, x1, fx)) in dst_row.iter_mut().zip(x_map.iter()) {
                                let v = src_row[x0] * (1.0 - fx) + src_row[x1] * fx;
                                *dst = v * v.abs().sqrt().sqrt();
                            }
                        });
                    GrayImg {
                        w,
                        h,
                        data: shaped,
                    }
                } else {
                    let inv_f = 1.0f32 / (f as f32);
                    let max_sx = (ws - 1) as f32;
                    let max_sy = (hs - 1) as f32;
                    let x_map: Vec<(usize, usize, f32)> = (0..w)
                        .map(|x| {
                            let xr = if x < stretched_w {
                                x
                            } else {
                                numpy_reflect_idx(x, stretched_w)
                            };
                            let x_mid =
                                ((xr as f32 + 0.5) * scale_stretch - 0.5).clamp(0.0, max_core);
                            let sx = ((x_mid + 0.5) * inv_f - 0.5).clamp(0.0, max_sx);
                            let x0 = sx.floor() as usize;
                            let x1 = (x0 + 1).min(ws - 1);
                            (x0, x1, sx - x0 as f32)
                        })
                        .collect();
                    let mut shaped = vec![0.0f32; w * h];
                    shaped
                        .par_chunks_exact_mut(w)
                        .enumerate()
                        .for_each(|(y, dst_row)| {
                            let sy = ((y as f32 + 0.5) * inv_f - 0.5).clamp(0.0, max_sy);
                            let y0 = sy.floor() as usize;
                            let y1 = (y0 + 1).min(hs - 1);
                            let fy = sy - y0 as f32;
                            let wy0 = 1.0 - fy;
                            let row0 = bnd_small.row(y0);
                            let row1 = bnd_small.row(y1);
                            for (dst, &(x0, x1, fx)) in dst_row.iter_mut().zip(x_map.iter()) {
                                let wx0 = 1.0 - fx;
                                let v0 = row0[x0] * wx0 + row0[x1] * fx;
                                let v1 = row1[x0] * wx0 + row1[x1] * fx;
                                let v = v0 * wy0 + v1 * fy;
                                *dst = v * v.abs().sqrt().sqrt();
                            }
                        });
                    GrayImg {
                        w,
                        h,
                        data: shaped,
                    }
                }
            } else if f == 1 {
                let mut cropped = vec![0.0f32; w * h];
                cropped
                    .par_chunks_exact_mut(w)
                    .enumerate()
                    .for_each(|(y, dst_row)| {
                        dst_row.copy_from_slice(&bnd_small.row(y)[..w]);
                    });
                GrayImg {
                    w,
                    h,
                    data: cropped,
                }
            } else {
                let inv_f = 1.0f32 / (f as f32);
                let max_sx = (ws - 1) as f32;
                let max_sy = (hs - 1) as f32;
                let x_map: Vec<(usize, usize, f32)> = (0..w)
                    .map(|x| {
                        let sx = ((x as f32 + 0.5) * inv_f - 0.5).clamp(0.0, max_sx);
                        let x0 = sx.floor() as usize;
                        let x1 = (x0 + 1).min(ws - 1);
                        (x0, x1, sx - x0 as f32)
                    })
                    .collect();
                let mut upsampled = vec![0.0f32; w * h];
                upsampled
                    .par_chunks_exact_mut(w)
                    .enumerate()
                    .for_each(|(y, dst_row)| {
                        let sy = ((y as f32 + 0.5) * inv_f - 0.5).clamp(0.0, max_sy);
                        let y0 = sy.floor() as usize;
                        let y1 = (y0 + 1).min(hs - 1);
                        let fy = sy - y0 as f32;
                        let wy0 = 1.0 - fy;
                        let row0 = bnd_small.row(y0);
                        let row1 = bnd_small.row(y1);
                        for (dst, &(x0, x1, fx)) in dst_row.iter_mut().zip(x_map.iter()) {
                            let wx0 = 1.0 - fx;
                            let v0 = row0[x0] * wx0 + row0[x1] * fx;
                            let v1 = row1[x0] * wx0 + row1[x1] * fx;
                            *dst = v0 * wy0 + v1 * fy;
                        }
                    });
                GrayImg {
                    w,
                    h,
                    data: upsampled,
                }
            };

            // Normalize by the DoG band std at `s` over a central window
            let cy = h / 2;
            let cx = w / 2;
            let r = ((h.min(w) as f32).min((24.0 * s).max(64.0)) as usize) / 2;
            let y0 = cy.saturating_sub(r);
            let y1 = (cy + r).min(h);
            let x0 = cx.saturating_sub(r);
            let x1 = (cx + r).min(w);
            let win_w = x1.saturating_sub(x0);
            let win_h = y1.saturating_sub(y0);

            let sd = if win_w > 0 && win_h > 0 {
                let mut win = GrayImg::zeros(win_w, win_h);
                for y in 0..win_h {
                    win.row_mut(y)
                        .copy_from_slice(&bnd.row(y0 + y)[x0..x0 + win_w]);
                }
                let m = dog(&win, s.max(0.35));
                let k = ((win_w.min(win_h) as f32) * 0.2) as usize;
                let (ry0, ry1, rx0, rx1) = if k > 0 && 2 * k < m.h && 2 * k < m.w {
                    (k, m.h - k, k, m.w - k)
                } else {
                    (0, m.h, 0, m.w)
                };
                let cnt = (ry1 - ry0) * (rx1 - rx0);
                if cnt == 0 {
                    1.0
                } else {
                    let mut sum = 0.0_f64;
                    let mut sum2 = 0.0_f64;
                    for y in ry0..ry1 {
                        let row = m.row(y);
                        for &v in &row[rx0..rx1] {
                            let vf = v as f64;
                            sum += vf;
                            sum2 += vf * vf;
                        }
                    }
                    let mean = sum / cnt as f64;
                    let var = (sum2 / cnt as f64 - mean * mean).max(0.0);
                    var.sqrt() as f32
                }
            } else {
                1.0
            };

            let gain = (a * att) / if sd > 1e-8 { sd } else { 1.0 };
            (bnd, gain)
        })
        .collect();

    // Sum in deterministic octave order in a single parallel pass.
    let mut out = GrayImg::zeros(w, h);
    out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let mut sum = 0.0f32;
        for (bnd, gain) in &bands {
            sum += bnd.data[i] * *gain;
        }
        *dst = sum;
    });

    out
}

/// Measure sparse dark specks, light flecks, and long shives on bare paper.
pub fn measure_inclusions(
    lrel: &GrayImg,
    bare: &[bool],
    ppmm: f32,
) -> Option<InclusionsResult> {
    let w = lrel.w;
    let h = lrel.h;
    assert_eq!(bare.len(), w * h, "measure_inclusions: bare mask length mismatch");
    if w == 0 || h == 0 || ppmm <= 0.0 {
        return None;
    }

    let close_it = ((0.25 * ppmm).round() as isize).max(2) as usize;
    let erode_it = ((0.3 * ppmm).round() as isize).max(2) as usize;
    let dilated = binary_dilation_iter(bare, w, h, close_it);
    let zone = binary_erosion_iter(&dilated, w, h, close_it + erode_it);

    let zone_count: usize = zone.par_iter().filter(|&&b| b).count();
    let area_cm2 = (zone_count as f64) / ((ppmm as f64) * 10.0).powi(2);
    if area_cm2 < 2.0 {
        return None;
    }

    let sigma = (0.012 * ppmm).max(0.5);
    let l = gaussian_filter_gray(lrel, sigma, sigma, BorderMode::Reflect);
    let bg_sz = ((0.8 * ppmm) as usize).max(5);
    let bg = if w * h < 4_000_000 {
        median_filter_gray(&l, bg_sz | 1)
    } else {
        uniform_filter_gray(&l, bg_sz)
    };
    let r = GrayImg {
        w,
        h,
        data: l
            .data
            .par_iter()
            .zip(bg.data.par_iter())
            .map(|(&lv, &bv)| lv - bv)
            .collect(),
    };

    let mut r_zone: Vec<f32> = r
        .data
        .iter()
        .zip(zone.iter())
        .filter_map(|(&v, &z)| if z { Some(v) } else { None })
        .collect();
    let med_r = median_f32_mut(&mut r_zone);
    for v in &mut r_zone {
        *v = (*v - med_r).abs();
    }
    let sd = 1.4826_f64 * (median_f32_mut(&mut r_zone) as f64);

    let amin = (((0.04 * ppmm).powi(2)) as usize).max(2);
    let amax = ((0.8 * ppmm).powi(2)) as usize;
    let win = ((1.2 * ppmm) as usize).max(5) | 1;

    let mut dark_per_cm2 = 0.0_f64;
    let mut light_per_cm2 = 0.0_f64;
    let mut dark_contrast = None;
    let mut dark_size_mm = None;
    let mut long_per_cm2 = None;

    for (is_dark, sgn, thr_floor) in [(true, -1.0f32, 0.07f32), (false, 1.0f32, 0.05f32)] {
        let t = thr_floor.max((5.0 * sd) as f32);
        let m: Vec<bool> = (0..(w * h))
            .into_par_iter()
            .map(|i| zone[i] && (sgn * r.data[i] > t))
            .collect();
        let (lab, n) = connected_components(&m, w, h, true);
        if n == 0 {
            continue;
        }
        let n_us = n as usize;

        let weak: Vec<bool> = (0..(w * h))
            .into_par_iter()
            .map(|i| zone[i] && (sgn * r.data[i] > 0.45 * t))
            .collect();
        let (wl, wn) = connected_components(&weak, w, h, true);
        let mut wa = vec![0usize; wn as usize + 1];
        for &l_id in &wl {
            wa[l_id as usize] += 1;
        }

        let weak_f = GrayImg {
            w,
            h,
            data: weak
                .par_iter()
                .map(|&b| if b { 1.0 } else { 0.0 })
                .collect(),
        };
        let dens = uniform_filter_gray(&weak_f, win);

        let mut area = vec![0usize; n_us + 1];
        let mut host = vec![0u32; n_us + 1];
        let mut dens_sum = vec![0.0_f64; n_us + 1];
        let mut min_r = vec![f32::INFINITY; n_us + 1];

        for i in 0..(w * h) {
            let l_id = lab[i] as usize;
            if l_id == 0 {
                continue;
            }
            area[l_id] += 1;
            let w_id = wl[i];
            if w_id > host[l_id] {
                host[l_id] = w_id;
            }
            dens_sum[l_id] += dens.data[i] as f64;
            if is_dark && r.data[i] < min_r[l_id] {
                min_r[l_id] = r.data[i];
            }
        }

        let mut ok = vec![false; n_us + 1];
        let mut ok_count = 0usize;
        for c in 1..=n_us {
            let a = area[c];
            if a < amin || a > amax {
                continue;
            }
            if wa[host[c] as usize] > (3 * a).max(amin * 4) {
                continue;
            }
            if dens_sum[c] / (a as f64) >= 0.06 {
                continue;
            }
            ok[c] = true;
            ok_count += 1;
        }

        if is_dark {
            dark_per_cm2 = ok_count as f64 / area_cm2;
            if ok_count > 0 {
                let bboxes = component_bboxes(&lab, w, h, n);
                let mut neg_mins = Vec::with_capacity(ok_count);
                let mut sqrt_areas = Vec::with_capacity(ok_count);
                let mut long_count = 0usize;
                for c in 1..=n_us {
                    if !ok[c] {
                        continue;
                    }
                    neg_mins.push(-min_r[c]);
                    sqrt_areas.push((area[c] as f32).sqrt());
                    if let Some((x0, y0, x1, y1)) = bboxes[c] {
                        let ext = (x1 - x0).max(y1 - y0) as f64;
                        if ext >= 0.5 * ppmm as f64 && ext * ext >= 4.0 * area[c] as f64 {
                            long_count += 1;
                        }
                    }
                }
                dark_contrast = Some(median_f32_mut(&mut neg_mins) as f64);
                dark_size_mm = Some((median_f32_mut(&mut sqrt_areas) as f64) / ppmm as f64);
                long_per_cm2 = Some(long_count as f64 / area_cm2);
            }
        } else {
            light_per_cm2 = ok_count as f64 / area_cm2;
        }
    }

    Some(InclusionsResult {
        area_cm2,
        noise: sd,
        dark_per_cm2,
        light_per_cm2,
        dark_contrast,
        dark_size_mm,
        long_per_cm2,
    })
}

// ============================================================================
// Sheet Primitives
// ============================================================================

fn edge_distance_mm(h: usize, w: usize, ppmm: f32, rng: &mut impl Rng, rough_mm: f32) -> GrayImg {
    let inv_ppmm = 1.0 / ppmm.max(1e-6);
    let noise = if rough_mm > 0.0 {
        Some(smooth_noise(
            h,
            w,
            (1.5 * ppmm).max(1.0),
            (1.0, 1.0),
            rng,
        ))
    } else {
        None
    };

    let mut out = GrayImg::zeros(w, h);
    out.data
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let dy = y.min(h - 1 - y) as f32;
            let n_row = noise.as_ref().map(|n| n.row(y));
            for (x, dst) in row.iter_mut().enumerate() {
                let dx = x.min(w - 1 - x) as f32;
                let mut d = dy.min(dx) * inv_ppmm;
                if let Some(nr) = n_row {
                    d += rough_mm * nr[x] * 0.5;
                }
                *dst = d.max(0.0);
            }
        });
    out
}

fn draw_fibres(
    h: usize,
    w: usize,
    ppmm: f32,
    density: f32,
    length_mm: f32,
    rng: &mut impl Rng,
) -> GrayImg {
    let area = (h * w) as f64 / (ppmm as f64).powi(2);
    let n_raw = ((density as f64) * area * 0.35) as isize;
    if n_raw <= 0 || h == 0 || w == 0 {
        return GrayImg::zeros(w, h);
    }
    let n = (n_raw as usize).min(400_000);
    let k = n / 2;
    let log_len = (length_mm.max(0.05) * ppmm).ln();

    let mut pos = GrayImg::zeros(w, h);
    let mut neg = GrayImg::zeros(w, h);

    for target in [&mut pos, &mut neg] {
        for _ in 0..k {
            let x0 = rng.gen_range(0.0f32..w as f32);
            let y0 = rng.gen_range(0.0f32..h as f32);
            let len = (log_len + rand_normal(rng) * 0.45).exp();
            let a = if rng.gen::<f32>() < 0.7 {
                rand_normal(rng) * 0.45
            } else {
                rng.gen_range(0.0f32..PI)
            };
            let bend = rand_normal(rng) * 0.35;
            let val = rng.gen_range(90u32..256) as f32 / 255.0;
            let xm = x0 + 0.5 * len * a.cos();
            let ym = y0 + 0.5 * len * a.sin();
            let x1 = xm + 0.5 * len * (a + bend).cos();
            let y1 = ym + 0.5 * len * (a + bend).sin();
            draw_polyline_aliased_max(target, &[(x0, y0), (xm, ym), (x1, y1)], val);
        }
    }

    let combined = GrayImg {
        w,
        h,
        data: pos
            .data
            .par_iter()
            .zip(neg.data.par_iter())
            .map(|(&p_v, &n_v)| p_v - n_v)
            .collect(),
    };
    let s = if ppmm > 4.0 { 0.45 } else { 0.3 };
    gaussian_filter_gray(&combined, s, s, BorderMode::Reflect)
}

fn gaussian_kernel_1d_local(sigma: f32) -> Vec<f32> {
    if sigma <= 1e-4 {
        return vec![1.0];
    }
    let radius = (4.0 * sigma + 0.5) as usize;
    if radius == 0 {
        return vec![1.0];
    }
    let len = 2 * radius + 1;
    let inv2s2 = -0.5_f64 / ((sigma as f64) * (sigma as f64));
    let mut k = vec![0.0_f64; len];
    let mut sum = 0.0_f64;
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - radius as isize) as f64;
        let w = (d * d * inv2s2).exp();
        *slot = w;
        sum += w;
    }
    k.into_iter().map(|w| (w / sum) as f32).collect()
}

#[inline]
fn sample_patch_1d(idx: isize, len: usize, reflect_lo: bool, reflect_hi: bool) -> Option<usize> {
    if idx >= 0 && (idx as usize) < len {
        return Some(idx as usize);
    }
    if idx < 0 {
        if !reflect_lo {
            return None;
        }
        if reflect_hi {
            if len <= 1 {
                return Some(0);
            }
            let p = (2 * len) as isize;
            let m = idx.rem_euclid(p) as usize;
            return Some(if m < len { m } else { 2 * len - 1 - m });
        }
        let r = (-idx - 1) as usize;
        if r < len {
            Some(r)
        } else {
            None
        }
    } else {
        if !reflect_hi {
            return None;
        }
        if reflect_lo {
            if len <= 1 {
                return Some(0);
            }
            let p = (2 * len) as isize;
            let m = idx.rem_euclid(p) as usize;
            return Some(if m < len { m } else { 2 * len - 1 - m });
        }
        let d = idx as usize - len;
        if d < len {
            Some(len - 1 - d)
        } else {
            None
        }
    }
}

#[derive(Copy, Clone)]
struct PatchBBox {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

fn pts_bbox(pts: &[(f32, f32)], extra_rad: f32, w: usize, h: usize) -> Option<PatchBBox> {
    if pts.is_empty() || w == 0 || h == 0 {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in pts {
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }
    if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
        return None;
    }
    let x0 = (min_x - extra_rad).floor().clamp(0.0, w as f32) as usize;
    let y0 = (min_y - extra_rad).floor().clamp(0.0, h as f32) as usize;
    let x1 = ((max_x + extra_rad).ceil() + 1.0).clamp(0.0, w as f32) as usize;
    let y1 = ((max_y + extra_rad).ceil() + 1.0).clamp(0.0, h as f32) as usize;
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    Some(PatchBBox { x0, y0, x1, y1 })
}

#[derive(Default)]
struct LocalSplatScratch {
    patch: Vec<f32>,
    blur_h: Vec<f32>,
    noise_raw: Vec<f32>,
    noise_h: Vec<f32>,
}

struct RaggedNoise<'a, R: Rng> {
    kernel: &'a [f32],
    inv_std: f32,
    rng: &'a mut R,
}

fn splat_local_patch<R: Rng>(
    out: &mut GrayImg,
    bbox: PatchBBox,
    blur_k: &[f32],
    scale: f32,
    mut ragged: Option<RaggedNoise<'_, R>>,
    scratch: &mut LocalSplatScratch,
    draw_fn: impl FnOnce(&mut GrayImg, f32, f32),
) {
    let w = out.w;
    let h = out.h;
    let rb = blur_k.len() / 2;
    let bx0 = bbox.x0.saturating_sub(rb);
    let by0 = bbox.y0.saturating_sub(rb);
    let bx1 = (bbox.x1 + rb).min(w);
    let by1 = (bbox.y1 + rb).min(h);
    let pw = bx1 - bx0;
    let ph = by1 - by0;
    if pw == 0 || ph == 0 {
        return;
    }

    let mut patch_data = std::mem::take(&mut scratch.patch);
    patch_data.clear();
    patch_data.resize(pw * ph, 0.0);
    let mut patch = GrayImg {
        w: pw,
        h: ph,
        data: patch_data,
    };

    draw_fn(&mut patch, bx0 as f32, by0 as f32);

    // Find tight nonzero bbox inside the patch so we skip empty marks and minimize work.
    let mut ox0 = pw;
    let mut ox1 = 0usize;
    let mut oy0 = ph;
    let mut oy1 = 0usize;
    for y in 0..ph {
        let row = &patch.data[y * pw..(y + 1) * pw];
        for (x, &v) in row.iter().enumerate() {
            if v != 0.0 {
                if x < ox0 {
                    ox0 = x;
                }
                if x + 1 > ox1 {
                    ox1 = x + 1;
                }
                if y < oy0 {
                    oy0 = y;
                }
                if y + 1 > oy1 {
                    oy1 = y + 1;
                }
            }
        }
    }
    if ox0 >= ox1 || oy0 >= oy1 {
        scratch.patch = patch.data;
        return;
    }

    // Optional local ragged noise modulation ONLY on nonzero pixels of the mark.
    if let Some(ref mut rn_cfg) = ragged {
        let mw = ox1 - ox0;
        let mh = oy1 - oy0;
        let nk = rn_cfg.kernel;
        let rn = nk.len() / 2;
        let nw = mw + 2 * rn;
        let nh = mh + 2 * rn;

        scratch.noise_raw.clear();
        scratch.noise_raw.resize(nw * nh, 0.0);
        for v in &mut scratch.noise_raw {
            *v = rand_normal(rn_cfg.rng);
        }

        scratch.noise_h.clear();
        scratch.noise_h.resize(mw * nh, 0.0);
        for y in 0..nh {
            let src_row = &scratch.noise_raw[y * nw..(y + 1) * nw];
            let dst_row = &mut scratch.noise_h[y * mw..(y + 1) * mw];
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (ki, &kw) in nk.iter().enumerate() {
                    acc += kw * src_row[x + ki];
                }
                *dst = acc;
            }
        }

        let inv_std = rn_cfg.inv_std;
        for y in 0..mh {
            let patch_row = &mut patch.data[(oy0 + y) * pw + ox0..(oy0 + y) * pw + ox1];
            for (x, slot) in patch_row.iter_mut().enumerate() {
                if *slot > 0.0 {
                    let mut nv = 0.0f32;
                    for (ki, &kw) in nk.iter().enumerate() {
                        nv += kw * scratch.noise_h[(y + ki) * mw + x];
                    }
                    nv *= inv_std;
                    *slot *= 0.6 * (0.75 + 0.6 * nv).clamp(0.0, 1.3);
                }
            }
        }
    }

    if rb == 0 {
        for y in oy0..oy1 {
            let src_row = &patch.data[y * pw + ox0..y * pw + ox1];
            let dst_row = &mut out.row_mut(by0 + y)[bx0 + ox0..bx0 + ox1];
            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                *d += scale * s;
            }
        }
        scratch.patch = patch.data;
        return;
    }

    let reflect_left = bx0 == 0;
    let reflect_right = bx1 == w;
    let reflect_top = by0 == 0;
    let reflect_bot = by1 == h;

    // Separable horizontal blur on nonzero rows oy0..oy1 only.
    let hx0 = ox0.saturating_sub(rb);
    let hx1 = (ox1 + rb).min(pw);
    scratch.blur_h.clear();
    scratch.blur_h.resize(pw * ph, 0.0);
    for y in oy0..oy1 {
        let src_row = &patch.data[y * pw..(y + 1) * pw];
        let dst_row = &mut scratch.blur_h[y * pw..(y + 1) * pw];
        for (x, dst) in dst_row[hx0..hx1].iter_mut().enumerate() {
            let px = hx0 + x;
            let mut acc = 0.0f32;
            for (ki, &kw) in blur_k.iter().enumerate() {
                let sx = px as isize + ki as isize - rb as isize;
                if let Some(rx) = sample_patch_1d(sx, pw, reflect_left, reflect_right) {
                    acc += kw * src_row[rx];
                }
            }
            *dst = acc;
        }
    }

    // Separable vertical blur accumulated directly into `out`.
    let vy0 = oy0.saturating_sub(rb);
    let vy1 = (oy1 + rb).min(ph);
    for y in vy0..vy1 {
        let out_row = &mut out.row_mut(by0 + y)[bx0 + hx0..bx0 + hx1];
        for (ki, &kw) in blur_k.iter().enumerate() {
            let sy = y as isize + ki as isize - rb as isize;
            if let Some(ry) = sample_patch_1d(sy, ph, reflect_top, reflect_bot) {
                if ry >= oy0 && ry < oy1 {
                    let kw_s = kw * scale;
                    let src_row = &scratch.blur_h[ry * pw + hx0..ry * pw + hx1];
                    for (d, &s) in out_row.iter_mut().zip(src_row.iter()) {
                        *d += kw_s * s;
                    }
                }
            }
        }
    }

    scratch.patch = patch.data;
}

fn draw_inclusions<R: Rng>(
    h: usize,
    w: usize,
    ppmm: f32,
    p: &PaperParams,
    rng: &mut R,
) -> GrayImg {
    if h == 0 || w == 0 {
        return GrayImg::zeros(w, h);
    }
    let area_cm2 = (h * w) as f64 / (10.0 * ppmm as f64).powi(2);

    // Smooth density field sampled by rejection
    let dh = (h / 16).max(4);
    let dw = (w / 16).max(4);
    let mut dens = smooth_noise(dh, dw, (30.0 * ppmm / 16.0).max(1.0), (1.0, 1.0), rng);
    let mut dmax = 0.0f32;
    for v in &mut dens.data {
        *v = (0.9 * *v).exp();
        if *v > dmax {
            dmax = *v;
        }
    }

    let sample_positions = |n: usize, rng: &mut R| -> Vec<(f32, f32)> {
        let mut out = Vec::with_capacity(n);
        let max_tries = 20 * n + 100;
        let mut tries = 0;
        while out.len() < n && tries < max_tries {
            tries += 1;
            let y = rng.gen_range(0.0f32..h as f32);
            let x = rng.gen_range(0.0f32..w as f32);
            let iy = ((y / 16.0) as usize).min(dens.h - 1);
            let ix = ((x / 16.0) as usize).min(dens.w - 1);
            if rng.gen::<f32>() * dmax < dens.get(ix, iy) {
                out.push((y, x));
            }
        }
        out
    };

    let scatter = |rate: f32, rng: &mut R| -> Vec<(f32, f32)> {
        let n = rand_poisson(rng, (rate.max(0.0) as f64) * area_cm2);
        if n == 0 {
            return Vec::new();
        }
        let n_cl = ((n as f32) * p.speck_clustering)
            .round()
            .clamp(0.0, n as f32) as usize;
        let mut pts = sample_positions(n - n_cl, rng);
        if n_cl > 0 {
            let parents = sample_positions((n_cl / 3).max(1), rng);
            if !parents.is_empty() {
                pts.reserve(n_cl);
                for _ in 0..n_cl {
                    let (py, px) = parents[rng.gen_range(0..parents.len())];
                    let s = rng.gen_range(1.0f32..4.0) * ppmm;
                    pts.push((py + rand_normal(rng) * s, px + rand_normal(rng) * s));
                }
            }
        }
        pts
    };

    let mut out = GrayImg::zeros(w, h);
    let mut scratch = LocalSplatScratch::default();

    // Precompute local Gaussian kernels once (no full-page blurs or full-page noise fields).
    let noise_k = gaussian_kernel_1d_local((0.02 * ppmm).max(0.5));
    let noise_inv_std = 1.0 / noise_k.iter().map(|&v| v * v).sum::<f32>().max(1e-6);

    let splat_mark = |out: &mut GrayImg,
                      y: f32,
                      x: f32,
                      size: f32,
                      val: f32,
                      strokes: bool,
                      blur_k: &[f32],
                      sign: f32,
                      scratch: &mut LocalSplatScratch,
                      rng: &mut R| {
        let kind = rng.gen::<f32>();
        if strokes && kind < 0.45 {
            let len = size * rng.gen_range(1.5f32..4.0);
            let a = rng.gen_range(0.0f32..PI);
            let b = rand_normal(rng) * 0.5;
            let xm = x + 0.5 * len * a.cos();
            let ym = y + 0.5 * len * a.sin();
            let pts = [
                (x - 0.5 * len * a.cos(), y - 0.5 * len * a.sin()),
                (xm, ym),
                (
                    xm + 0.5 * len * (a + b).cos(),
                    ym + 0.5 * len * (a + b).sin(),
                ),
            ];
            let width = (size * rng.gen_range(0.25f32..0.5)).round().max(1.0);
            let rad = (width * 0.5).max(0.5) + 1.0;
            if let Some(bbox) = pts_bbox(&pts, rad, w, h) {
                splat_local_patch(
                    out,
                    bbox,
                    blur_k,
                    sign,
                    Some(RaggedNoise {
                        kernel: &noise_k,
                        inv_std: noise_inv_std,
                        rng,
                    }),
                    scratch,
                    |patch, ox, oy| {
                        let shifted = [
                            (pts[0].0 - ox, pts[0].1 - oy),
                            (pts[1].0 - ox, pts[1].1 - oy),
                            (pts[2].0 - ox, pts[2].1 - oy),
                        ];
                        draw_polyline_max(patch, &shifted, val, width);
                    },
                );
            }
        } else {
            let k = rng.gen_range(5usize..9);
            let mut ang: Vec<f32> = (0..k).map(|_| rng.gen_range(0.0f32..2.0 * PI)).collect();
            ang.sort_by(|a, b| a.total_cmp(b));
            let alt = rng.gen_range(0.5f32..1.0);
            let mut pts = Vec::with_capacity(k);
            for (idx, &t_) in ang.iter().enumerate() {
                let r = 0.5
                    * size
                    * rng.gen_range(0.5f32..1.2)
                    * if idx % 2 == 0 { 1.0 } else { alt };
                pts.push((x + r * t_.cos(), y + r * t_.sin()));
            }
            if let Some(bbox) = pts_bbox(&pts, 1.0, w, h) {
                splat_local_patch(
                    out,
                    bbox,
                    blur_k,
                    sign,
                    Some(RaggedNoise {
                        kernel: &noise_k,
                        inv_std: noise_inv_std,
                        rng,
                    }),
                    scratch,
                    |patch, ox, oy| {
                        let shifted: Vec<(f32, f32)> =
                            pts.iter().map(|&(px, py)| (px - ox, py - oy)).collect();
                        draw_polygon_fill(patch, &shifted, val);
                    },
                );
            }
        }
    };

    // Dark specks and light flecks
    if p.specks > 0.0 && p.speck_contrast > 0.0 {
        let blur_k = gaussian_kernel_1d_local((0.6 * 0.02 * ppmm).max(0.5));
        for (y, x) in scatter(p.specks, rng) {
            let size = (p.speck_mm * ppmm * (rand_normal(rng) * 0.8).exp()).max(0.8);
            let val = (255.0 * p.speck_contrast * (rand_normal(rng) * 0.5).exp() / 0.6)
                .clamp(10.0, 255.0)
                .floor()
                / 255.0;
            splat_mark(&mut out, y, x, size, val, true, &blur_k, -1.0, &mut scratch, rng);
        }
    }
    if p.flecks > 0.0 && p.fleck_contrast > 0.0 {
        let blur_k = gaussian_kernel_1d_local((0.8 * 0.02 * ppmm).max(0.5));
        for (y, x) in scatter(p.flecks, rng) {
            let size = (p.speck_mm * ppmm * (rand_normal(rng) * 0.8).exp()).max(0.8);
            let val = (255.0 * p.fleck_contrast * (rand_normal(rng) * 0.5).exp() / 0.6)
                .clamp(10.0, 255.0)
                .floor()
                / 255.0;
            splat_mark(&mut out, y, x, size, val, false, &blur_k, 1.0, &mut scratch, rng);
        }
    }

    if p.shives > 0.0 {
        let n = rand_poisson(rng, (p.shives as f64) * area_cm2);
        if n > 0 {
            let width = (0.06 * ppmm).round().max(1.0);
            let rad = (width * 0.5).max(0.5) + 1.0;
            let blur_k = gaussian_kernel_1d_local((0.02 * ppmm).max(0.4));
            let scale = -2.0 * p.speck_contrast;
            for (y0, x0) in sample_positions(n.min(200_000), rng) {
                let len = p.shive_mm * ppmm * (rand_normal(rng) * 0.4).exp();
                let a = rng.gen_range(0.0f32..PI);
                let b = rand_normal(rng) * 0.2;
                let xm = x0 + 0.5 * len * a.cos();
                let ym = y0 + 0.5 * len * a.sin();
                let val = rng.gen_range(120u32..256) as f32 / 255.0;
                let pts = [
                    (x0, y0),
                    (xm, ym),
                    (
                        xm + 0.5 * len * (a + b).cos(),
                        ym + 0.5 * len * (a + b).sin(),
                    ),
                ];
                if let Some(bbox) = pts_bbox(&pts, rad, w, h) {
                    splat_local_patch::<R>(
                        &mut out,
                        bbox,
                        &blur_k,
                        scale,
                        None,
                        &mut scratch,
                        |patch, ox, oy| {
                            let shifted = [
                                (pts[0].0 - ox, pts[0].1 - oy),
                                (pts[1].0 - ox, pts[1].1 - oy),
                                (pts[2].0 - ox, pts[2].1 - oy),
                            ];
                            draw_polyline_max(patch, &shifted, val, width);
                        },
                    );
                }
            }
        }
    }

    if p.hairs > 0.0 {
        let n = rand_poisson(rng, (p.hairs as f64) * area_cm2 / 100.0);
        if n > 0 {
            let blur_k = gaussian_kernel_1d_local((0.015 * ppmm).max(0.4));
            for _ in 0..n {
                let mut y = rng.gen_range(0.0f32..h as f32);
                let mut x = rng.gen_range(0.0f32..w as f32);
                let len = rng.gen_range(3.0f32..15.0) * ppmm;
                let mut a = rng.gen_range(0.0f32..2.0 * PI);
                let mut pts = Vec::with_capacity(13);
                pts.push((x, y));
                for _ in 0..12 {
                    a += rand_normal(rng) * 0.25;
                    x += (len / 12.0) * a.cos();
                    y += (len / 12.0) * a.sin();
                    pts.push((x, y));
                }
                let val = rng.gen_range(140u32..230) as f32 / 255.0;
                let width = (rng.gen_range(0.03f32..0.06) * ppmm).round().max(1.0);
                let rad = (width * 0.5).max(0.5) + 1.0;
                if let Some(bbox) = pts_bbox(&pts, rad, w, h) {
                    splat_local_patch::<R>(
                        &mut out,
                        bbox,
                        &blur_k,
                        -0.35,
                        None,
                        &mut scratch,
                        |patch, ox, oy| {
                            let shifted: Vec<(f32, f32)> =
                                pts.iter().map(|&(px, py)| (px - ox, py - oy)).collect();
                            draw_polyline_max(patch, &shifted, val, width);
                        },
                    );
                }
            }
        }
    }

    out.data.par_iter_mut().for_each(|v| {
        *v = v.clamp(-0.85, 0.5);
    });
    out
}

fn crease_lines(h: usize, w: usize, n: usize, rng: &mut impl Rng) -> Vec<((f32, f32), (f32, f32))> {
    let wf = w as f32;
    let hf = h as f32;
    let mut lines = Vec::with_capacity(n);
    for _ in 0..n {
        if rng.gen::<f32>() < 0.6 {
            if rng.gen::<f32>() < 0.5 {
                let x = rng.gen_range(0.2f32..0.8) * wf;
                lines.push(((x, 0.0), (x + rand_normal(rng) * 0.03 * wf, hf)));
            } else {
                let y = rng.gen_range(0.2f32..0.8) * hf;
                lines.push(((0.0, y), (wf, y + rand_normal(rng) * 0.03 * hf)));
            }
        } else {
            let p0 = rng.gen_range(0.0f32..1.0) * wf;
            let p1 = rng.gen_range(0.0f32..1.0) * hf;
            let p2 = rng.gen_range(0.0f32..1.0) * wf;
            let p3 = rng.gen_range(0.0f32..1.0) * hf;
            if rng.gen::<f32>() < 0.5 {
                lines.push(((p0, 0.0), (p2, hf)));
            } else {
                lines.push(((0.0, p1), (wf, p3)));
            }
        }
    }
    lines
}

fn load_bank_cached(name_or_path: &str) -> Result<Option<Arc<TextureBank>>> {
    let cache = BANK_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(bank) = guard.get(name_or_path) {
            return Ok(Some(Arc::clone(bank)));
        }
    }
    let Some(path) = resolve_bank_path(name_or_path) else {
        return Ok(None);
    };
    let bank = Arc::new(load_npz_bank(&path)?);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(name_or_path.to_string(), Arc::clone(&bank));
    }
    Ok(Some(bank))
}

fn quilt_bank(
    bank: &TextureBank,
    h: usize,
    w: usize,
    rng: &mut impl Rng,
    ppmm: f32,
) -> RgbImg {
    if h == 0 || w == 0 || bank.patches.is_empty() {
        return RgbImg::zeros(w, h);
    }

    let mut pp = bank.patches[0].h.min(bank.patches[0].w);
    let resized_patches: Option<Vec<RgbImg>> = if let Some(src_ppmm) = bank.ppmm {
        if src_ppmm > 0.0 && ppmm > 0.0 && (src_ppmm / ppmm - 1.0).abs() > 0.15 {
            let pn = ((pp as f32) * ppmm / src_ppmm).round().max(8.0) as usize;
            pp = pn;
            Some(
                bank.patches
                    .par_iter()
                    .map(|patch| resize_rgb_lanczos(patch, pn, pn))
                    .collect(),
            )
        } else {
            None
        }
    } else {
        None
    };
    let patches: &[RgbImg] = resized_patches.as_deref().unwrap_or(&bank.patches);
    let n = patches.len();

    let ov = (pp / 4).max(2).min(pp.saturating_sub(1)).max(1);
    let step = pp.saturating_sub(ov).max(1);
    let ny = h.div_ceil(step) + 1;
    let nx = w.div_ceil(step) + 1;
    let acc_h = (ny * step + ov).max(pp);
    let acc_w = (nx * step + ov).max(pp);

    let mut ramp = vec![1.0f32; pp];
    for k in 0..ov {
        let v = (k + 1) as f32 / (ov + 1) as f32;
        ramp[k] = v;
        ramp[pp - 1 - k] = v;
    }
    let mut w2 = vec![0.0f32; pp * pp];
    let mut w2_sq_sum = 0.0_f64;
    for r in 0..pp {
        let rr = ramp[r];
        for c in 0..pp {
            let val = rr * ramp[c];
            w2[r * pp + c] = val;
            w2_sq_sum += (val as f64) * (val as f64);
        }
    }
    let w2_rms = ((w2_sq_sum / (pp * pp) as f64).sqrt() as f32).max(1e-4);
    let jit = (ov / 2).max(1) as isize;
    let max_y = (acc_h - pp) as isize;
    let max_x = (acc_w - pp) as isize;

    struct Placement {
        y: usize,
        x: usize,
        patch_idx: usize,
        // bit 0 = rot90, bit 1 = flip_y, bit 2 = flip_x
        orient: u8,
    }

    // Precompute all placements sequentially from rng (100% deterministic).
    let mut placements = Vec::with_capacity(ny * nx);
    for i in 0..ny {
        for j in 0..nx {
            let patch_idx = rng.gen_range(0..n);
            let flip_y = rng.gen::<f32>() < 0.5;
            let flip_x = rng.gen::<f32>() < 0.5;
            let rot90 = rng.gen::<f32>() < 0.5;
            let y =
                (i as isize * step as isize + rng.gen_range(-jit..=jit)).clamp(0, max_y) as usize;
            let x =
                (j as isize * step as isize + rng.gen_range(-jit..=jit)).clamp(0, max_x) as usize;
            if y < h && x < w {
                let orient = (rot90 as u8) | ((flip_y as u8) << 1) | ((flip_x as u8) << 2);
                placements.push(Placement {
                    y,
                    x,
                    patch_idx,
                    orient,
                });
            }
        }
    }

    // Parallelize rendering across disjoint output row bands with hoisted orientation indexing
    // and L1-resident per-row accumulation buffers (eliminating full-page acc/wsum allocations).
    let band_h = 64usize;
    let inv_w2_rms = 1.0 / w2_rms;
    let mut out = vec![0.0f32; h * w * 3];
    out.par_chunks_mut(band_h * w * 3)
        .enumerate()
        .for_each(|(band_idx, band_dst)| {
            let y_start = band_idx * band_h;
            let rows_in_band = band_dst.len() / (w * 3);
            let y_end = y_start + rows_in_band;

            let band_placements: Vec<&Placement> = placements
                .iter()
                .filter(|pl| pl.y < y_end && pl.y + pp > y_start)
                .collect();

            let mut acc_row = vec![0.0f32; w * 3];
            let mut wsum_row = vec![0.0f32; w];

            for (ry, dst_row) in band_dst.chunks_exact_mut(w * 3).enumerate() {
                let y = y_start + ry;
                acc_row.fill(0.0);
                wsum_row.fill(0.0);

                for pl in &band_placements {
                    if y < pl.y || y >= pl.y + pp {
                        continue;
                    }
                    let pr = y - pl.y;
                    let pc_end = pp.min(w - pl.x);
                    let patch = &patches[pl.patch_idx];
                    let w2_row = &w2[pr * pp..pr * pp + pc_end];

                    let rot90 = (pl.orient & 1) != 0;
                    let flip_y = (pl.orient & 2) != 0;
                    let flip_x = (pl.orient & 4) != 0;

                    let (sy0, sx0, sp_step): (usize, usize, isize) = if !rot90 {
                        let sy = if flip_y { pp - 1 - pr } else { pr };
                        if !flip_x {
                            (sy, 0, 3)
                        } else {
                            (sy, pp - 1, -3)
                        }
                    } else {
                        let sx = if flip_x { pr } else { pp - 1 - pr };
                        let pw3 = (patch.w * 3) as isize;
                        if !flip_y {
                            (0, sx, pw3)
                        } else {
                            (pp - 1, sx, -pw3)
                        }
                    };

                    let mut sp = ((sy0 * patch.w + sx0) * 3) as isize;
                    let pdata = &patch.data;
                    let dst_acc = &mut acc_row[pl.x * 3..(pl.x + pc_end) * 3];
                    let dst_wsum = &mut wsum_row[pl.x..pl.x + pc_end];

                    for pc in 0..pc_end {
                        let wt = w2_row[pc];
                        let spu = sp as usize;
                        let dp = pc * 3;
                        dst_acc[dp] += pdata[spu] * wt;
                        dst_acc[dp + 1] += pdata[spu + 1] * wt;
                        dst_acc[dp + 2] += pdata[spu + 2] * wt;
                        dst_wsum[pc] += wt;
                        sp += sp_step;
                    }
                }

                for (x, &ws_raw) in wsum_row.iter().enumerate() {
                    let ws = ws_raw.max(1e-4);
                    let norm = (ws.sqrt() * inv_w2_rms).clamp(1.0, 2.0).sqrt();
                    let factor = norm / ws;
                    let p3 = x * 3;
                    dst_row[p3] = acc_row[p3] * factor;
                    dst_row[p3 + 1] = acc_row[p3 + 1] * factor;
                    dst_row[p3 + 2] = acc_row[p3 + 2] * factor;
                }
            }
        });

    RgbImg { w, h, data: out }
}

fn apply_foxing(img: &mut RgbImg, ppmm: f32, p: &PaperParams, rng: &mut impl Rng) {
    let w = img.w;
    let h = img.h;
    if w == 0 || h == 0 {
        return;
    }
    let area = (h * w) as f64 / (ppmm as f64).powi(2);
    let n = ((p.foxing as f64) * area / 600.0) as isize;
    if n <= 0 {
        return;
    }

    let mut im = GrayImg::zeros(w, h);
    for _ in 0..(n as usize) {
        let cx = rng.gen_range(0.0f32..w as f32);
        let cy = rng.gen_range(0.0f32..h as f32);
        let r = (p.foxing_mm * ppmm * (rand_normal(rng) * 0.6).exp() * 0.5).max(0.6);
        let sub = rng.gen_range(1usize..4);
        for _ in 0..sub {
            let ox = rand_normal(rng) * r * 0.5;
            let oy = rand_normal(rng) * r * 0.5;
            let rr = r * rng.gen_range(0.4f32..1.0);
            let top = cy + oy - rr * rng.gen_range(0.6f32..1.2);
            let bot = cy + oy + rr;
            let e_cy = 0.5 * (top + bot);
            let e_ry = 0.5 * (bot - top);
            let val = rng.gen_range(120u32..256) as f32 / 255.0;
            draw_ellipse_fill(&mut im, cx + ox, e_cy, rr, e_ry, val);
        }
    }

    let s = (p.foxing_mm * ppmm * 0.15).max(0.5);
    let f = gaussian_filter_gray(&im, s, s, BorderMode::Reflect);
    let fn_ = smooth_noise(h, w, s, (1.0, 1.0), rng);

    let fox = srgb_to_linear_rgb(FOX);
    let fox_max = fox[0].max(fox[1]).max(fox[2]).max(1e-6);
    let fox_m = [
        fox[0] / fox_max * 0.85,
        fox[1] / fox_max * 0.85,
        fox[2] / fox_max * 0.85,
    ];

    img.data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, px)| {
            let fv = f.data[i] * (0.7 + 0.5 * fn_.data[i]).clamp(0.0, 1.4);
            let a = (fv * 0.55).clamp(0.0, 0.9);
            let inv = 1.0 - a;
            px[0] *= inv + fox_m[0] * a;
            px[1] *= inv + fox_m[1] * a;
            px[2] *= inv + fox_m[2] * a;
        });
}

// ============================================================================
// Stage 1 Entry Point: render_paper
// ============================================================================

/// Render the clean sheet in linear RGB reflectance, its fold relief map, and optionally
/// the scanned-space exemplar texture residual.
#[allow(clippy::too_many_arguments)]
pub fn render_paper(
    h: usize,
    w: usize,
    ppmm: f32,
    p: &PaperParams,
    seed: i64,
    reverse: Option<&GrayImg>,
    block: bool,
    with_texture: bool,
) -> Result<(RgbImg, GrayImg, Option<RgbImg>)> {
    let mut rng = rng_for(seed, "paper");
    let base = srgb_to_linear_rgb(p.color);
    let aged = srgb_to_linear_rgb(AGED);
    let y_amt = p.yellowing * 0.55;
    let base_max = base[0].max(base[1]).max(base[2]);
    let col = [
        base[0] * (1.0 - y_amt) + aged[0] * base_max * y_amt,
        base[1] * (1.0 - y_amt) + aged[1] * base_max * y_amt,
        base[2] * (1.0 - y_amt) + aged[2] * base_max * y_amt,
    ];

    let mut img = RgbImg::filled(w, h, col);
    let mut relief = GrayImg::zeros(w, h);
    let mut lum_mod = GrayImg::zeros(w, h);

    if p.mottle > 0.0 {
        let m = smooth_noise(h, w, p.mottle_mm * ppmm, (1.0, 1.0), &mut rng);
        let mottle = p.mottle;
        lum_mod
            .data
            .par_iter_mut()
            .zip(m.data.par_iter())
            .for_each(|(dst, &mv)| {
                *dst += mottle * mv;
            });
        img.data
            .par_chunks_exact_mut(3)
            .zip(m.data.par_iter())
            .for_each(|(px, &mv)| {
                px[2] *= 1.0 + 0.6 * mottle * mv;
            });
    }

    let bank_name = p.texture_bank.as_deref().filter(|s| !s.is_empty());
    let bank = if let Some(name) = bank_name {
        match load_bank_cached(name)? {
            Some(b) => Some(b),
            None => bail!(
                "paper.texture_bank {:?} not found (presets/banks/<name>.npz or a path)",
                name
            ),
        }
    } else {
        None
    };

    let mix = if bank.is_some() {
        p.texture_bank_mix
    } else {
        0.0
    };
    let proc = (1.0 - mix).max(0.0);

    if proc > 0.0 && p.grain > 0.0 {
        let sg = p.grain_mm * ppmm * 0.5;
        let g = smooth_noise(h, w, sg.max(0.45), (1.0, 1.0), &mut rng);
        let att = (sg / 0.45).min(1.0);
        let gain = proc * p.grain * att;
        lum_mod
            .data
            .par_iter_mut()
            .zip(g.data.par_iter())
            .for_each(|(dst, &gv)| {
                *dst += gain * gv;
            });
    }

    let has_octaves = p.octave_amp.iter().any(|&a| a > 0.0);
    if has_octaves {
        let amps: Vec<f32> = p
            .octave_mm
            .iter()
            .zip(p.octave_amp.iter())
            .map(|(&s, &a)| a * if s < 0.1 { p.fine_texture } else { 1.0 })
            .collect();
        let bnd = synth_bands(h, w, ppmm, &p.octave_mm, &amps, &mut rng);
        lum_mod
            .data
            .par_iter_mut()
            .zip(bnd.data.par_iter())
            .for_each(|(dst, &bv)| {
                *dst += bv;
            });
    }

    if p.fibres > 0.0 && p.fibre_contrast > 0.0 {
        let fb = draw_fibres(h, w, ppmm, p.fibres, p.fibre_length_mm, &mut rng);
        let fc = p.fibre_contrast;
        lum_mod
            .data
            .par_iter_mut()
            .zip(fb.data.par_iter())
            .for_each(|(dst, &fv)| {
                *dst += fc * fv;
            });
    }

    if p.specks > 0.0 || p.flecks > 0.0 || p.shives > 0.0 || p.hairs > 0.0 {
        let inc = draw_inclusions(h, w, ppmm, p, &mut rng);
        lum_mod
            .data
            .par_iter_mut()
            .zip(inc.data.par_iter())
            .for_each(|(dst, &iv)| {
                *dst += iv;
            });
    }

    img.data
        .par_chunks_exact_mut(3)
        .zip(lum_mod.data.par_iter())
        .for_each(|(px, &lm)| {
            let mul = 1.0 + lm;
            px[0] *= mul;
            px[1] *= mul;
            px[2] *= mul;
        });

    if p.tint_gradient > 0.0 {
        let g1 = smooth_noise(h, w, (70.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
        let g2 = smooth_noise(h, w, (40.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
        let aged_lum = luminance_rgb(aged).max(1e-3);
        let aged_norm = [
            aged[0] / aged_lum,
            aged[1] / aged_lum,
            aged[2] / aged_lum,
        ];
        let tg = p.tint_gradient;
        img.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let a = (tg * (0.5 + 0.6 * g1.data[i])).clamp(0.0, 0.3);
                let inv = 1.0 - a;
                let mul2 = 1.0 + 0.25 * tg * g2.data[i];
                px[0] *= (inv + aged_norm[0] * a) * mul2;
                px[1] *= (inv + aged_norm[1] * a) * mul2;
                px[2] *= (inv + aged_norm[2] * a) * mul2;
            });
    }

    let aged_max = aged[0].max(aged[1]).max(aged[2]).max(1e-3);
    let aged_m = [aged[0] / aged_max, aged[1] / aged_max, aged[2] / aged_max];

    if p.toning > 0.0 {
        let n1 = smooth_noise(h, w, (3.0 * ppmm).max(1.0), (1.0, 1.0), &mut rng);
        let n2 = smooth_noise(h, w, (12.0 * ppmm).max(1.0), (1.0, 1.0), &mut rng);
        let n3 = smooth_noise(h, w, (40.0 * ppmm).max(1.0), (1.0, 1.0), &mut rng);
        let toning = p.toning;
        img.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let tn = 0.6 * n1.data[i] + 0.5 * n2.data[i] + 0.4 * n3.data[i];
                let a = (toning * (tn - 0.2).max(0.0)).clamp(0.0, 0.8);
                let inv = 1.0 - a;
                px[0] *= inv + aged_m[0] * a;
                px[1] *= inv + aged_m[1] * a;
                px[2] *= inv + aged_m[2] * a;
            });
    }

    let mut tex: Option<RgbImg> = None;
    if let Some(ref bank_ref) = bank {
        if mix > 0.0 {
            let mut t = quilt_bank(bank_ref, h, w, &mut rng, ppmm);
            if has_octaves {
                let low = gaussian_filter_rgb(&t, 1.5, 1.5, BorderMode::Reflect);
                t.data
                    .par_iter_mut()
                    .zip(low.data.par_iter())
                    .for_each(|(tv, &lv)| {
                        *tv -= lv;
                    });
            }
            let scale_t = mix * if has_octaves { p.fine_texture } else { 1.0 };
            t.data.par_iter_mut().for_each(|tv| {
                *tv *= scale_t;
            });
            if !with_texture {
                img.data
                    .par_iter_mut()
                    .zip(t.data.par_iter())
                    .for_each(|(pv, &tv)| {
                        *pv *= 1.0 + tv;
                    });
            } else {
                tex = Some(t);
            }
        }
    }

    if !block && p.edge_yellowing > 0.0 {
        let d = edge_distance_mm(h, w, ppmm, &mut rng, 0.6);
        let en = smooth_noise(h, w, 3.0 * ppmm, (1.0, 1.0), &mut rng);
        let ey = p.edge_yellowing;
        let inv_mm = 1.0 / p.edge_yellowing_mm.max(0.1);
        img.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let arg = -d.data[i] * inv_mm;
                if arg >= -12.0 {
                    let e = (ey * arg.exp() * (0.8 + 0.2 * en.data[i])).clamp(0.0, 1.0);
                    let inv = 1.0 - e;
                    px[0] *= inv + aged_m[0] * e;
                    px[1] *= inv + aged_m[1] * e;
                    px[2] *= inv + aged_m[2] * e;
                }
            });
    }

    if p.foxing > 0.0 {
        apply_foxing(&mut img, ppmm, p, &mut rng);
    }

    if let Some(rev) = reverse {
        if p.show_through > 0.0 {
            let rv_resized;
            let rv_ref: &GrayImg = if rev.w != w || rev.h != h {
                rv_resized = resize_bilinear_gray(rev, w, h);
                &rv_resized
            } else {
                rev
            };
            let s = (p.show_through_mm * ppmm).max(0.3);
            let rv_blur = gaussian_filter_gray(rv_ref, s, s, BorderMode::Reflect);
            let sn = smooth_noise(h, w, (15.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
            let st = p.show_through;
            img.data
                .par_chunks_exact_mut(3)
                .enumerate()
                .for_each(|(i, px)| {
                    let rval = rv_blur.data[i] * (1.0 + 0.45 * sn.data[i]).clamp(0.2, 1.8);
                    let mul = 1.0 - st * rval;
                    px[0] *= mul;
                    px[1] *= mul;
                    px[2] *= mul;
                });
        }
    }

    if !block && p.edge_wear > 0.0 {
        let d = edge_distance_mm(h, w, ppmm, &mut rng, 1.2);
        let wn = smooth_noise(h, w, 0.6 * ppmm, (1.0, 1.0), &mut rng);
        let ew = p.edge_wear;
        img.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let arg = -d.data[i] * (1.0 / 1.2);
                if arg >= -12.0 {
                    let wear = (ew * arg.exp() * (0.6 + 0.6 * wn.data[i]).clamp(0.0, 1.5))
                        .clamp(0.0, 1.0);
                    let mul = 1.0 - 0.35 * wear;
                    px[0] *= mul;
                    px[1] *= mul;
                    px[2] *= mul;
                }
            });
    }

    if !block && p.creases > 0 {
        let lines = crease_lines(h, w, p.creases as usize, &mut rng);
        let inv_ppmm = 1.0 / ppmm.max(1e-6);
        let s = p.crease_strength;
        for ((x0, y0), (x1, y1)) in lines {
            let dx = x1 - x0;
            let dy = y1 - y0;
            let inv_norm = 1.0 / (dx.hypot(dy) + 1e-9);
            let cn = smooth_noise(h, w, 0.5 * ppmm, (1.0, 1.0), &mut rng);
            relief
                .data
                .par_chunks_exact_mut(w)
                .zip(img.data.par_chunks_exact_mut(w * 3))
                .enumerate()
                .for_each(|(y, (rel_row, img_row))| {
                    let yf = y as f32;
                    let cn_row = cn.row(y);
                    for x in 0..w {
                        let xf = x as f32;
                        let dist = ((xf - x0) * dy - (yf - y0) * dx) * inv_norm * inv_ppmm;
                        let r_arg = -dist.abs() * (1.0 / 2.5);
                        if r_arg >= -12.0 {
                            rel_row[x] += s * r_arg.exp();
                            let d_fold = dist * (1.0 / 0.12);
                            let f_arg = -(d_fold * d_fold);
                            if f_arg >= -12.0 {
                                let pale = 1.0
                                    + 0.06
                                        * s
                                        * f_arg.exp()
                                        * (0.5 + 0.5 * cn_row[x].clamp(-1.0, 1.0));
                                let p3 = x * 3;
                                img_row[p3] *= pale;
                                img_row[p3 + 1] *= pale;
                                img_row[p3 + 2] *= pale;
                            }
                        }
                    }
                });
        }
    }

    img.data.par_iter_mut().for_each(|v| {
        *v = v.clamp(0.0, 1.2);
    });

    Ok((img, relief, if with_texture { tex } else { None }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dog_and_synth_measure_bands() {
        let h = 160;
        let w = 160;
        let ppmm = 10.0;
        let mut rng = rng_for(7, "test_bands");
        let sigmas_mm = [0.1, 0.2, 0.4];
        let amps = [0.02, 0.03, 0.04];
        let field = synth_bands(h, w, ppmm, &sigmas_mm, &amps, &mut rng);
        assert_eq!((field.w, field.h), (w, h));
        let bare = vec![true; w * h];
        let sigmas_px: Vec<f32> = sigmas_mm.iter().map(|&s| s * ppmm).collect();
        let measured = measure_bands(&field, &bare, &sigmas_px, 100);
        assert_eq!(measured.len(), 3);
        for (m, &target) in measured.iter().zip(amps.iter()) {
            let val = m.expect("band should be measurable");
            assert!(
                val > (target as f64) * 0.4 && val < (target as f64) * 2.5,
                "measured={val}, target={target}"
            );
        }
    }

    #[test]
    fn test_measure_inclusions_detects_specks() {
        let ppmm = 12.0;
        let w = 220;
        let h = 220;
        let mut lrel = GrayImg::filled(w, h, 1.0);
        // Place isolated 2x2 (~0.17 mm) dark specks and light flecks well inside the border
        for &(cx, cy) in &[(60, 60), (140, 80), (100, 150)] {
            for dy in 0..2 {
                for dx in 0..2 {
                    lrel.set(cx + dx, cy + dy, 0.75);
                }
            }
        }
        for &(cx, cy) in &[(70, 130), (150, 140)] {
            for dy in 0..2 {
                for dx in 0..2 {
                    lrel.set(cx + dx, cy + dy, 1.20);
                }
            }
        }
        let bare = vec![true; w * h];
        let res = measure_inclusions(&lrel, &bare, ppmm).expect("should have enough bare area");
        assert!(res.area_cm2 >= 2.0);
        assert!(res.dark_per_cm2 > 0.0, "expected dark specks, got {:?}", res);
        assert!(res.light_per_cm2 > 0.0, "expected light flecks, got {:?}", res);
        assert!(res.dark_contrast.unwrap_or(0.0) > 0.05);
    }

    #[test]
    fn test_measure_bands_semigroup_parity() {
        let w = 420;
        let h = 420;
        let mut rng = rng_for(19, "parity_bands");
        let mut rel = GrayImg::zeros(w, h);
        for v in &mut rel.data {
            *v = rand_normal(&mut rng) * 0.05;
        }
        // Add low-frequency smooth variation so large octaves have strong signal
        let low = smooth_noise(h, w, 14.0, (1.0, 1.0), &mut rng);
        for (dst, &lv) in rel.data.iter_mut().zip(low.data.iter()) {
            *dst += 0.04 * lv;
        }
        let mut bare = vec![true; w * h];
        // Punch a small ink hole near a corner
        for y in 20..35 {
            for x in 20..40 {
                bare[y * w + x] = false;
            }
        }

        let got = measure_bands(&rel, &bare, &OCTAVE_SIGMA_PX, 100);

        // Naive reference using direct dog(&r, s) + binary_erosion_iter
        let r_masked = GrayImg {
            w,
            h,
            data: rel
                .data
                .iter()
                .zip(bare.iter())
                .map(|(&v, &b)| if b { v } else { 0.0 })
                .collect(),
        };
        let bare_f = GrayImg {
            w,
            h,
            data: bare.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect(),
        };
        let wf = gaussian_filter_gray(&bare_f, 3.0, 3.0, BorderMode::Reflect);
        let rf = gaussian_filter_gray(&r_masked, 3.0, 3.0, BorderMode::Reflect);
        let r = GrayImg {
            w,
            h,
            data: (0..(w * h))
                .map(|i| {
                    if bare[i] {
                        rel.data[i]
                    } else {
                        rf.data[i] / wf.data[i].max(1e-3)
                    }
                })
                .collect(),
        };
        for (idx, &s) in OCTAVE_SIGMA_PX.iter().enumerate() {
            let rad = ((2.5 * 2.0 * s).ceil() as isize).max(0) as usize + 1;
            let eroded;
            let ok: &[bool] = if rad > 1 {
                eroded = binary_erosion_iter(&bare, w, h, rad.min(200));
                &eroded
            } else {
                &bare
            };
            let cnt = ok.iter().filter(|&&b| b).count();
            if cnt < 100 {
                assert!(got[idx].is_none());
                continue;
            }
            let b = dog(&r, s);
            let mut sum = 0.0_f64;
            let mut sum2 = 0.0_f64;
            for (&v, &m) in b.data.iter().zip(ok.iter()) {
                if m {
                    let vf = v as f64;
                    sum += vf;
                    sum2 += vf * vf;
                }
            }
            let mean = sum / cnt as f64;
            let expected = (sum2 / cnt as f64 - mean * mean).max(0.0).sqrt();
            let actual = got[idx].expect("expected Some");
            let rel_err = (actual - expected).abs() / expected.max(1e-9);
            assert!(
                rel_err < 1e-3,
                "octave s={s}: actual={actual}, expected={expected}, rel_err={rel_err}"
            );
        }
    }

    #[test]
    fn test_render_paper_all_features_and_bank() {
        let p = PaperParams {
            yellowing: 0.25,
            mottle: 0.03,
            grain: 0.02,
            octave_amp: vec![0.01, 0.015, 0.01, 0.0, 0.0, 0.0, 0.0],
            fibres: 0.2,
            fibre_contrast: 0.04,
            specks: 5.0,
            flecks: 3.0,
            shives: 1.0,
            hairs: 2.0,
            tint_gradient: 0.15,
            toning: 0.1,
            edge_yellowing: 0.2,
            foxing: 0.5,
            show_through: 0.1,
            edge_wear: 0.2,
            creases: 2,
            crease_strength: 0.3,
            ..Default::default()
        };

        let rev = GrayImg::filled(128, 128, 0.2);
        let (img, relief, tex) =
            render_paper(128, 128, 8.0, &p, 42, Some(&rev), false, false).unwrap();
        assert_eq!((img.w, img.h), (128, 128));
        assert!(tex.is_none());
        assert!(relief.max() > 0.0);
        assert!(img.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.2));

        // Test texture bank quilting + caching
        let pb = PaperParams {
            texture_bank: Some("science-mechanics-1960-backpage".to_string()),
            texture_bank_mix: 1.0,
            octave_amp: vec![0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        let (img2, _rel2, tex2) =
            render_paper(128, 128, 8.0, &pb, 42, None, true, true).unwrap();
        assert_eq!((img2.w, img2.h), (128, 128));
        let t = tex2.expect("expected returned exemplar texture");
        assert_eq!((t.w, t.h), (128, 128));
        assert!(t.data.iter().any(|&v| v.abs() > 1e-5));
    }

    #[test]
    fn test_quilt_bank_orientations_and_determinism() {
        // Construct asymmetric 16x16 patches so every flip/rot90 orientation is distinct.
        let mut patches = Vec::new();
        for p_idx in 0..3 {
            let mut img = RgbImg::zeros(16, 16);
            for y in 0..16 {
                for x in 0..16 {
                    let r = (x as f32 / 15.0) * 0.2 - 0.1 + p_idx as f32 * 0.01;
                    let g = (y as f32 / 15.0) * 0.2 - 0.1;
                    let b = ((x + 2 * y) as f32 / 45.0) * 0.2 - 0.1;
                    img.set(x, y, [r, g, b]);
                }
            }
            patches.push(img);
        }
        let bank = TextureBank {
            patches,
            ppmm: Some(10.0),
        };
        let mut rng1 = rng_for(123, "quilt_test");
        let mut rng2 = rng_for(123, "quilt_test");
        // Exercise both native scale and Lanczos-resized scale
        let q1 = quilt_bank(&bank, 70, 90, &mut rng1, 10.0);
        let q2 = quilt_bank(&bank, 70, 90, &mut rng2, 10.0);
        assert_eq!(q1.data, q2.data);
        assert!(q1.data.iter().all(|v| v.is_finite()));
        assert!(q1.data.iter().any(|&v| v.abs() > 1e-3));

        let mut rng3 = rng_for(456, "quilt_resize");
        let qr = quilt_bank(&bank, 70, 90, &mut rng3, 15.0);
        assert_eq!((qr.w, qr.h), (90, 70));
        assert!(qr.data.iter().all(|v| v.is_finite()));
        assert!(qr.data.iter().any(|&v| v.abs() > 1e-3));
    }
}
