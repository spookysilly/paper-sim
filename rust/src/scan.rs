//! Scan stage: page geometry on the scanner (skew, curl towards the gutter),
//! lighting falloff, gutter shadow, light blotch, CCD banding, edge shade, fold
//! relief shading, optics blur / focus variation, sharpening, white balance,
//! exemplar texture overlay, levels, sensor noise, grayscale collapse, and JPEG.

use std::sync::OnceLock;

use rand::Rng;
use rayon::prelude::*;

use crate::img::{
    gaussian_filter_gray, gaussian_filter_rgb, gradient_gray, jpeg_roundtrip, luminance_rgb,
    rng_for, smooth_noise, BorderMode, GrayImg, RgbImg,
};
use crate::model::ScanParams;

const SRGB_LUT_N: usize = 4096;

/// 4096-entry LUT for `1.055 * a^(1/2.4) - 0.055`, indexed by `u = a.sqrt()` on `[0.0, 1.0]`
/// so the high-curvature region near `0.0031308` is densely sampled (max error `< 4e-8`).
fn linear_to_srgb_lut() -> &'static [f32; SRGB_LUT_N + 1] {
    static LUT: OnceLock<Box<[f32; SRGB_LUT_N + 1]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = Box::new([0.0f32; SRGB_LUT_N + 1]);
        for (i, slot) in arr.iter_mut().enumerate() {
            let u = (i as f64) / (SRGB_LUT_N as f64);
            let a = u * u;
            *slot = if i == SRGB_LUT_N {
                1.0
            } else {
                (1.055 * a.powf(1.0 / 2.4) - 0.055) as f32
            };
        }
        arr
    })
}

#[inline]
fn fast_linear_to_srgb(v: f32, lut: &[f32; SRGB_LUT_N + 1]) -> f32 {
    let a = v.clamp(0.0, 1.0);
    if a <= 0.0031308 {
        a * 12.92
    } else {
        let pos = a.sqrt() * (SRGB_LUT_N as f32);
        let i = (pos as usize).min(SRGB_LUT_N - 1);
        let frac = pos - (i as f32);
        lut[i] + (lut[i + 1] - lut[i]) * frac
    }
}

#[inline]
fn sample_bilinear_rgb_const(img: &RgbImg, y: f32, x: f32, bg: [f32; 3]) -> [f32; 3] {
    let w = img.w;
    let h = img.h;
    if y < 0.0 || x < 0.0 || y > (h - 1) as f32 || x > (w - 1) as f32 {
        return bg;
    }
    let y0 = (y.floor() as usize).min(h - 1);
    let x0 = (x.floor() as usize).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let fy = y - y0 as f32;
    let fx = x - x0 as f32;

    let i00 = (y0 * w + x0) * 3;
    let i01 = (y0 * w + x1) * 3;
    let i10 = (y1 * w + x0) * 3;
    let i11 = (y1 * w + x1) * 3;
    let d = &img.data;

    let mut rgb = [0.0f32; 3];
    for c in 0..3 {
        let v00 = d[i00 + c];
        let v01 = d[i01 + c];
        let v10 = d[i10 + c];
        let v11 = d[i11 + c];
        let v0 = v00 + (v01 - v00) * fx;
        let v1 = v10 + (v11 - v10) * fx;
        rgb[c] = v0 + (v1 - v0) * fy;
    }
    rgb
}

/// Linear-RGB page -> sRGB float scan (mutating `lin` in place).
///
/// `texture` is the exemplar paper residual as scanned, applied after optics blur
/// (it already carries the original scanner's blur and noise).
#[allow(clippy::too_many_arguments)]
pub fn scan_stage(
    mut lin: RgbImg,
    relief: Option<&GrayImg>,
    p: &ScanParams,
    ppmm: f32,
    seed: i64,
    block: bool,
    enabled: bool,
    texture: Option<&RgbImg>,
    scale: f32,
) -> RgbImg {
    let lut = linear_to_srgb_lut();
    if !enabled {
        match texture {
            None => {
                lin.data
                    .par_iter_mut()
                    .for_each(|l| *l = fast_linear_to_srgb(*l, lut));
            }
            Some(tex) => {
                lin.data
                    .par_iter_mut()
                    .zip(tex.data.par_iter())
                    .for_each(|(l, &t)| *l = fast_linear_to_srgb(*l * (1.0 + t), lut));
            }
        }
        return lin;
    }

    let (h, w) = (lin.h, lin.w);
    if w == 0 || h == 0 {
        return lin;
    }

    let mut rng = rng_for(seed, "scan");
    let mut out = lin;

    if !block {
        let mut light = GrayImg::filled(w, h, 1.0);
        let inv_w = 1.0_f32 / (w as f32);
        let inv_h = 1.0_f32 / (h as f32);

        if p.lighting_falloff > 0.0 {
            let t = p.lighting_angle_deg.to_radians();
            let ct = t.cos();
            let st = t.sin();
            let falloff = p.lighting_falloff;
            light
                .data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    let ny = y as f32 * inv_h - 0.5;
                    let ny2 = ny * ny;
                    for (x, slot) in row.iter_mut().enumerate() {
                        let nx = x as f32 * inv_w - 0.5;
                        let proj = nx * ct - ny * st;
                        let base = (proj + 0.5).max(0.0);
                        let grad = 1.0 - falloff * (base * base.sqrt());
                        let vig = 1.0 - 0.3 * falloff * ((nx * nx + ny2) * 2.0);
                        *slot *= grad * vig;
                    }
                });
        }

        if p.gutter != "none" && p.gutter_depth > 0.0 {
            let is_left = p.gutter == "left";
            let inv_decay = 1.0 / (p.gutter_mm / 3.0).max(0.5);
            let depth = p.gutter_depth;
            let gx: Vec<f32> = (0..w)
                .map(|x| {
                    let d = if is_left {
                        x as f32 / ppmm
                    } else {
                        (w - 1 - x) as f32 / ppmm
                    };
                    1.0 - depth * (-d * inv_decay).exp()
                })
                .collect();
            light.data.par_chunks_exact_mut(w).for_each(|row| {
                for (slot, &gf) in row.iter_mut().zip(gx.iter()) {
                    *slot *= gf;
                }
            });
        }

        if p.light_blotch > 0.0 {
            let lb = smooth_noise(h, w, (25.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
            let amt = p.light_blotch;
            light
                .data
                .par_iter_mut()
                .zip(lb.data.par_iter())
                .for_each(|(l, &v)| {
                    *l *= (1.0 + amt * 0.3 * v).clamp(0.7, 1.2);
                });
            let tint = [0.6_f32, 0.1_f32, -0.7_f32];
            out.data
                .par_chunks_exact_mut(3)
                .zip(lb.data.par_iter())
                .for_each(|(px, &v)| {
                    let s = 0.5 * amt * v;
                    px[0] *= 1.0 + s * tint[0];
                    px[1] *= 1.0 + s * tint[1];
                    px[2] *= 1.0 + s * tint[2];
                });
        }

        if p.banding > 0.0 {
            let col = smooth_noise(1, w, (4.0 * ppmm).max(3.0), (1.0, 1.0), &mut rng);
            let band = p.banding;
            let col_gain: Vec<f32> = col
                .data
                .iter()
                .map(|&v| {
                    let c = v.signum() * (v.abs() - 0.8).max(0.0);
                    1.0 + band * c
                })
                .collect();
            light.data.par_chunks_exact_mut(w).for_each(|row| {
                for (slot, &g) in row.iter_mut().zip(col_gain.iter()) {
                    *slot *= g;
                }
            });
        }

        if p.edge_shade > 0.0 {
            let side: usize = rng.gen_range(0..4);
            let along = smooth_noise(h, w, (25.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
            let es = p.edge_shade;
            let es_mm = p.edge_shade_mm;
            let inv_ppmm = 1.0 / ppmm;
            light
                .data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    let arow = along.row(y);
                    for (x, slot) in row.iter_mut().enumerate() {
                        let d_px = match side {
                            0 => x as f32,
                            1 => (w - 1 - x) as f32,
                            2 => y as f32,
                            _ => (h - 1 - y) as f32,
                        };
                        let d = d_px * inv_ppmm;
                        let denom = (es_mm * (1.0 + 0.3 * arow[x])).max(0.5);
                        let arg = -d / denom;
                        if arg >= -12.0 {
                            *slot *= 1.0 - es * arg.exp();
                        }
                    }
                });
        }

        if let Some(rel) = relief {
            if rel.any_nonzero() {
                let sig = (0.5 * ppmm).max(1.0);
                let blurred = gaussian_filter_gray(rel, sig, sig, BorderMode::Reflect);
                let (gy, gx) = gradient_gray(&blurred);
                light
                    .data
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, slot)| {
                        let shade = ((gx.data[i] * 0.7 - gy.data[i] * 0.7) * ppmm * 2.0)
                            .clamp(-0.25, 0.25);
                        *slot *= 1.0 + shade - 0.05 * rel.data[i];
                    });
            }
        }

        // Apply lighting field to out
        out.data
            .par_chunks_exact_mut(3)
            .zip(light.data.par_iter())
            .for_each(|(px, &l)| {
                px[0] *= l;
                px[1] *= l;
                px[2] *= l;
            });

        // Skew & curl geometric warp
        let do_curl = p.curl_mm > 0.0 && p.gutter != "none";
        if p.skew_deg.abs() > 1e-3 || do_curl {
            let t = p.skew_deg.to_radians();
            let ct = t.cos();
            let st = t.sin();
            let cx = w as f32 * 0.5;
            let cy = h as f32 * 0.5;
            let inv_cy = if cy > 1e-6 { 1.0 / cy } else { 0.0 };
            let is_left = p.gutter == "left";
            let curl_amp = p.curl_mm * ppmm;
            let inv_gutter = 1.0 / p.gutter_mm.max(1.0);
            let inv_ppmm = 1.0 / ppmm;
            let bg = [0.93_f32, 0.93_f32, 0.92_f32];
            let wm1 = (w - 1) as f32;

            let mut warped = vec![0.0f32; w * h * 3];
            warped
                .par_chunks_exact_mut(w * 3)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let ys = y as f32 - cy;
                    for x in 0..w {
                        let xs = x as f32 - cx;
                        let mut xf = cx + xs * ct - ys * st;
                        let mut yf = cy + xs * st + ys * ct;
                        if do_curl {
                            let d = if is_left {
                                xf * inv_ppmm
                            } else {
                                (wm1 - xf) * inv_ppmm
                            };
                            let bend = curl_amp * (-d * inv_gutter).exp();
                            yf = yf - bend * (yf - cy) * inv_cy * 0.5 - bend * 0.5;
                            xf += if is_left { bend * 0.15 } else { -bend * 0.15 };
                        }
                        let rgb = sample_bilinear_rgb_const(&out, yf, xf, bg);
                        let p3 = x * 3;
                        dst_row[p3] = rgb[0];
                        dst_row[p3 + 1] = rgb[1];
                        dst_row[p3 + 2] = rgb[2];
                    }
                });
            out = RgbImg { w, h, data: warped };
        }
    }

    // Optics blur (with optional spatially varying focus)
    let sb = p.blur_um / 1000.0 * ppmm;
    if sb > 0.15 && p.focus_variation > 0.0 && !block {
        let s_lo = (sb * (1.0 - 0.45 * p.focus_variation)).max(0.15);
        let s_hi = sb * (1.0 + 0.9 * p.focus_variation);
        let lo = gaussian_filter_rgb(&out, s_lo, s_lo, BorderMode::Reflect);
        let hi = gaussian_filter_rgb(&out, s_hi, s_hi, BorderMode::Reflect);
        let f_noise = smooth_noise(h, w, (45.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
        out.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let f = (0.5 + 0.6 * f_noise.data[i]).clamp(0.0, 1.0);
                let omf = 1.0 - f;
                let base = i * 3;
                px[0] = lo.data[base] * omf + hi.data[base] * f;
                px[1] = lo.data[base + 1] * omf + hi.data[base + 1] * f;
                px[2] = lo.data[base + 2] * omf + hi.data[base + 2] * f;
            });
    } else if sb > 0.15 {
        out = gaussian_filter_rgb(&out, sb, sb, BorderMode::Reflect);
    }

    // Unsharp mask sharpening
    if p.sharpen > 0.0 {
        let r = (p.sharpen_um / 1000.0 * ppmm).max(0.6);
        let blurred = gaussian_filter_rgb(&out, r, r, BorderMode::Reflect);
        let sh = p.sharpen;
        out.data
            .par_iter_mut()
            .zip(blurred.data.par_iter())
            .for_each(|(v, &b)| {
                *v = (*v + sh * (*v - b)).clamp(0.0, 1.2);
            });
    }

    // White balance per-channel gain
    let wb = p.white_balance;
    if (wb[0] - 1.0).abs() > 1e-4 || (wb[1] - 1.0).abs() > 1e-4 || (wb[2] - 1.0).abs() > 1e-4 {
        out.data.par_chunks_exact_mut(3).for_each(|px| {
            px[0] *= wb[0];
            px[1] *= wb[1];
            px[2] *= wb[2];
        });
    }

    // Apply exemplar paper texture AFTER optics blur & white balance
    if let Some(tex) = texture {
        out.data
            .par_iter_mut()
            .zip(tex.data.par_iter())
            .for_each(|(v, &t)| {
                *v *= 1.0 + t;
            });
    }

    // Linear -> sRGB and black/white level stretch (in-place)
    let blk = p.black_level;
    let span = p.white_level - p.black_level;
    out.data
        .par_iter_mut()
        .for_each(|l| *l = blk + span * fast_linear_to_srgb(*l, lut));

    // Scanner sensor noise (luma + optional chroma)
    if p.noise > 0.0 {
        let nscale = scale.clamp(0.05, 1.0);
        let n_img = smooth_noise(h, w, p.noise_px * 0.6, (1.0, 1.0), &mut rng);
        let luma_amp = p.noise * nscale;
        if p.chroma_noise > 0.0 && !p.grey {
            let c0 = smooth_noise(h, w, p.noise_px * 0.8, (1.0, 1.0), &mut rng);
            let c1 = smooth_noise(h, w, p.noise_px * 0.8, (1.0, 1.0), &mut rng);
            let c2 = smooth_noise(h, w, p.noise_px * 0.8, (1.0, 1.0), &mut rng);
            let chroma_amp = p.noise * p.chroma_noise * nscale;
            out.data
                .par_chunks_exact_mut(3)
                .enumerate()
                .for_each(|(i, px)| {
                    let ln = n_img.data[i] * luma_amp;
                    let r = c0.data[i];
                    let g = c1.data[i];
                    let b = c2.data[i];
                    let m = (r + g + b) * (1.0 / 3.0);
                    px[0] += ln + (r - m) * chroma_amp;
                    px[1] += ln + (g - m) * chroma_amp;
                    px[2] += ln + (b - m) * chroma_amp;
                });
        } else {
            out.data
                .par_chunks_exact_mut(3)
                .zip(n_img.data.par_iter())
                .for_each(|(px, &n)| {
                    let ln = n * luma_amp;
                    px[0] += ln;
                    px[1] += ln;
                    px[2] += ln;
                });
        }
    }

    // Optional grayscale collapse + clamp [0, 1]
    if p.grey {
        out.data.par_chunks_exact_mut(3).for_each(|px| {
            let g = luminance_rgb([
                px[0].clamp(0.0, 1.0),
                px[1].clamp(0.0, 1.0),
                px[2].clamp(0.0, 1.0),
            ])
            .clamp(0.0, 1.0);
            px[0] = g;
            px[1] = g;
            px[2] = g;
        });
    } else {
        out.data.par_iter_mut().for_each(|x| *x = x.clamp(0.0, 1.0));
    }

    if p.jpeg_quality > 0 {
        let q = p.jpeg_quality.clamp(1, 100) as u8;
        out = jpeg_roundtrip(&out, q, p.grey);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::img::linear_to_srgb_val;

    #[test]
    fn test_fast_linear_to_srgb_accuracy() {
        let lut = linear_to_srgb_lut();
        for i in 0..=10_000 {
            let x = (i as f32) / 10_000.0;
            let exact = linear_to_srgb_val(x);
            let approx = fast_linear_to_srgb(x, lut);
            assert!(
                (exact - approx).abs() < 1e-6,
                "x={x}: exact={exact}, approx={approx}"
            );
        }
        assert_eq!(fast_linear_to_srgb(-0.1, lut), 0.0);
        assert_eq!(fast_linear_to_srgb(1.5, lut), 1.0);
    }

    #[test]
    fn test_scan_disabled_passthrough() {
        let lin = RgbImg::filled(16, 16, [0.5, 0.25, 0.1]);
        let p = ScanParams::default();
        let out = scan_stage(lin, None, &p, 11.8, 0, true, false, None, 1.0);
        let px = out.get(8, 8);
        assert!((px[0] - linear_to_srgb_val(0.5)).abs() < 1e-6);
        assert!((px[1] - linear_to_srgb_val(0.25)).abs() < 1e-6);
        assert!((px[2] - linear_to_srgb_val(0.1)).abs() < 1e-6);
    }

    #[test]
    fn test_scan_block_and_full_page() {
        let lin = RgbImg::filled(64, 64, [0.8, 0.78, 0.72]);
        let p = ScanParams {
            skew_deg: 0.5,
            gutter: "left".to_string(),
            gutter_depth: 0.2,
            curl_mm: 1.0,
            light_blotch: 0.1,
            banding: 0.05,
            edge_shade: 0.1,
            focus_variation: 0.3,
            sharpen: 0.15,
            jpeg_quality: 85,
            ..Default::default()
        };

        let out = scan_stage(lin, None, &p, 11.8, 42, false, true, None, 1.0);
        assert_eq!((out.w, out.h), (64, 64));
        assert!(out.data.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }
}
