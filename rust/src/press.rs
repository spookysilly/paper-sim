//! Press stage: halftone screening (AM with per-ink angle and dot shape, or FM),
//! the dot-gain curve, and the ink-on-paper Murray-Davies transmittance model
//! with misregistration, slur, uneven density, ink grain, and starvation streaks.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use rand::Rng;
use rayon::prelude::*;

use crate::img::{
    gaussian_filter_1d, gaussian_filter_gray, rand_normal, rng_for, shift_gray, smooth_noise,
    srgb_to_linear_val, BorderMode, GrayImg, RgbImg,
};
use crate::model::PressStageParams;

/// Printing order (black last).
pub const INK_ORDER: [&str; 5] = ["Y", "M", "C", "S", "K"];
/// Below this period (px), even scanner-softened screen texture is invisible: continuous tone.
pub const MIN_SCREEN_PERIOD_PX: f32 = 1.0;
/// Below this period (px), the scan cannot resolve individual dots; lens optics soften it.
pub const FINE_SCREEN_PERIOD_PX: f32 = 2.5;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SpotShape {
    Round,
    Elliptical,
    Square,
    Line,
}

impl SpotShape {
    #[inline]
    fn from_str(s: &str) -> Self {
        match s {
            "line" => Self::Line,
            "elliptical" => Self::Elliptical,
            "square" => Self::Square,
            _ => Self::Round,
        }
    }
}

const COS_LUT_N: usize = 2048;

fn cos_lut() -> &'static [f32; COS_LUT_N + 1] {
    static LUT: OnceLock<Box<[f32; COS_LUT_N + 1]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = Box::new([0.0f32; COS_LUT_N + 1]);
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = (std::f64::consts::TAU * (i as f64) / (COS_LUT_N as f64)).cos() as f32;
        }
        arr[COS_LUT_N] = arr[0];
        arr
    })
}

#[inline]
fn fast_cos_tau(x: f32, lut: &[f32; COS_LUT_N + 1]) -> f32 {
    let t = x - x.floor();
    let pos = t * (COS_LUT_N as f32);
    let i = (pos as usize).min(COS_LUT_N - 1);
    let frac = pos - (i as f32);
    lut[i] + (lut[i + 1] - lut[i]) * frac
}

#[inline]
fn raw_spot(u: f32, v: f32, shape: SpotShape) -> f32 {
    const TAU: f32 = std::f32::consts::TAU;
    match shape {
        SpotShape::Line => 0.5 - 0.5 * (TAU * u).cos(),
        SpotShape::Elliptical => 0.5 - (0.62 * (TAU * u).cos() + 0.38 * (TAU * v).cos()) * 0.5,
        SpotShape::Square => {
            let fu = ((u + 0.5).rem_euclid(1.0) - 0.5).abs();
            let fv = ((v + 0.5).rem_euclid(1.0) - 0.5).abs();
            fu.max(fv) * 2.0
        }
        SpotShape::Round => 0.5 - 0.25 * ((TAU * u).cos() + (TAU * v).cos()),
    }
}

#[inline]
fn raw_spot_fast(u: f32, v: f32, shape: SpotShape, lut: &[f32; COS_LUT_N + 1]) -> f32 {
    match shape {
        SpotShape::Line => 0.5 - 0.5 * fast_cos_tau(u, lut),
        SpotShape::Elliptical => {
            0.5 - (0.62 * fast_cos_tau(u, lut) + 0.38 * fast_cos_tau(v, lut)) * 0.5
        }
        SpotShape::Square => {
            let u5 = u + 0.5;
            let v5 = v + 0.5;
            let fu = (u5 - u5.floor() - 0.5).abs();
            let fv = (v5 - v5.floor() - 0.5).abs();
            fu.max(fv) * 2.0
        }
        SpotShape::Round => 0.5 - 0.25 * (fast_cos_tau(u, lut) + fast_cos_tau(v, lut)),
    }
}

fn build_cdf_table(shape: SpotShape) -> Vec<f32> {
    const N: usize = 512;
    let mut vals = Vec::with_capacity(N * N);
    let inv_n = 1.0_f32 / (N as f32);
    for iy in 0..N {
        let u = (iy as f32 + 0.5) * inv_n;
        for ix in 0..N {
            let v = (ix as f32 + 0.5) * inv_n;
            vals.push(raw_spot(u, v, shape));
        }
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    vals.into_iter().step_by(64).collect() // 4096 quantiles
}

fn cdf_table(shape: SpotShape) -> &'static [f32] {
    static ROUND: OnceLock<Vec<f32>> = OnceLock::new();
    static ELLIPTICAL: OnceLock<Vec<f32>> = OnceLock::new();
    static SQUARE: OnceLock<Vec<f32>> = OnceLock::new();
    static LINE: OnceLock<Vec<f32>> = OnceLock::new();
    match shape {
        SpotShape::Round => ROUND.get_or_init(|| build_cdf_table(SpotShape::Round)),
        SpotShape::Elliptical => ELLIPTICAL.get_or_init(|| build_cdf_table(SpotShape::Elliptical)),
        SpotShape::Square => SQUARE.get_or_init(|| build_cdf_table(SpotShape::Square)),
        SpotShape::Line => LINE.get_or_init(|| build_cdf_table(SpotShape::Line)),
    }
}

/// Inverse CDF of the spot function: raw-spot threshold that prints dot area `c`.
#[inline]
fn area_to_threshold_val(c: f32, q: &[f32]) -> f32 {
    let last = q.len() - 1;
    let pos = c.clamp(0.0, 1.0) * (last as f32);
    let i0 = (pos as usize).min(last);
    let i1 = (i0 + 1).min(last);
    let frac = pos - (i0 as f32);
    q[i0] + (q[i1] - q[i0]) * frac
}

/// Raw-spot threshold map for coverage map `c` (inverse CDF of `shape`).
pub fn area_to_threshold(c: &GrayImg, shape: &str) -> GrayImg {
    let q = cdf_table(SpotShape::from_str(shape));
    let data: Vec<f32> = c
        .data
        .par_iter()
        .map(|&v| area_to_threshold_val(v, q))
        .collect();
    GrayImg {
        w: c.w,
        h: c.h,
        data,
    }
}

/// Tone value increase peaking at 50%: `c + gain * 4 * c * (1 - c)`, clamped to `[0, 1]`.
pub fn dot_gain_curve(c: &GrayImg, gain: f32) -> GrayImg {
    if gain == 0.0 {
        return c.clone();
    }
    let data: Vec<f32> = c
        .data
        .par_iter()
        .map(|&v| (v + gain * 4.0 * v * (1.0 - v)).clamp(0.0, 1.0))
        .collect();
    GrayImg {
        w: c.w,
        h: c.h,
        data,
    }
}

/// Pre-distort coverage so that `dot_gain_curve` brings it back by `amount` (`0..=1`),
/// using the exact inverse quadratic.
pub fn compensate_gain(c: &GrayImg, gain: f32, amount: f32) -> GrayImg {
    let g = gain * amount;
    if g <= 1e-6 {
        return c.clone();
    }
    let a = 1.0 + 4.0 * g;
    let a2 = a * a;
    let inv_8g = 1.0 / (8.0 * g);
    let data: Vec<f32> = c
        .data
        .par_iter()
        .map(|&v| {
            let vc = v.clamp(0.0, 1.0);
            let disc = (a2 - 16.0 * g * vc).max(0.0);
            ((a - disc.sqrt()) * inv_8g).clamp(0.0, 1.0)
        })
        .collect();
    GrayImg {
        w: c.w,
        h: c.h,
        data,
    }
}

/// Coverage as the plate and press render it before screening: dot-to-dot size jitter,
/// highlight dot dropout below `min_dot`, shadow plugging above `1 - plug`.
pub fn shape_dots(
    cov: &GrayImg,
    period_px: f32,
    seed: i64,
    ink: &str,
    min_dot: f32,
    plug: f32,
    dot_noise: f32,
) -> GrayImg {
    let (h, w) = (cov.h, cov.w);
    let mut rng = rng_for(seed, &format!("dotshape{ink}"));

    let noise = if dot_noise > 0.0 {
        let n0 = smooth_noise(h, w, (0.45 * period_px).max(0.5), (1.0, 1.0), &mut rng);
        let n1 = smooth_noise(h, w, (3.0 * period_px).max(1.0), (1.0, 1.0), &mut rng);
        let n2 = smooth_noise(h, w, (12.0 * period_px).max(1.0), (1.0, 1.0), &mut rng);
        let combined: Vec<f32> = n0
            .data
            .par_iter()
            .zip(n1.data.par_iter())
            .zip(n2.data.par_iter())
            .map(|((&a, &b), &c)| 0.35 * a + 0.8 * b + 0.5 * c)
            .collect();
        let img_n = GrayImg {
            w,
            h,
            data: combined,
        };
        let inv_std = 1.0 / img_n.std().max(1e-6);
        let norm: Vec<f32> = img_n
            .data
            .par_iter()
            .map(|&v| (v * inv_std).clamp(-2.0, 2.0))
            .collect();
        Some(norm)
    } else {
        None
    };

    let data: Vec<f32> = cov
        .data
        .par_iter()
        .enumerate()
        .map(|(i, &orig)| {
            if orig <= 0.0 {
                return 0.0;
            }
            let mut c = orig;
            if let Some(ref n) = noise {
                c += dot_noise * n[i] * (c * (1.0 - c)).clamp(0.0, 0.25).sqrt();
            }
            if min_dot > 0.0 && c < min_dot {
                let lo = ((c - 0.45 * min_dot) / (0.55 * min_dot)).clamp(0.0, 1.0);
                c *= lo;
            }
            if plug > 0.0 && (1.0 - c) < plug {
                let hi = ((1.0 - c - 0.45 * plug) / (0.55 * plug)).clamp(0.0, 1.0);
                c = 1.0 - (1.0 - c) * hi;
            }
            c.clamp(0.0, 1.0)
        })
        .collect();

    GrayImg { w, h, data }
}

/// Supersampling factor for AM screening at `period_px`.
#[inline]
pub fn supersample_for(period_px: f32) -> usize {
    (10.0 / period_px.max(0.5)).ceil().clamp(2.0, 5.0) as usize
}

/// Pre-sampling optics blur (in page px).
#[inline]
pub fn optics_sigma(period_px: f32) -> f32 {
    if period_px >= FINE_SCREEN_PERIOD_PX {
        0.3
    } else {
        (0.3 * period_px).max(0.3)
    }
}

/// Options for [`screen`].
#[derive(Clone, Debug)]
pub struct ScreenOpts<'a> {
    pub period_px: f32,
    pub angle_deg: f32,
    pub shape: &'a str,
    pub screening: &'a str,
    pub fm_dot_px: f32,
    pub seed: i64,
    pub ink: &'a str,
    pub offset: (f32, f32),
    pub s: Option<usize>,
    pub roughness_px: f32,
    pub min_dot: f32,
    pub plug: f32,
    pub dot_noise: f32,
    pub grid_drift: f32,
    pub gain_variation: f32,
    pub alias: f32,
}

impl Default for ScreenOpts<'static> {
    fn default() -> Self {
        Self {
            period_px: 2.5,
            angle_deg: 45.0,
            shape: "round",
            screening: "am",
            fm_dot_px: 1.0,
            seed: 0,
            ink: "K",
            offset: (0.0, 0.0),
            s: None,
            roughness_px: 0.0,
            min_dot: 0.0,
            plug: 0.0,
            dot_noise: 0.0,
            grid_drift: 0.0,
            gain_variation: 0.0,
            alias: 0.0,
        }
    }
}

fn gaussian_kernel_1d(sigma: f32, truncate: f32) -> Vec<f32> {
    let radius = (truncate * sigma + 0.5) as usize;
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

fn fm_screen(cov: &GrayImg, s: usize, dot_px: f32, seed: i64, ink: &str) -> GrayImg {
    let (h, w) = (cov.h, cov.w);
    let hs = h * s;
    let ws = w * s;
    let len = hs * ws;
    if len == 0 {
        return GrayImg::zeros(w, h);
    }

    let mut rng = rng_for(seed, &format!("fm{ink}"));
    let mut n = GrayImg::zeros(ws, hs);
    for v in &mut n.data {
        *v = rand_normal(&mut rng);
    }
    let sigma = (dot_px * (s as f32) / 2.5).max(0.5);
    let filtered = gaussian_filter_gray(&n, sigma, sigma, BorderMode::Reflect);

    let mut order: Vec<usize> = (0..len).collect();
    order.par_sort_unstable_by(|&a, &b| filtered.data[a].total_cmp(&filtered.data[b]));

    let mut thr = vec![0.0f32; len];
    let inv_len = 1.0_f32 / (len as f32);
    for (rank, &idx) in order.iter().enumerate() {
        thr[idx] = (rank as f32 + 0.5) * inv_len;
    }

    let inv_s2 = 1.0_f32 / ((s * s) as f32);
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let cov_row = cov.row(y);
            let sy0 = y * s;
            for x in 0..w {
                let c = cov_row[x];
                if c <= 0.0 {
                    out_row[x] = 0.0;
                    continue;
                }
                if c >= 1.0 {
                    out_row[x] = 1.0;
                    continue;
                }
                let sx0 = x * s;
                let mut sum = 0.0f32;
                for dy in 0..s {
                    let trow = &thr[(sy0 + dy) * ws..(sy0 + dy + 1) * ws];
                    for dx in 0..s {
                        if c > trow[sx0 + dx] {
                            sum += 1.0;
                        }
                    }
                }
                out_row[x] = sum * inv_s2;
            }
        });

    GrayImg { w, h, data: out }
}

struct StripScratch {
    dots: Vec<f32>,
    horiz: Vec<f32>,
    row_acc: Vec<f32>,
}

/// Halftone a continuous coverage map (`0..=1`), returning the area-averaged printed coverage
/// at the same resolution, restricted to the active `0 < cov < 1` bounding box (+ halo)
/// and parallelized across row strips with Rayon.
pub fn screen(cov: &GrayImg, opts: &ScreenOpts<'_>) -> GrayImg {
    let (h, w) = (cov.h, cov.w);
    if w == 0 || h == 0 {
        return GrayImg::zeros(w, h);
    }

    // Find tight bounding box of active pixels (0 < cov < 1). Pixels with cov <= 0 or cov >= 1
    // are fixed points of gain_variation, shape_dots, and screening.
    let (ax0, ay0, ax1, ay1) = (0..h)
        .into_par_iter()
        .map(|y| {
            let row = cov.row(y);
            let mut lo = w;
            let mut hi = 0usize;
            for (x, &cv) in row.iter().enumerate() {
                if cv > 0.0 && cv < 1.0 {
                    if x < lo {
                        lo = x;
                    }
                    hi = x + 1;
                }
            }
            if lo < hi {
                (lo, y, hi, y + 1)
            } else {
                (w, h, 0, 0)
            }
        })
        .reduce(
            || (w, h, 0, 0),
            |a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)),
        );

    if ax0 >= ax1 || ay0 >= ay1 {
        let data: Vec<f32> = cov
            .data
            .par_iter()
            .map(|&v| if v >= 1.0 { 1.0 } else { 0.0 })
            .collect();
        return GrayImg { w, h, data };
    }

    let is_am_screen = opts.screening != "fm" && opts.period_px >= MIN_SCREEN_PERIOD_PX;
    let (s, kernel, kr, halo_px) = if is_am_screen {
        let s = opts.s.unwrap_or_else(|| supersample_for(opts.period_px));
        let blur_sigma = if s > 1 {
            optics_sigma(opts.period_px) * (1.0 - 0.8 * opts.alias) * (s as f32)
        } else {
            0.0
        };
        let kernel: Vec<f32> = if blur_sigma > 1e-4 {
            gaussian_kernel_1d(blur_sigma, 4.0)
        } else {
            Vec::new()
        };
        let kr = kernel.len() / 2;
        let halo_px = if kr > 0 { kr.div_ceil(s) } else { 0 };
        (s, kernel, kr, halo_px)
    } else {
        (1, Vec::new(), 0, 0)
    };

    let bx0 = ax0.saturating_sub(halo_px);
    let by0 = ay0.saturating_sub(halo_px);
    let bx1 = (ax1 + halo_px).min(w);
    let by1 = (ay1 + halo_px).min(h);
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let is_full = bx0 == 0 && by0 == 0 && bw == w && bh == h;

    let sub_cov: Cow<'_, GrayImg> = if is_full {
        Cow::Borrowed(cov)
    } else {
        let mut sub_data = vec![0.0f32; bw * bh];
        sub_data
            .par_chunks_exact_mut(bw)
            .enumerate()
            .for_each(|(ly, dst_row)| {
                let src_row = cov.row(by0 + ly);
                dst_row.copy_from_slice(&src_row[bx0..bx1]);
            });
        Cow::Owned(GrayImg {
            w: bw,
            h: bh,
            data: sub_data,
        })
    };

    let mut c_owned: Option<GrayImg> = None;

    if opts.gain_variation > 0.0 {
        let mut rng = rng_for(opts.seed, &format!("gainvar{}", opts.ink));
        let gv = smooth_noise(bh, bw, (40.0 * opts.period_px).max(2.0), (1.0, 1.0), &mut rng);
        let src = c_owned.as_ref().unwrap_or(sub_cov.as_ref());
        let gv_amt = opts.gain_variation;
        let data: Vec<f32> = src
            .data
            .par_iter()
            .zip(gv.data.par_iter())
            .map(|(&cv, &g)| (cv + gv_amt * g * 4.0 * cv * (1.0 - cv)).clamp(0.0, 1.0))
            .collect();
        c_owned = Some(GrayImg {
            w: bw,
            h: bh,
            data,
        });
    }

    if opts.dot_noise > 0.0 || opts.min_dot > 0.0 || opts.plug > 0.0 {
        let src = c_owned.as_ref().unwrap_or(sub_cov.as_ref());
        c_owned = Some(shape_dots(
            src,
            opts.period_px,
            opts.seed,
            opts.ink,
            opts.min_dot,
            opts.plug,
            opts.dot_noise,
        ));
    }

    let c_ref: &GrayImg = c_owned.as_ref().unwrap_or(sub_cov.as_ref());

    let blit_sub = |sub: &GrayImg| -> GrayImg {
        let mut out_data: Vec<f32> = cov
            .data
            .par_iter()
            .map(|&v| if v >= 1.0 { 1.0 } else { 0.0 })
            .collect();
        out_data[by0 * w..by1 * w]
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(ly, dst_row)| {
                dst_row[bx0..bx1].copy_from_slice(sub.row(ly));
            });
        GrayImg {
            w,
            h,
            data: out_data,
        }
    };

    if opts.screening == "am" && opts.period_px < MIN_SCREEN_PERIOD_PX {
        return if is_full {
            c_ref.clone()
        } else {
            blit_sub(c_ref)
        };
    }
    if opts.screening == "fm" && opts.fm_dot_px < 0.6 {
        return if is_full {
            c_ref.clone()
        } else {
            blit_sub(c_ref)
        };
    }
    if opts.screening == "fm" {
        let fm_s = opts
            .s
            .unwrap_or_else(|| (3.0 / opts.fm_dot_px.max(0.3)).ceil().clamp(1.0, 4.0) as usize);
        let sub_fm = fm_screen(c_ref, fm_s, opts.fm_dot_px, opts.seed, opts.ink);
        return if is_full { sub_fm } else { blit_sub(&sub_fm) };
    }

    // AM screening (on active sub-region (bw, bh), preserving global phase (bx0, by0))
    let spot_shape = SpotShape::from_str(opts.shape);
    let q = cdf_table(spot_shape);
    let clut = cos_lut();

    // Precompute effective per-pixel threshold (including optional roughness jitter)
    let eff_thr: Vec<f32> = if opts.roughness_px > 0.02 {
        let mut rng = rng_for(opts.seed, &format!("dots{}", opts.ink));
        let rough = smooth_noise(
            bh,
            bw,
            (0.5 * opts.roughness_px).max(0.35),
            (1.0, 1.0),
            &mut rng,
        );
        let scale_r = opts.roughness_px * 2.0 / opts.period_px;
        c_ref
            .data
            .par_iter()
            .zip(rough.data.par_iter())
            .map(|(&cv, &rv)| {
                area_to_threshold_val(cv, q) + rv * scale_r * (cv * 8.0).min(1.0)
            })
            .collect()
    } else {
        c_ref
            .data
            .par_iter()
            .map(|&cv| area_to_threshold_val(cv, q))
            .collect()
    };

    // Optional screen warp (grid_drift)
    let warp: Option<(Vec<f32>, Vec<f32>)> = if opts.grid_drift > 0.0 {
        let mut wr = rng_for(opts.seed, &format!("grid{}", opts.ink));
        let big = (40.0 * opts.period_px).max(2.0);
        let fine = (1.2 * opts.period_px).max(0.6);
        let scale_w = opts.grid_drift * opts.period_px;
        let dx_big = smooth_noise(bh, bw, big, (1.0, 1.0), &mut wr);
        let dx_fine = smooth_noise(bh, bw, fine, (1.0, 1.0), &mut wr);
        let dy_big = smooth_noise(bh, bw, big, (1.0, 1.0), &mut wr);
        let dy_fine = smooth_noise(bh, bw, fine, (1.0, 1.0), &mut wr);
        let dx: Vec<f32> = dx_big
            .data
            .par_iter()
            .zip(dx_fine.data.par_iter())
            .map(|(&a, &b)| scale_w * (0.9 * a + 0.15 * b))
            .collect();
        let dy: Vec<f32> = dy_big
            .data
            .par_iter()
            .zip(dy_fine.data.par_iter())
            .map(|(&a, &b)| scale_w * (0.9 * a + 0.15 * b))
            .collect();
        Some((dx, dy))
    } else {
        None
    };

    let angle_rad = opts.angle_deg.to_radians();
    let ct = angle_rad.cos() / opts.period_px;
    let st = angle_rad.sin() / opts.period_px;
    let (off_x, off_y) = opts.offset;

    // Choose strip height so each Rayon task has good L2 cache locality and plenty of parallelism
    let strip_rows: usize = (65_536 / (bw * s).max(1)).clamp(8, 48);
    let inv_s = 1.0_f32 / (s as f32);
    let inv_s2 = inv_s * inv_s;
    let du_step = inv_s * ct;
    let dv_step = inv_s * st;

    let mut out = vec![0.0f32; w * h];
    if by0 > 0 {
        out[..by0 * w]
            .par_iter_mut()
            .zip(cov.data[..by0 * w].par_iter())
            .for_each(|(dst, &v)| {
                *dst = if v >= 1.0 { 1.0 } else { 0.0 };
            });
    }
    if by1 < h {
        out[by1 * w..]
            .par_iter_mut()
            .zip(cov.data[by1 * w..].par_iter())
            .for_each(|(dst, &v)| {
                *dst = if v >= 1.0 { 1.0 } else { 0.0 };
            });
    }

    out[by0 * w..by1 * w]
        .par_chunks_mut(strip_rows * w)
        .enumerate()
        .for_each_init(
            || StripScratch {
                dots: Vec::new(),
                horiz: Vec::new(),
                row_acc: Vec::new(),
            },
            |scratch, (strip_idx, out_strip)| {
                let ly0 = strip_idx * strip_rows;
                let rows_in_strip = out_strip.len() / w;
                let ly1 = ly0 + rows_in_strip;

                // Find active column bounding box (in local 0..bw coords) where 0 < cov < 1
                let mut x_lo = bw;
                let mut x_hi = 0usize;
                for ly in ly0..ly1 {
                    let crow = c_ref.row(ly);
                    for (lx, &cv) in crow.iter().enumerate() {
                        if cv > 0.0 && cv < 1.0 {
                            if lx < x_lo {
                                x_lo = lx;
                            }
                            if lx + 1 > x_hi {
                                x_hi = lx + 1;
                            }
                        }
                    }
                }

                if x_lo >= x_hi {
                    // Entire strip is solid 0 or 1 in c_ref (post shape_dots/gain_variation)
                    for dy_row in 0..rows_in_strip {
                        let crow = cov.row(by0 + ly0 + dy_row);
                        let cref_row = c_ref.row(ly0 + dy_row);
                        let orow = &mut out_strip[dy_row * w..(dy_row + 1) * w];
                        for (dst, &cv) in orow[..bx0].iter_mut().zip(crow[..bx0].iter()) {
                            *dst = if cv >= 1.0 { 1.0 } else { 0.0 };
                        }
                        for (dst, &cv) in orow[bx0..bx1].iter_mut().zip(cref_row.iter()) {
                            *dst = if cv >= 1.0 { 1.0 } else { 0.0 };
                        }
                        for (dst, &cv) in orow[bx1..].iter_mut().zip(crow[bx1..].iter()) {
                            *dst = if cv >= 1.0 { 1.0 } else { 0.0 };
                        }
                    }
                    return;
                }

                // Fill columns outside [bx0 + x_lo, bx0 + x_hi) immediately:
                // outside [bx0, bx1) from cov (guaranteed 0 or 1), inside [bx0, bx1) from c_ref.
                let gx_lo = bx0 + x_lo;
                let gx_hi = bx0 + x_hi;
                for dy_row in 0..rows_in_strip {
                    let crow = cov.row(by0 + ly0 + dy_row);
                    let cref_row = c_ref.row(ly0 + dy_row);
                    let orow = &mut out_strip[dy_row * w..(dy_row + 1) * w];
                    for (dst, &cv) in orow[..bx0].iter_mut().zip(crow[..bx0].iter()) {
                        *dst = if cv >= 1.0 { 1.0 } else { 0.0 };
                    }
                    for (dst, &cv) in orow[bx0..gx_lo].iter_mut().zip(cref_row[..x_lo].iter()) {
                        *dst = if cv >= 1.0 { 1.0 } else { 0.0 };
                    }
                    for (dst, &cv) in orow[gx_hi..bx1].iter_mut().zip(cref_row[x_hi..].iter()) {
                        *dst = if cv >= 1.0 { 1.0 } else { 0.0 };
                    }
                    for (dst, &cv) in orow[bx1..].iter_mut().zip(crow[bx1..].iter()) {
                        *dst = if cv >= 1.0 { 1.0 } else { 0.0 };
                    }
                }

                let py0 = ly0.saturating_sub(halo_px);
                let py1 = (ly1 + halo_px).min(bh);
                let px0 = x_lo.saturating_sub(halo_px);
                let px1 = (x_hi + halo_px).min(bw);

                let pad_rows = py1 - py0;
                let pad_cols = px1 - px0;
                let sub_h = pad_rows * s;
                let sub_w = pad_cols * s;

                // Step 1: supersampled spot threshold comparison on halo-padded strip
                let dots_len = sub_h * sub_w;
                if scratch.dots.len() < dots_len {
                    scratch.dots.resize(dots_len, 0.0);
                }
                let dots = &mut scratch.dots[..dots_len];

                for py in py0..py1 {
                    let local_py = py - py0;
                    let row_off = py * bw;
                    let gy = by0 + py;
                    for dy_sub in 0..s {
                        let sy_global = gy * s + dy_sub;
                        let yy_base = (sy_global as f32 + 0.5) * inv_s - off_y;
                        let drow = &mut dots[(local_py * s + dy_sub) * sub_w
                            ..(local_py * s + dy_sub + 1) * sub_w];
                        if let Some((ref wdx, ref wdy)) = warp {
                            for px in px0..px1 {
                                let idx = row_off + px;
                                let t_val = eff_thr[idx];
                                let yy = yy_base - wdy[idx];
                                let wx = wdx[idx];
                                let local_sx0 = (px - px0) * s;
                                let sx_global0 = (bx0 + px) * s;
                                let xx0 = (sx_global0 as f32 + 0.5) * inv_s - off_x - wx;
                                let mut u = xx0 * ct - yy * st;
                                let mut v = xx0 * st + yy * ct;
                                for slot in &mut drow[local_sx0..local_sx0 + s] {
                                    *slot = if raw_spot_fast(u, v, spot_shape, clut) < t_val {
                                        1.0
                                    } else {
                                        0.0
                                    };
                                    u += du_step;
                                    v += dv_step;
                                }
                            }
                        } else {
                            let yy_st = yy_base * st;
                            let yy_ct = yy_base * ct;
                            for px in px0..px1 {
                                let t_val = eff_thr[row_off + px];
                                let local_sx0 = (px - px0) * s;
                                let sx_global0 = (bx0 + px) * s;
                                let xx0 = (sx_global0 as f32 + 0.5) * inv_s - off_x;
                                let mut u = xx0 * ct - yy_st;
                                let mut v = xx0 * st + yy_ct;
                                for slot in &mut drow[local_sx0..local_sx0 + s] {
                                    *slot = if raw_spot_fast(u, v, spot_shape, clut) < t_val {
                                        1.0
                                    } else {
                                        0.0
                                    };
                                    u += du_step;
                                    v += dv_step;
                                }
                            }
                        }
                    }
                }

                let active_cols = x_hi - x_lo;
                let active_sub_w = active_cols * s;
                let x_sub_off = (x_lo - px0) * s;
                let y_sub_off = (ly0 - py0) * s;

                if kr > 0 {
                    // Step 2: Horizontal Gaussian blur (BorderMode::Nearest) only over active sub-columns
                    let horiz_len = sub_h * active_sub_w;
                    if scratch.horiz.len() < horiz_len {
                        scratch.horiz.resize(horiz_len, 0.0);
                    }
                    let horiz = &mut scratch.horiz[..horiz_len];
                    let kr_isize = kr as isize;
                    let max_sx = (sub_w - 1) as isize;
                    for sy in 0..sub_h {
                        let srow = &dots[sy * sub_w..(sy + 1) * sub_w];
                        let hrow = &mut horiz[sy * active_sub_w..(sy + 1) * active_sub_w];
                        for (ax, slot) in hrow.iter_mut().enumerate() {
                            let sx = (ax + x_sub_off) as isize;
                            if sx >= kr_isize && sx + kr_isize <= max_sx {
                                let base = (sx - kr_isize) as usize;
                                let mut acc = 0.0f32;
                                for (ki, &kw) in kernel.iter().enumerate() {
                                    acc += kw * srow[base + ki];
                                }
                                *slot = acc;
                            } else {
                                let mut acc = 0.0f32;
                                for (ki, &kw) in kernel.iter().enumerate() {
                                    let ix =
                                        (sx + ki as isize - kr_isize).clamp(0, max_sx) as usize;
                                    acc += kw * srow[ix];
                                }
                                *slot = acc;
                            }
                        }
                    }

                    // Step 3: Fused vertical Gaussian blur (BorderMode::Nearest) + s x s block mean
                    if scratch.row_acc.len() < active_sub_w {
                        scratch.row_acc.resize(active_sub_w, 0.0);
                    }
                    let row_acc = &mut scratch.row_acc[..active_sub_w];
                    let max_sy = (sub_h - 1) as isize;
                    for dy_row in 0..rows_in_strip {
                        let ly = ly0 + dy_row;
                        let crow = c_ref.row(ly);
                        let orow = &mut out_strip[dy_row * w..(dy_row + 1) * w];
                        row_acc.fill(0.0);

                        let sy_base = y_sub_off + dy_row * s;
                        for dy_sub in 0..s {
                            let sy = (sy_base + dy_sub) as isize;
                            for (ki, &kw) in kernel.iter().enumerate() {
                                let iy = (sy + ki as isize - kr_isize).clamp(0, max_sy) as usize;
                                let hrow = &horiz[iy * active_sub_w..(iy + 1) * active_sub_w];
                                for (dst, &src) in row_acc.iter_mut().zip(hrow.iter()) {
                                    *dst += kw * src;
                                }
                            }
                        }

                        for ax_col in 0..active_cols {
                            let lx = x_lo + ax_col;
                            let gx = bx0 + lx;
                            let cv = crow[lx];
                            if cv <= 0.0 {
                                orow[gx] = 0.0;
                            } else if cv >= 1.0 {
                                orow[gx] = 1.0;
                            } else {
                                let base = ax_col * s;
                                let mut sum = 0.0f32;
                                for &val in &row_acc[base..base + s] {
                                    sum += val;
                                }
                                orow[gx] = sum * inv_s2;
                            }
                        }
                    }
                } else {
                    // No optics blur (s == 1 or blur_sigma <= 1e-4): direct s x s block mean
                    for dy_row in 0..rows_in_strip {
                        let ly = ly0 + dy_row;
                        let crow = c_ref.row(ly);
                        let orow = &mut out_strip[dy_row * w..(dy_row + 1) * w];
                        let sy_base = y_sub_off + dy_row * s;
                        for ax_col in 0..active_cols {
                            let lx = x_lo + ax_col;
                            let gx = bx0 + lx;
                            let cv = crow[lx];
                            if cv <= 0.0 {
                                orow[gx] = 0.0;
                            } else if cv >= 1.0 {
                                orow[gx] = 1.0;
                            } else {
                                let sx_base = x_sub_off + ax_col * s;
                                let mut sum = 0.0f32;
                                for dy_sub in 0..s {
                                    let drow = &dots[(sy_base + dy_sub) * sub_w
                                        ..(sy_base + dy_sub + 1) * sub_w];
                                    for &val in &drow[sx_base..sx_base + s] {
                                        sum += val;
                                    }
                                }
                                orow[gx] = sum * inv_s2;
                            }
                        }
                    }
                }
            },
        );

    GrayImg { w, h, data: out }
}

// ============================================================================
// Ink-on-paper model
// ============================================================================

#[inline]
pub fn ink_transmittance(ink_rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_val(ink_rgb[0]).clamp(1e-3, 1.0),
        srgb_to_linear_val(ink_rgb[1]).clamp(1e-3, 1.0),
        srgb_to_linear_val(ink_rgb[2]).clamp(1e-3, 1.0),
    ]
}

fn shift_cov(a: &GrayImg, dx: f32, dy: f32) -> GrayImg {
    if dx.abs() < 1e-3 && dy.abs() < 1e-3 {
        return a.clone();
    }
    shift_gray(a, dx, dy, BorderMode::Nearest)
}

fn slur_cov(a: &GrayImg, px: f32, angle_deg: f32) -> GrayImg {
    if px < 0.3 {
        return a.clone();
    }
    let t = angle_deg.to_radians();
    let sx = (t.cos().abs() * px).max(0.01);
    let sy = (t.sin().abs() * px).max(0.01);
    let blurred = gaussian_filter_gray(a, sy, sx, BorderMode::Reflect);
    let data: Vec<f32> = a
        .data
        .par_iter()
        .zip(blurred.data.par_iter())
        .map(|(&va, &vb)| va.max(0.6 * vb))
        .collect();
    GrayImg {
        w: a.w,
        h: a.h,
        data,
    }
}

pub(crate) fn streaks_1d(h: usize, w: usize, ppmm: f32, direction: &str, rng: &mut impl Rng) -> Vec<f32> {
    let n = if direction == "y" { w } else { h };
    if n == 0 {
        return Vec::new();
    }
    let mut a = vec![0.0f32; n];
    for v in &mut a {
        *v = rand_normal(rng);
    }
    let mut a = gaussian_filter_1d(&a, (1.5 * ppmm).max(1.0), BorderMode::Reflect);
    let mean = a.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
    let var = a
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let std = var.max(0.0).sqrt() as f32;
    let inv_std = 1.0 / (std + 1e-6);
    let mut max_v = 0.0f32;
    for v in &mut a {
        let val = (*v * inv_std - 0.6).max(0.0).powf(1.5);
        *v = val;
        if val > max_v {
            max_v = val;
        }
    }
    let inv_max = 1.0 / (max_v + 1e-6);
    for v in &mut a {
        *v *= inv_max;
    }
    a
}

/// Print coverage maps onto linear-RGB paper (mutating `paper_lin` in place).
#[allow(clippy::too_many_arguments)]
pub fn apply_inks(
    mut paper_lin: RgbImg,
    coverage: &HashMap<String, GrayImg>,
    press: &PressStageParams,
    ppmm: f32,
    seed: i64,
    density_mult: &HashMap<String, GrayImg>,
    spot_colors: &HashMap<String, [f32; 3]>,
    enabled: bool,
) -> RgbImg {
    let (h, w) = (paper_lin.h, paper_lin.w);
    if w == 0 || h == 0 {
        return paper_lin;
    }

    let mut rng = rng_for(seed, "ink");

    let dv = if enabled && press.density_variation > 0.0 {
        Some(smooth_noise(
            h,
            w,
            press.density_variation_mm * ppmm,
            (1.0, 1.0),
            &mut rng,
        ))
    } else {
        None
    };

    let st = if enabled && press.starvation > 0.0 {
        Some(streaks_1d(h, w, ppmm, &press.starvation_dir, &mut rng))
    } else {
        None
    };
    let st_is_y = press.starvation_dir == "y";

    const EXP_LUT_N: usize = 1024;
    const EXP_LUT_MAX: f32 = 3.0;
    const EXP_LUT_SCALE: f32 = (EXP_LUT_N as f32) / EXP_LUT_MAX;

    for ink in INK_ORDER {
        let Some(cov_orig) = coverage.get(ink) else {
            continue;
        };

        let c_cow: Cow<'_, GrayImg> = if enabled {
            let [mx, my] = press
                .misregistration_um
                .get(ink)
                .copied()
                .unwrap_or([0.0, 0.0]);
            let dx = mx / 1000.0 * ppmm;
            let dy = my / 1000.0 * ppmm;
            let slur_px = press.slur_um / 1000.0 * ppmm;
            let do_shift = dx.abs() >= 1e-3 || dy.abs() >= 1e-3;
            let do_slur = slur_px >= 0.3;
            if do_shift && do_slur {
                let shifted = shift_cov(cov_orig, dx, dy);
                Cow::Owned(slur_cov(&shifted, slur_px, press.slur_angle_deg))
            } else if do_shift {
                Cow::Owned(shift_cov(cov_orig, dx, dy))
            } else if do_slur {
                Cow::Owned(slur_cov(cov_orig, slur_px, press.slur_angle_deg))
            } else {
                Cow::Borrowed(cov_orig)
            }
        } else {
            Cow::Borrowed(cov_orig)
        };
        let c = c_cow.as_ref();

        let col = spot_colors
            .get(ink)
            .or_else(|| press.ink_colors.get(ink))
            .copied()
            .unwrap_or([0.1, 0.1, 0.1]);
        let t_rgb = ink_transmittance(col);
        let ln_t = [t_rgb[0].ln(), t_rgb[1].ln(), t_rgb[2].ln()];

        let mut exp_lut = [[0.0f32; 3]; EXP_LUT_N + 1];
        for (i, slot) in exp_lut.iter_mut().enumerate() {
            let d_val = (i as f64) * (EXP_LUT_MAX as f64 / EXP_LUT_N as f64);
            slot[0] = (ln_t[0] as f64 * d_val).exp() as f32;
            slot[1] = (ln_t[1] as f64 * d_val).exp() as f32;
            slot[2] = (ln_t[2] as f64 * d_val).exp() as f32;
        }

        let d = if enabled {
            press.ink_density.get(ink).copied().unwrap_or(1.0)
        } else {
            1.0
        };
        let dm = density_mult.get(ink);

        let grain = if enabled && press.ink_grain > 0.0 {
            let g0 = smooth_noise(h, w, (0.05 * ppmm).max(0.5), (1.0, 1.0), &mut rng);
            let g1 = smooth_noise(h, w, (2.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
            Some((g0, g1))
        } else {
            None
        };

        let dv_amt = press.density_variation;
        let st_amt = press.starvation;
        let grain_amt = press.ink_grain;

        paper_lin
            .data
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, out_row)| {
                let row_off = y * w;
                let st_row_val = match (&st, st_is_y) {
                    (Some(s), false) => s[y],
                    _ => 0.0,
                };
                for x in 0..w {
                    let idx = row_off + x;
                    let cv = c.data[idx];
                    if cv <= 0.0 {
                        continue;
                    }
                    let mut dens = d;
                    if let Some(ref dv_img) = dv {
                        dens *= 1.0 + dv_amt * dv_img.data[idx];
                    }
                    if let Some(ref st_vec) = st {
                        let sv = if st_is_y { st_vec[x] } else { st_row_val };
                        dens *= 1.0 - st_amt * sv;
                    }
                    if let Some(dm_img) = dm {
                        dens *= dm_img.data[idx];
                    }
                    if let Some((ref g0, ref g1)) = grain {
                        let g = 0.9 * g0.data[idx] + 0.35 * g1.data[idx];
                        dens *= (1.0 + grain_amt * g).clamp(0.3, 2.0);
                    }
                    dens = dens.clamp(0.05, 3.0);

                    let (tm0, tm1, tm2) = if dens <= EXP_LUT_MAX {
                        let pos = dens * EXP_LUT_SCALE;
                        let i = (pos as usize).min(EXP_LUT_N - 1);
                        let frac = pos - (i as f32);
                        let a = exp_lut[i];
                        let b = exp_lut[i + 1];
                        (
                            a[0] + (b[0] - a[0]) * frac,
                            a[1] + (b[1] - a[1]) * frac,
                            a[2] + (b[2] - a[2]) * frac,
                        )
                    } else {
                        (
                            (ln_t[0] * dens).exp(),
                            (ln_t[1] * dens).exp(),
                            (ln_t[2] * dens).exp(),
                        )
                    };

                    let p = x * 3;
                    out_row[p] *= 1.0 - cv * (1.0 - tm0);
                    out_row[p + 1] *= 1.0 - cv * (1.0 - tm1);
                    out_row[p + 2] *= 1.0 - cv * (1.0 - tm2);
                }
            });
    }

    paper_lin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_gain_and_compensation_roundtrip() {
        let vals: Vec<f32> = (0..=100).map(|i| i as f32 / 100.0).collect();
        let img = GrayImg::from_vec(101, 1, vals);
        let gain = 0.2;
        let comp = compensate_gain(&img, gain, 1.0);
        let back = dot_gain_curve(&comp, gain);
        for i in 0..101 {
            assert!(
                (img.data[i] - back.data[i]).abs() < 1e-5,
                "mismatch at {}: {} vs {}",
                i,
                img.data[i],
                back.data[i]
            );
        }
    }

    #[test]
    fn test_am_screen_preserves_mean_and_bounds() {
        let cov = GrayImg::filled(64, 64, 0.35);
        for shape in ["round", "elliptical", "square", "line"] {
            let opts = ScreenOpts {
                period_px: 4.0,
                angle_deg: 45.0,
                shape,
                screening: "am",
                ..Default::default()
            };
            let sc = screen(&cov, &opts);
            let m = sc.mean();
            assert!(
                (m - 0.35).abs() < 0.03,
                "shape {shape}: mean {m} not close to 0.35"
            );
            assert!(sc.min() >= 0.0 && sc.max() <= 1.0);
        }

        let zero = GrayImg::zeros(32, 32);
        let one = GrayImg::filled(32, 32, 1.0);
        let opts = ScreenOpts::default();
        assert_eq!(screen(&zero, &opts).max(), 0.0);
        assert_eq!(screen(&one, &opts).min(), 1.0);
    }

    #[test]
    fn test_fm_screen_preserves_mean() {
        let cov = GrayImg::filled(48, 48, 0.4);
        let opts = ScreenOpts {
            screening: "fm",
            fm_dot_px: 1.5,
            seed: 7,
            ink: "K",
            ..Default::default()
        };
        let sc = screen(&cov, &opts);
        assert!((sc.mean() - 0.4).abs() < 0.02, "fm mean={}", sc.mean());
    }

    #[test]
    fn test_am_screen_strip_halo_exactness_and_features() {
        // Test non-uniform coverage with isolated halftone regions + solid 0/1 margins
        // and all screening features enabled (gain_variation, dot_noise, min_dot, plug,
        // roughness_px, grid_drift, alias).
        let (w, h) = (96, 112);
        let mut cov = GrayImg::zeros(w, h);
        for y in 12..100 {
            for x in 10..86 {
                cov.set(x, y, ((x - 10) as f32 / 76.0).clamp(0.0, 1.0));
            }
        }
        let opts = ScreenOpts {
            period_px: 3.2,
            angle_deg: 45.0,
            shape: "elliptical",
            screening: "am",
            seed: 123,
            ink: "K",
            roughness_px: 0.4,
            min_dot: 0.05,
            plug: 0.05,
            dot_noise: 0.08,
            grid_drift: 0.15,
            gain_variation: 0.05,
            alias: 0.2,
            ..Default::default()
        };
        let sc = screen(&cov, &opts);
        assert_eq!((sc.w, sc.h), (w, h));
        // Margins with cov == 0 must stay strictly 0
        for y in 0..12 {
            for x in 0..w {
                assert_eq!(sc.get(x, y), 0.0);
            }
        }
        // Determinism check
        let sc2 = screen(&cov, &opts);
        assert_eq!(sc.data, sc2.data);
    }

    #[test]
    fn test_apply_inks_murray_davies() {
        let paper = RgbImg::filled(16, 16, [0.9, 0.85, 0.75]);
        let paper_px = paper.get(8, 8);
        let mut cov = HashMap::new();
        cov.insert("K".to_string(), GrayImg::filled(16, 16, 0.5));
        let press = PressStageParams {
            density_variation: 0.0,
            starvation: 0.0,
            ink_grain: 0.0,
            ..Default::default()
        };
        let out = apply_inks(
            paper,
            &cov,
            &press,
            10.0,
            0,
            &HashMap::new(),
            &HashMap::new(),
            true,
        );
        let t = ink_transmittance(press.ink_colors["K"]);
        let px = out.get(8, 8);
        for c in 0..3 {
            let expected = paper_px[c] * (1.0 - 0.5 * (1.0 - t[c]));
            assert!((px[c] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn test_cos_lut_accuracy() {
        let lut = cos_lut();
        let mut max_err = 0.0f32;
        for i in -5000..=5000 {
            let x = i as f32 * 0.001_123;
            let exact = (std::f64::consts::TAU * (x as f64)).cos() as f32;
            let approx = fast_cos_tau(x, lut);
            max_err = max_err.max((exact - approx).abs());
        }
        assert!(max_err < 2e-6, "cos lut max_err={max_err}");
        // Negative near-zero edge case where `x - x.floor()` rounds to 1.0 in f32
        assert!((fast_cos_tau(-1e-9_f32, lut) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_am_screen_active_bbox_preserves_phase() {
        let (w, h) = (96, 96);
        let full_cov = GrayImg::filled(w, h, 0.35);
        let mut sub_cov = GrayImg::zeros(w, h);
        for y in 27..68 {
            for x in 19..71 {
                sub_cov.set(x, y, 0.35);
            }
        }
        let opts = ScreenOpts {
            period_px: 3.7,
            angle_deg: 22.5,
            shape: "elliptical",
            screening: "am",
            ..Default::default()
        };
        let sc_full = screen(&full_cov, &opts);
        let sc_sub = screen(&sub_cov, &opts);
        // Well inside the interior (away from the 0-margin blur transition), phase must be exact
        for y in 33..62 {
            for x in 25..65 {
                let d = (sc_full.get(x, y) - sc_sub.get(x, y)).abs();
                assert!(d < 1e-6, "phase mismatch at ({x},{y}): diff={d}");
            }
        }
    }

    #[test]
    fn test_am_screen_shadow_plug_preserves_plugged_solids() {
        // Regression test: when `plug > 0` plugs high coverage (e.g. 0.96) to 1.0 in `c_ref`,
        // strips outside [x_lo, x_hi) must read `c_ref` (1.0) rather than raw `cov` (0.96 -> 0.0).
        let (w, h) = (64, 64);
        let mut cov = GrayImg::filled(w, h, 0.96);
        for y in 20..44 {
            for x in 28..36 {
                cov.set(x, y, 0.5);
            }
        }
        let opts = ScreenOpts {
            period_px: 5.0,
            angle_deg: 15.0,
            shape: "round",
            screening: "am",
            plug: 0.08,
            ..Default::default()
        };
        let sc = screen(&cov, &opts);
        // Pixels outside the 0.5 strip were plugged from 0.96 to 1.0 and must NOT drop to 0.0
        assert!(sc.get(4, 4) > 0.95, "top-left plugged pixel dropped to {}", sc.get(4, 4));
        assert!(sc.get(4, 32) > 0.95, "mid-left plugged pixel dropped to {}", sc.get(4, 32));
        assert!(sc.get(60, 32) > 0.95, "mid-right plugged pixel dropped to {}", sc.get(60, 32));
    }
}
