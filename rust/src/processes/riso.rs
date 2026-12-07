//! Multi-drum Risograph stencil & translucent soy-ink overprint engine.
//!
//! Features:
//! - General N-drum subtractive soy-ink color separation via cached 17×17×17 3D LUT
//!   solved with projected Gauss-Newton coordinate descent + light L1 sparsity so single-drum
//!   hues stay clean and vibrant while overlaps produce rich translucent overprints.
//! - Master-stencil screening modes: signature organic `"grain"` touch, `"am"` halftone, or `"fm"`.
//! - Per-drum physical misregistration shifts (`misregistration_um`).
//! - Translucent soy-ink overprint multiply (`overprint_multiply`) with drum density variation
//!   and master ink grain (`ink_grain`).
//! - Directional `+y` wet soy-ink smudge / rub-off (`smudge`) trailing off heavy ink zones.
//! - Twin vertical rubber feed-roller tire-tread track marks (`roller_marks`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::img::{
    ndtr, rng_for, shift_gray, smooth_noise, srgb_to_linear_rgb, BorderMode, GrayImg, RgbImg,
};
use crate::model::RisoDrum;
use crate::press::{ink_transmittance, screen, ScreenOpts};
use crate::processes::{composite_artwork_rgb, ProcessCtx};

const LUT_N: usize = 17;

type RisoLutKey = Vec<([u32; 3], u32)>;
type RisoLutCache = HashMap<RisoLutKey, Arc<Vec<f32>>>;

static RISO_LUT_CACHE: OnceLock<Mutex<RisoLutCache>> = OnceLock::new();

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
fn drum_transmittance(drum: &RisoDrum) -> [f32; 3] {
    let t = ink_transmittance(drum.color);
    let d = drum.density.max(0.05);
    [t[0].powf(d), t[1].powf(d), t[2].powf(d)]
}

/// Build or fetch a cached 17×17×17 N-drum subtractive soy-ink separation LUT.
/// Flat storage: `LUT_N^3 * n_drums` f32 values.
fn riso_separation_lut(drums: &[RisoDrum]) -> Arc<Vec<f32>> {
    let n_drums = drums.len();
    let key: RisoLutKey = drums
        .iter()
        .map(|d| (rgb_bits(d.color), d.density.max(0.05).to_bits()))
        .collect();

    let cache = RISO_LUT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Arc::clone(hit);
        }
    }

    let om_t: Vec<[f64; 3]> = drums
        .iter()
        .map(|d| {
            let t = drum_transmittance(d);
            [1.0 - t[0] as f64, 1.0 - t[1] as f64, 1.0 - t[2] as f64]
        })
        .collect();

    let total = LUT_N * LUT_N * LUT_N;
    let step = 1.0_f32 / ((LUT_N - 1) as f32);
    let ch_w = [1.0_f64, 1.2_f64, 0.95_f64];
    let lambda_l1 = 0.008_f64;

    let cells: Vec<Vec<f32>> = (0..total)
        .into_par_iter()
        .map(|idx| {
            let ri = idx / (LUT_N * LUT_N);
            let gi = (idx / LUT_N) % LUT_N;
            let bi = idx % LUT_N;
            if ri == LUT_N - 1 && gi == LUT_N - 1 && bi == LUT_N - 1 {
                return vec![0.0f32; n_drums];
            }

            let srgb = [ri as f32 * step, gi as f32 * step, bi as f32 * step];
            let lin = srgb_to_linear_rgb(srgb);
            let r_tgt = [lin[0] as f64, lin[1] as f64, lin[2] as f64];
            let log_tgt = [
                r_tgt[0].clamp(1e-3, 1.0).ln(),
                r_tgt[1].clamp(1e-3, 1.0).ln(),
                r_tgt[2].clamp(1e-3, 1.0).ln(),
            ];

            let mut c = vec![0.0_f64; n_drums];
            let mut r_pred = [1.0_f64; 3];

            for _ in 0..32 {
                for d in 0..n_drums {
                    let a = om_t[d];
                    let cd_old = c[d];
                    let mut r_other = [0.0_f64; 3];
                    for ch in 0..3 {
                        let u_old = (1.0 - cd_old * a[ch]).max(1e-4);
                        r_other[ch] = r_pred[ch] / u_old;
                    }

                    let mut grad = lambda_l1;
                    let mut hess = 1e-4_f64;
                    for ch in 0..3 {
                        let u = (1.0 - cd_old * a[ch]).max(1e-4);
                        let rp = (r_other[ch] * u).clamp(1e-4, 1.0);
                        let e_lin = rp - r_tgt[ch];
                        let e_log = rp.max(1e-3).ln() - log_tgt[ch];

                        let d_lin = -r_other[ch] * a[ch];
                        let d_log = -a[ch] / u;

                        let w = 2.0 * ch_w[ch];
                        grad += w * (0.65 * e_log * d_log + 1.5 * e_lin * d_lin);
                        hess += w * (0.65 * d_log * d_log + 1.5 * d_lin * d_lin);
                    }

                    let cd_new = (cd_old - 0.85 * grad / hess).clamp(0.0, 1.0);
                    c[d] = cd_new;
                    for ch in 0..3 {
                        r_pred[ch] = (r_other[ch] * (1.0 - cd_new * a[ch])).clamp(1e-4, 1.0);
                    }
                }
            }

            c.into_iter().map(|v| v as f32).collect()
        })
        .collect();

    let mut flat = Vec::with_capacity(total * n_drums);
    for cell in cells {
        flat.extend_from_slice(&cell);
    }

    let arc = Arc::new(flat);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, Arc::clone(&arc));
    }
    arc
}

/// Separate full-color sRGB artwork into `drums.len()` continuous coverage maps via 3D LUT.
pub(crate) fn separate_drums(src: &RgbImg, drums: &[RisoDrum]) -> Vec<GrayImg> {
    let (w, h) = (src.w, src.h);
    let n_pix = w * h;
    let n_drums = drums.len();
    let lut = riso_separation_lut(drums);
    let max_i = (LUT_N - 1) as f32;
    let s_r = LUT_N * LUT_N;

    let mut out_vecs: Vec<Vec<f32>> = (0..n_drums).map(|_| vec![0.0f32; n_pix]).collect();

    // Parallelize over rows to keep memory writes contiguous and lock-free
    let row_chunks: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row_drums = vec![0.0f32; w * n_drums];
            let src_row = &src.data[y * w * 3..(y + 1) * w * 3];
            for x in 0..w {
                let p = x * 3;
                let r = src_row[p].clamp(0.0, 1.0);
                let g = src_row[p + 1].clamp(0.0, 1.0);
                let b = src_row[p + 2].clamp(0.0, 1.0);
                if r >= 0.996 && g >= 0.996 && b >= 0.996 {
                    continue;
                }

                let rf = r * max_i;
                let gf = g * max_i;
                let bf = b * max_i;

                let r0 = (rf.floor() as usize).min(LUT_N - 2);
                let g0 = (gf.floor() as usize).min(LUT_N - 2);
                let b0 = (bf.floor() as usize).min(LUT_N - 2);
                let r1 = r0 + 1;
                let g1 = g0 + 1;
                let b1 = b0 + 1;

                let fr = rf - r0 as f32;
                let fg = gf - g0 as f32;
                let fb = bf - b0 as f32;

                let i000 = (r0 * s_r + g0 * LUT_N + b0) * n_drums;
                let i001 = (r0 * s_r + g0 * LUT_N + b1) * n_drums;
                let i010 = (r0 * s_r + g1 * LUT_N + b0) * n_drums;
                let i011 = (r0 * s_r + g1 * LUT_N + b1) * n_drums;
                let i100 = (r1 * s_r + g0 * LUT_N + b0) * n_drums;
                let i101 = (r1 * s_r + g0 * LUT_N + b1) * n_drums;
                let i110 = (r1 * s_r + g1 * LUT_N + b0) * n_drums;
                let i111 = (r1 * s_r + g1 * LUT_N + b1) * n_drums;

                for d in 0..n_drums {
                    let x00 = lut[i000 + d] + (lut[i001 + d] - lut[i000 + d]) * fb;
                    let x01 = lut[i010 + d] + (lut[i011 + d] - lut[i010 + d]) * fb;
                    let x10 = lut[i100 + d] + (lut[i101 + d] - lut[i100 + d]) * fb;
                    let x11 = lut[i110 + d] + (lut[i111 + d] - lut[i110 + d]) * fb;
                    let y0 = x00 + (x01 - x00) * fg;
                    let y1 = x10 + (x11 - x10) * fg;
                    row_drums[d * w + x] = (y0 + (y1 - y0) * fr).clamp(0.0, 1.0);
                }
            }
            row_drums
        })
        .collect();

    for (y, row_drums) in row_chunks.into_iter().enumerate() {
        for d in 0..n_drums {
            out_vecs[d][y * w..(y + 1) * w].copy_from_slice(&row_drums[d * w..(d + 1) * w]);
        }
    }

    out_vecs
        .into_iter()
        .map(|data| GrayImg { w, h, data })
        .collect()
}

/// Deterministic high-frequency blue-noise-like spatial hash in `[0, 1]` (interleaved gradient).
#[inline]
fn spatial_dither(x: usize, y: usize, drum_idx: usize, seed: i64) -> f32 {
    let sx = x as f32 + (drum_idx as f32) * 19.37 + ((seed & 0xFFFF) as f32) * 0.131;
    let sy = y as f32 + (drum_idx as f32) * 41.73 + (((seed >> 16) & 0xFFFF) as f32) * 0.097;
    let v = 52.982_918_f32 * ((0.067_110_56_f32 * sx + 0.005_837_15_f32 * sy).fract());
    v.fract()
}

/// Signature Risograph grain-touch master stencil screening:
/// combines coarse stochastic/mezzotint grain, blue-noise-like dither, and a subtle rotated
/// stencil grid so midtones break up organically while solids stay rich with tiny pinholes.
pub(crate) fn screen_riso_grain(
    cov: &GrayImg,
    drum: &RisoDrum,
    drum_idx: usize,
    dpi: f32,
    ink_grain: f32,
    seed: i64,
) -> GrayImg {
    let (w, h) = (cov.w, cov.h);
    let n = w * h;
    if n == 0 {
        return GrayImg::zeros(w, h);
    }

    let period_px = (dpi / drum.lpi.max(1.0)).max(1.5);
    let grain_amt = drum.grain.clamp(0.0, 1.0);
    let mut rng = rng_for(seed, &format!("riso_grain_{drum_idx}_{}", drum.name));

    let n_fine = smooth_noise(h, w, (period_px * 0.14).max(0.42), (1.0, 1.0), &mut rng);
    let n_med = smooth_noise(h, w, (period_px * 0.42).max(0.95), (1.0, 1.0), &mut rng);

    let angle = drum.angle.to_radians();
    let ct = angle.cos() / period_px;
    let st = angle.sin() / period_px;
    let grid_w = (0.46 - 0.18 * grain_amt).max(0.18);
    let stoch_w = 0.68 + 0.36 * grain_amt;

    // Step 1: build raw threshold field
    let mut raw = vec![0.0f32; n];
    raw.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f32;
            let row_off = y * w;
            for (x, slot) in row.iter_mut().enumerate() {
                let idx = row_off + x;
                let xf = x as f32;
                let u = xf * ct - yf * st;
                let v = xf * st + yf * ct;
                let grid = -0.5 * ((std::f32::consts::TAU * u).cos() + (std::f32::consts::TAU * v).cos());
                let hd = spatial_dither(x, y, drum_idx, seed) - 0.5;
                *slot = stoch_w * (0.48 * n_fine.data[idx] + 0.14 * n_med.data[idx] + 0.82 * hd)
                    + grid_w * grid;
            }
        });

    // Step 2: normalize to zero-mean unit-std so ndtr() yields uniform [0, 1] thresholds.
    // Use deterministic per-row parallel reduction accumulated sequentially in row order 0..h.
    let row_sums: Vec<(f64, f64)> = raw
        .par_chunks(w)
        .map(|row| {
            let mut s = 0.0_f64;
            let mut s2 = 0.0_f64;
            for &v in row {
                let vd = v as f64;
                s += vd;
                s2 += vd * vd;
            }
            (s, s2)
        })
        .collect();
    let mut sum = 0.0_f64;
    let mut sum2 = 0.0_f64;
    for (rs, rs2) in row_sums {
        sum += rs;
        sum2 += rs2;
    }
    let inv_n = 1.0 / (n as f64);
    let mean = sum * inv_n;
    let std = (sum2 * inv_n - mean * mean).max(1e-8).sqrt() as f32;
    let mean_f = mean as f32;
    let inv_std = 1.0 / std;

    let soft = 0.11 + 0.07 * (1.0 - grain_amt);
    let pinhole_amt = ink_grain.clamp(0.0, 1.0) * 0.22;

    let data: Vec<f32> = cov
        .data
        .par_iter()
        .zip(raw.par_iter())
        .zip(n_fine.data.par_iter())
        .map(|((&c_in, &r_val), &nf)| {
            let c = c_in.clamp(0.0, 1.0);
            if c <= 1e-4 {
                return 0.0;
            }
            let thr = ndtr((r_val - mean_f) * inv_std);
            let mut out = smoothstep(thr - soft, thr + soft, c);
            // Keep rich solids (>= 0.92) dense with tiny organic master-stencil pinholes
            if c > 0.92 {
                let solid_t = ((c - 0.92) / 0.08).clamp(0.0, 1.0);
                let pinhole = if nf < -1.75 {
                    ((-1.75 - nf) * pinhole_amt).clamp(0.0, 0.28)
                } else {
                    0.0
                };
                let solid_val = (1.0 - pinhole).clamp(0.0, 1.0);
                out = out * (1.0 - solid_t) + solid_val * solid_t;
            }
            out.clamp(0.0, 1.0)
        })
        .collect();

    GrayImg { w, h, data }
}

/// Apply directional `+y` wet soy-ink smudge / rub-off trailing off heavy ink zones.
pub(crate) fn apply_soy_smudge(
    paper_lin: &mut RgbImg,
    total_ink: &[f32],
    tint_rgb: &[[f32; 3]],
    smudge: f32,
    ppmm: f32,
    seed: i64,
) {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 || smudge <= 0.0 {
        return;
    }

    let mut rng = rng_for(seed, "riso_smudge");
    let grain = smooth_noise(h, w, (0.25 * ppmm).max(0.8), (1.0, 1.0), &mut rng);
    let streak = smooth_noise(h, w, (0.35 * ppmm).max(0.9), (6.0, 1.0), &mut rng);

    let len_px = (2.4 * ppmm).clamp(3.0, 42.0);
    let alpha = (-1.0 / len_px).exp();
    let one_m_a = 1.0 - alpha;

    let mut trail_cov = vec![0.0f32; w * h];
    let mut trail_tint = vec![[0.25f32; 3]; w * h];

    struct SmudgeStrip {
        x0: usize,
        sw: usize,
        cov: Vec<f32>,
        tint: Vec<[f32; 3]>,
    }

    // Process vertical strips of 32 columns in parallel for cache-friendly causal +y smear
    const STRIP_W: usize = 32;
    let n_strips = w.div_ceil(STRIP_W);
    let strip_results: Vec<SmudgeStrip> = (0..n_strips)
        .into_par_iter()
        .map(|s| {
            let x0 = s * STRIP_W;
            let x1 = (x0 + STRIP_W).min(w);
            let sw = x1 - x0;
            let mut tc = vec![0.0f32; h * sw];
            let mut tt = vec![[0.25f32; 3]; h * sw];
            let mut state_c = vec![0.0f32; sw];
            let mut state_r = vec![0.0f32; sw];
            let mut state_g = vec![0.0f32; sw];
            let mut state_b = vec![0.0f32; sw];

            for y in 0..h {
                let row_off = y * w + x0;
                let dst_off = y * sw;
                for lx in 0..sw {
                    let idx = row_off + lx;
                    let heavy = (total_ink[idx] - 0.50).clamp(0.0, 1.5);
                    let ti = tint_rgb[idx];

                    // Trailing smudge deposited BEFORE updating with current pixel's heavy ink
                    // so smudge visibly trails downward off the bottom edge of heavy ink zones.
                    let c_trail = state_c[lx];
                    tc[dst_off + lx] = c_trail;
                    if c_trail > 1e-4 {
                        let inv_c = 1.0 / c_trail;
                        tt[dst_off + lx] = [
                            (state_r[lx] * inv_c).clamp(0.02, 0.98),
                            (state_g[lx] * inv_c).clamp(0.02, 0.98),
                            (state_b[lx] * inv_c).clamp(0.02, 0.98),
                        ];
                    }

                    state_c[lx] = state_c[lx] * alpha + heavy * one_m_a;
                    state_r[lx] = state_r[lx] * alpha + heavy * ti[0] * one_m_a;
                    state_g[lx] = state_g[lx] * alpha + heavy * ti[1] * one_m_a;
                    state_b[lx] = state_b[lx] * alpha + heavy * ti[2] * one_m_a;
                }
            }
            SmudgeStrip {
                x0,
                sw,
                cov: tc,
                tint: tt,
            }
        })
        .collect();

    for strip in strip_results {
        for y in 0..h {
            let dst = y * w + strip.x0;
            let src = y * strip.sw;
            trail_cov[dst..dst + strip.sw].copy_from_slice(&strip.cov[src..src + strip.sw]);
            trail_tint[dst..dst + strip.sw].copy_from_slice(&strip.tint[src..src + strip.sw]);
        }
    }

    let smudge_k = smudge.clamp(0.0, 1.0) * 0.14;
    paper_lin
        .data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(idx, px)| {
            let tc = trail_cov[idx];
            if tc <= 1e-4 {
                return;
            }
            let mod_n = (0.65 + 0.25 * grain.data[idx] + 0.25 * streak.data[idx]).clamp(0.0, 1.4);
            let amt = (smudge_k * tc * mod_n).clamp(0.0, 0.28);
            let t = trail_tint[idx];
            px[0] = (px[0] * (1.0 - amt * (1.0 - t[0]))).clamp(0.0, 1.0);
            px[1] = (px[1] * (1.0 - amt * (1.0 - t[1]))).clamp(0.0, 1.0);
            px[2] = (px[2] * (1.0 - amt * (1.0 - t[2]))).clamp(0.0, 1.0);
        });
}

/// Apply classic Risograph twin vertical rubber feed-roller tire-tread track marks.
/// The rollers pick up wet soy ink as they cross inked regions and leave faint horizontal
/// ribbed tread smudges trailing down the sheet. On pure white inkless sheets, pickup is 0.
pub(crate) fn apply_roller_marks(
    paper_lin: &mut RgbImg,
    total_ink: &[f32],
    tint_rgb: &[[f32; 3]],
    roller_marks: f32,
    ppmm: f32,
    seed: i64,
) {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w < 8 || h < 8 || roller_marks <= 0.0 {
        return;
    }

    // Check if there is any ink on the page at all (clean white sheet stays untouched)
    let page_ink_sum: f64 = total_ink
        .par_chunks(w)
        .map(|row| row.iter().map(|&v| v as f64).sum::<f64>())
        .collect::<Vec<f64>>()
        .into_iter()
        .sum();
    if page_ink_sum <= 1e-3 {
        return;
    }

    let mut rng = rng_for(seed, "riso_rollers");
    let tread_noise = smooth_noise(h, w, (0.35 * ppmm).max(0.8), (1.0, 1.0), &mut rng);

    let centers = [0.455_f32 * (w as f32), 0.545_f32 * (w as f32)];
    let half_w = (1.6 * ppmm).clamp(1.8, (w as f32) * 0.035);
    let tread_pitch = (1.2 * ppmm).clamp(3.0, 20.0);
    let decay_px = (45.0 * ppmm).clamp(24.0, (h as f32).max(24.0));
    let alpha = (-1.0 / decay_px).exp();
    let pickup_rate = 0.085_f32;
    let rm_strength = roller_marks.clamp(0.0, 1.0) * 0.15;

    struct RollerTrack {
        cx: f32,
        x0: usize,
        x1: usize,
        pickup: Vec<f32>,
        color: Vec<[f32; 3]>,
    }

    // Precompute vertical pickup history along each of the 2 roller tracks
    let mut track_profiles: Vec<RollerTrack> = Vec::with_capacity(2);
    for &cx in &centers {
        let x0 = ((cx - half_w * 1.35).floor() as isize).clamp(0, (w - 1) as isize) as usize;
        let x1 = ((cx + half_w * 1.35).ceil() as isize).clamp(0, (w - 1) as isize) as usize;
        if x1 <= x0 {
            continue;
        }
        let mut pickup = vec![0.0f32; h];
        let mut color = vec![[0.18f32; 3]; h];
        let mut carry = 0.0f32;
        let mut cr = 0.0f32;
        let mut cg = 0.0f32;
        let mut cb = 0.0f32;

        // First pass to know mean track ink so roller starts slightly pre-inked from previous sheet
        let mut mean_track_ink = 0.0f32;
        let mut mean_tint = [0.0f32; 3];
        let mut cnt = 0.0f32;
        for y in 0..h {
            let row_off = y * w;
            for x in x0..=x1 {
                let c = total_ink[row_off + x];
                if c > 0.05 {
                    mean_track_ink += c;
                    let ti = tint_rgb[row_off + x];
                    mean_tint[0] += c * ti[0];
                    mean_tint[1] += c * ti[1];
                    mean_tint[2] += c * ti[2];
                }
                cnt += 1.0;
            }
        }
        if mean_track_ink > 1e-3 {
            let init_carry = (mean_track_ink / cnt.max(1.0) * 0.35).clamp(0.0, 0.45);
            let inv_m = 1.0 / mean_track_ink;
            carry = init_carry;
            cr = init_carry * (mean_tint[0] * inv_m).clamp(0.02, 0.95);
            cg = init_carry * (mean_tint[1] * inv_m).clamp(0.02, 0.95);
            cb = init_carry * (mean_tint[2] * inv_m).clamp(0.02, 0.95);
        }

        for y in 0..h {
            let row_off = y * w;
            let mut row_ink = 0.0f32;
            let mut row_tint = [0.0f32; 3];
            let span = (x1 - x0 + 1) as f32;
            for x in x0..=x1 {
                let c = total_ink[row_off + x];
                row_ink += c;
                let ti = tint_rgb[row_off + x];
                row_tint[0] += c * ti[0];
                row_tint[1] += c * ti[1];
                row_tint[2] += c * ti[2];
            }
            let avg_ink = (row_ink / span).min(1.5);
            pickup[y] = carry;
            if carry > 1e-4 {
                let inv_c = 1.0 / carry;
                color[y] = [
                    (cr * inv_c).clamp(0.02, 0.95),
                    (cg * inv_c).clamp(0.02, 0.95),
                    (cb * inv_c).clamp(0.02, 0.95),
                ];
            }

            if row_ink > 1e-4 {
                let inv_r = 1.0 / row_ink;
                let tr = (row_tint[0] * inv_r).clamp(0.02, 0.95);
                let tg = (row_tint[1] * inv_r).clamp(0.02, 0.95);
                let tb = (row_tint[2] * inv_r).clamp(0.02, 0.95);
                let add = avg_ink * pickup_rate;
                let raw_carry = carry * alpha + add;
                let scale = if raw_carry > 1.0 { 1.0 / raw_carry } else { 1.0 };
                carry = raw_carry.min(1.0);
                cr = (cr * alpha + add * tr) * scale;
                cg = (cg * alpha + add * tg) * scale;
                cb = (cb * alpha + add * tb) * scale;
            } else {
                carry *= alpha;
                cr *= alpha;
                cg *= alpha;
                cb *= alpha;
            }
        }
        track_profiles.push(RollerTrack {
            cx,
            x0,
            x1,
            pickup,
            color,
        });
    }

    paper_lin
        .data
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            let tread_phase = (std::f32::consts::TAU * (y as f32) / tread_pitch).cos();
            let tread = (0.5 + 0.5 * tread_phase).powf(1.6);
            let row_off = y * w;
            for track in &track_profiles {
                let pk = track.pickup[y];
                if pk <= 1e-4 {
                    continue;
                }
                let cx = track.cx;
                let tc = track.color[y];
                for x in track.x0..=track.x1 {
                    let dx = (x as f32 - cx).abs() / half_w;
                    if dx >= 1.35 {
                        continue;
                    }
                    // Soft double-rib rubber profile across roller width
                    let lat = (1.0 - smoothstep(0.65, 1.25, dx))
                        * (0.75 + 0.25 * (dx * std::f32::consts::PI * 2.0).cos());
                    let n_mod = (0.75 + 0.30 * tread_noise.data[row_off + x]).clamp(0.15, 1.35);
                    let amt = (rm_strength * pk * lat * (0.25 + 0.75 * tread) * n_mod)
                        .clamp(0.0, 0.18);
                    let p = x * 3;
                    out_row[p] = (out_row[p] * (1.0 - amt * (1.0 - tc[0]))).clamp(0.0, 1.0);
                    out_row[p + 1] =
                        (out_row[p + 1] * (1.0 - amt * (1.0 - tc[1]))).clamp(0.0, 1.0);
                    out_row[p + 2] =
                        (out_row[p + 2] * (1.0 - amt * (1.0 - tc[2]))).clamp(0.0, 1.0);
                }
            }
        });
}

/// Render multi-drum Risograph print onto linear-RGB `paper_lin`.
pub fn render(mut paper_lin: RgbImg, ctx: &ProcessCtx<'_>, notes: &mut Vec<String>) -> RgbImg {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 {
        return paper_lin;
    }

    let rp = &ctx.params.riso;
    if rp.drums.is_empty() {
        return paper_lin;
    }

    let src = composite_artwork_rgb(ctx.artwork, w, h, ctx.scale);
    let drum_covs = separate_drums(&src, &rp.drums);

    let n_pix = w * h;
    let mut total_ink = vec![0.0f32; n_pix];
    let mut weighted_tint = vec![[0.0f32; 3]; n_pix];

    const EXP_LUT_N: usize = 1024;
    const EXP_LUT_MAX: f32 = 3.0;
    const EXP_LUT_SCALE: f32 = (EXP_LUT_N as f32) / EXP_LUT_MAX;

    let om = rp.overprint_multiply.clamp(0.0, 1.0);
    let ink_grain = rp.ink_grain.clamp(0.0, 1.0);
    let mut rng_ink = rng_for(ctx.seed, "riso_ink");

    for (d_idx, (drum, cov)) in rp.drums.iter().zip(drum_covs.iter()).enumerate() {
        // 1. Master-stencil screening ("grain", "am", "fm")
        let period_px = ctx.dpi / drum.lpi.max(1.0);
        let grain_amt = drum.grain.clamp(0.0, 1.0);
        let ink_tag = format!("riso_{d_idx}_{}", drum.name);

        let screened = match rp.screening.as_str() {
            "am" => {
                let opts = ScreenOpts {
                    period_px,
                    angle_deg: drum.angle,
                    shape: "round",
                    screening: "am",
                    seed: ctx.seed,
                    ink: &ink_tag,
                    roughness_px: (6.0 + 18.0 * grain_amt) / 1000.0 * ctx.ppmm,
                    min_dot: 0.02,
                    plug: 0.03,
                    dot_noise: 0.08 + 0.16 * grain_amt,
                    grid_drift: 0.04,
                    ..Default::default()
                };
                screen(cov, &opts)
            }
            "fm" => {
                let opts = ScreenOpts {
                    period_px,
                    angle_deg: drum.angle,
                    shape: "round",
                    screening: "fm",
                    fm_dot_px: (period_px * 0.45).max(1.0),
                    seed: ctx.seed,
                    ink: &ink_tag,
                    ..Default::default()
                };
                screen(cov, &opts)
            }
            _ => screen_riso_grain(cov, drum, d_idx, ctx.dpi, ink_grain, ctx.seed),
        };

        // 2. Drum misregistration shift
        let dx = drum.misregistration_um[0] / 1000.0 * ctx.ppmm;
        let dy = drum.misregistration_um[1] / 1000.0 * ctx.ppmm;
        let shifted = if dx.abs() >= 1e-3 || dy.abs() >= 1e-3 {
            shift_gray(&screened, dx, dy, BorderMode::Constant(0.0))
        } else {
            screened
        };

        // 3. Translucent soy-ink overprint compositing
        let dv = smooth_noise(h, w, (28.0 * ctx.ppmm).max(2.0), (1.0, 1.0), &mut rng_ink);
        let m_grain = if ink_grain > 0.0 {
            Some(smooth_noise(
                h,
                w,
                (0.09 * ctx.ppmm).max(0.55),
                (1.0, 1.0),
                &mut rng_ink,
            ))
        } else {
            None
        };

        let t_base = ink_transmittance(drum.color);
        let ln_t = [t_base[0].ln(), t_base[1].ln(), t_base[2].ln()];
        let mut exp_lut = [[0.0f32; 3]; EXP_LUT_N + 1];
        for (i, slot) in exp_lut.iter_mut().enumerate() {
            let d_val = (i as f64) * (EXP_LUT_MAX as f64 / EXP_LUT_N as f64);
            slot[0] = (ln_t[0] as f64 * d_val).exp() as f32;
            slot[1] = (ln_t[1] as f64 * d_val).exp() as f32;
            slot[2] = (ln_t[2] as f64 * d_val).exp() as f32;
        }

        let base_dens = drum.density.max(0.05);

        paper_lin
            .data
            .par_chunks_exact_mut(3)
            .zip(total_ink.par_iter_mut())
            .zip(weighted_tint.par_iter_mut())
            .enumerate()
            .for_each(|(idx, ((px, tot_i), wt))| {
                let cv = shifted.data[idx].clamp(0.0, 1.0);
                if cv <= 1e-5 {
                    return;
                }
                let mut dens = base_dens * (1.0 + 0.08 * dv.data[idx]);
                if let Some(ref mg) = m_grain {
                    dens *= (1.0 + ink_grain * 0.55 * mg.data[idx]).clamp(0.45, 1.65);
                }
                dens = dens.clamp(0.05, EXP_LUT_MAX);

                let pos = dens * EXP_LUT_SCALE;
                let i = (pos as usize).min(EXP_LUT_N - 1);
                let frac = pos - (i as f32);
                let a = exp_lut[i];
                let b = exp_lut[i + 1];
                let t_eff = [
                    a[0] + (b[0] - a[0]) * frac,
                    a[1] + (b[1] - a[1]) * frac,
                    a[2] + (b[2] - a[2]) * frac,
                ];

                for ch in 0..3 {
                    let mul_c = px[ch] * (1.0 - cv * (1.0 - t_eff[ch]));
                    let lift_c = px[ch] * (1.0 - cv) + t_eff[ch] * cv;
                    px[ch] = (mul_c * om + lift_c * (1.0 - om)).clamp(0.0, 1.0);
                    wt[ch] += cv * t_eff[ch];
                }
                *tot_i += cv;
            });
    }

    // Normalize average ink tint per pixel for smudge and roller tracks
    let avg_tint: Vec<[f32; 3]> = total_ink
        .par_iter()
        .zip(weighted_tint.par_iter())
        .map(|(&tot, &wt)| {
            if tot > 1e-4 {
                let inv = 1.0 / tot;
                [
                    (wt[0] * inv).clamp(0.02, 0.98),
                    (wt[1] * inv).clamp(0.02, 0.98),
                    (wt[2] * inv).clamp(0.02, 0.98),
                ]
            } else {
                [0.2, 0.2, 0.2]
            }
        })
        .collect();

    // 4. Directional soy-ink smudge / rub-off along +y
    if rp.smudge > 0.0 {
        apply_soy_smudge(
            &mut paper_lin,
            &total_ink,
            &avg_tint,
            rp.smudge,
            ctx.ppmm,
            ctx.seed,
        );
    }

    // 5. Rubber feed-roller track marks
    if rp.roller_marks > 0.0 {
        apply_roller_marks(
            &mut paper_lin,
            &total_ink,
            &avg_tint,
            rp.roller_marks,
            ctx.ppmm,
            ctx.seed,
        );
    }

    notes.push(format!(
        "riso: {} drums ({})",
        rp.drums.len(),
        rp.screening
    ));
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

    fn base_riso_params() -> PressParams {
        let mut p = PressParams::default();
        p.riso.enabled = true;
        p
    }

    #[test]
    fn test_riso_determinism() {
        let (w, h) = (64, 64);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in 8..56 {
            for x in 8..56 {
                src.set(x, y, [0.9 * (x as f32 / 64.0), 0.2, 0.6 * (y as f32 / 64.0)]);
            }
        }
        let art = make_artwork(src);
        let params = base_riso_params();
        let paper = RgbImg::filled(w, h, [0.95, 0.93, 0.88]);
        let ctx = ProcessCtx {
            artwork: &art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 99,
            block: false,
        };
        let mut n1 = Vec::new();
        let mut n2 = Vec::new();
        let out1 = render(paper.clone(), &ctx, &mut n1);
        let out2 = render(paper, &ctx, &mut n2);
        assert_eq!(out1.data, out2.data);
    }

    #[test]
    fn test_riso_pink_blue_dark_overprint_and_white_clean() {
        let (w, h) = (64, 64);
        // Pure white stays clean paper
        let white_art = make_artwork(RgbImg::filled(w, h, [1.0, 1.0, 1.0]));
        let params = base_riso_params();
        let paper = RgbImg::filled(w, h, [0.95, 0.93, 0.88]);
        let ctx_w = ProcessCtx {
            artwork: &white_art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 12,
            block: false,
        };
        let mut notes = Vec::new();
        let out_w = render(paper.clone(), &ctx_w, &mut notes);
        assert_eq!(
            out_w.data, paper.data,
            "pure white artwork must leave paper completely clean"
        );

        // Dark patch with 2-drum Fluorescent Pink + Federal Blue overprints both drums
        let mut dark_src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in 16..48 {
            for x in 16..48 {
                dark_src.set(x, y, [0.06, 0.05, 0.12]);
            }
        }
        let covs = separate_drums(&dark_src, &params.riso.drums);
        assert!(
            covs[0].get(32, 32) > 0.75 && covs[1].get(32, 32) > 0.80,
            "both pink and blue drums should heavily overprint dark patch: {:?}",
            (covs[0].get(32, 32), covs[1].get(32, 32))
        );

        let dark_art = make_artwork(dark_src);
        let ctx_d = ProcessCtx {
            artwork: &dark_art,
            params: &params,
            dpi: 300.0,
            ppmm: 300.0 / 25.4,
            scale: 1.0,
            seed: 12,
            block: false,
        };
        let out_d = render(paper, &ctx_d, &mut notes);
        let px = out_d.get(32, 32);
        // Overprinted pink + blue produces deep indigo/purple (very low R and G, higher B than G)
        assert!(
            px[0] < 0.15 && px[1] < 0.08 && px[2] > px[1],
            "expected deep purple overprint on dark patch, got {px:?}"
        );
    }

    #[test]
    fn test_riso_roller_marks_and_smudge_bounded() {
        let (w, h) = (96, 96);
        let mut src = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in 12..44 {
            for x in 16..80 {
                src.set(x, y, [0.08, 0.08, 0.10]);
            }
        }
        let art = make_artwork(src);
        let mut params = base_riso_params();
        params.riso.roller_marks = 0.8;
        params.riso.smudge = 0.6;
        // Also test 3-drum configuration
        params.riso.drums.push(RisoDrum {
            name: "sunflower".to_string(),
            color: [0.99, 0.82, 0.08],
            angle: 0.0,
            lpi: 72.0,
            density: 1.0,
            misregistration_um: [150.0, 120.0],
            grain: 0.35,
        });
        let paper = RgbImg::filled(w, h, [0.94, 0.91, 0.86]);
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
        let out = render(paper, &ctx, &mut notes);
        assert!(out
            .data
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn test_riso_roller_marks_preserve_tint_after_carry_saturation() {
        let (w, h) = (96, 240);
        let mut total_ink = vec![0.0f32; w * h];
        let mut tint_rgb = vec![[0.2f32; 3]; w * h];
        // Tall saturated fluorescent-pink ink zone in the top half so carry saturates to 1.0
        let pink_t = [0.95f32, 0.08, 0.28];
        for y in 0..120 {
            for x in 0..w {
                total_ink[y * w + x] = 1.0;
                tint_rgb[y * w + x] = pink_t;
            }
        }
        let mut paper = RgbImg::filled(w, h, [0.95, 0.95, 0.95]);
        apply_roller_marks(&mut paper, &total_ink, &tint_rgb, 1.0, 300.0 / 25.4, 17);

        // Measure the left roller track center on clean white paper below the inked region
        let cx = (0.455_f32 * (w as f32)).round() as usize;
        let mut sum_r = 0.0f32;
        let mut sum_g = 0.0f32;
        let mut sum_b = 0.0f32;
        let mut cnt = 0.0f32;
        for y in 124..180 {
            let px = paper.get(cx, y);
            sum_r += px[0];
            sum_g += px[1];
            sum_b += px[2];
            cnt += 1.0;
        }
        let mean_r = sum_r / cnt;
        let mean_g = sum_g / cnt;
        let mean_b = sum_b / cnt;

        let drop_r = 0.95 - mean_r;
        let drop_g = 0.95 - mean_g;
        let drop_b = 0.95 - mean_b;
        assert!(
            drop_g > 0.03 && drop_g > drop_r * 5.0 && mean_r > mean_g + 0.025 && mean_b > mean_g,
            "roller track after carry saturation should stay pink-tinted, not washed out near-white: mean=({mean_r:.4}, {mean_g:.4}, {mean_b:.4}), drops=({drop_r:.4}, {drop_g:.4}, {drop_b:.4})"
        );
    }
}
