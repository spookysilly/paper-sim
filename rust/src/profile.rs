//! Vintage print page analyser: paper field, tile classification, 2D FFT halftone
//! screen detection, edge-width measurement, and noise/grain profiling.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};

use crate::img::{
    binary_dilation_iter, binary_erosion_iter, block_mean_gray, block_mean_rgb,
    distance_transform_edt, gaussian_filter_gray, linear_to_srgb_val, luminance_img,
    luminance_rgb, max_filter_gray, median_f32_mut, min_filter_gray, percentile, percentile_mut,
    percentiles_pair_mut, rgb_to_lab, sample_bilinear_gray, sobel_gray, srgb_to_linear_img,
    srgb_to_linear_rgb, uniform_filter_gray, BorderMode, GrayImg, RgbImg,
};
use crate::np_rng::NumpyPcg64;

pub const PAPER: u8 = 0;
pub const TYPE: u8 = 1;
pub const HALFTONE: u8 = 2;
pub const TONE: u8 = 3;
pub const SOLID: u8 = 4;
pub const OTHER: u8 = 5;

pub const SCREEN_TILE_STRENGTH: f32 = 15.0;
pub const MIN_SCREEN_STRENGTH: f64 = 120.0;
pub const MAX_WORK_PX: f64 = 40e6;

const INK_TEMPLATES: [(&str, [f64; 3]); 4] = [
    ("K", [1.0, 1.0, 1.0]),
    ("C", [1.0, 0.38, 0.16]),
    ("M", [0.12, 1.0, 0.5]),
    ("Y", [0.03, 0.12, 1.0]),
];

const DEFAULT_ANGLES: [(&str, f64); 4] = [("K", 45.0), ("C", 15.0), ("M", 75.0), ("Y", 0.0)];

// ============================================================================
// PaperModel
// ============================================================================

#[derive(Clone, Debug)]
pub struct PaperModel {
    pub rgb: RgbImg,
    pub lin: RgbImg,
    pub y_lum: GrayImg,
    pub bare: Vec<bool>,
    pub field_y: GrayImg,
    pub d: GrayImg,
    pub paper_rgb: [f32; 3],
    pub paper_lin: [f32; 3],
    pub bare_frac: f32,
    pub f: usize,
    pub field_small: RgbImg,
    pub field_y_small: GrayImg,
}

impl PaperModel {
    pub fn new(rgb: &RgbImg) -> Self {
        Self::with_options_internal(rgb, None, 2, true)
    }

    pub fn with_options(rgb: &RgbImg, thr: Option<f32>, halo: usize) -> Self {
        Self::with_options_internal(rgb, thr, halo, true)
    }

    pub(crate) fn new_for_score(rgb: &RgbImg) -> Self {
        Self::with_options_internal(rgb, None, 2, false)
    }

    fn with_options_internal(rgb: &RgbImg, thr: Option<f32>, halo: usize, keep_rgb: bool) -> Self {
        let h = rgb.h;
        let w = rgb.w;
        let lin = srgb_to_linear_img(rgb);
        let y_lum = luminance_img(&lin);

        let mut f = ((h.max(w) as f64 / 700.0).round() as usize).max(1);
        if h / f == 0 || w / f == 0 {
            f = 1;
        }

        let (envf, y_min) = rayon::join(
            || {
                let ys = block_mean_gray(&y_lum, f);
                let s = (ys.h.min(ys.w) / 22).max(5);
                let env0 = max_filter_gray(&uniform_filter_gray(&ys, 3), s);
                let env =
                    gaussian_filter_gray(&env0, s as f32 * 0.5, s as f32 * 0.5, BorderMode::Reflect);
                up_zoom_gray(&env, w, h)
            },
            || min_filter_gray(&y_lum, 2 * halo + 1),
        );

        // Two-pass bare-paper mask: first pass estimates grain, second pass refines threshold.
        let mut t = thr.unwrap_or(0.10);
        let mut bare = vec![false; w * h];
        for it in 0..2 {
            let k1 = 1.0 - t;
            let k2 = 1.0 - 2.2 * t;
            bare.par_iter_mut().enumerate().for_each(|(i, b)| {
                let ef = envf.data[i];
                *b = y_lum.data[i] > ef * k1 && y_min.data[i] > ef * k2;
            });
            if it == 0 && thr.is_none() {
                let (sum, sum2, cnt) = bare
                    .par_iter()
                    .zip(y_lum.data.par_iter())
                    .zip(envf.data.par_iter())
                    .fold(
                        || (0.0_f64, 0.0_f64, 0usize),
                        |(mut s, mut s2, mut c), ((&b, &y), &ef)| {
                            if b && ef > 0.0 {
                                let r = (y / ef - 1.0) as f64;
                                if r.is_finite() {
                                    s += r;
                                    s2 += r * r;
                                    c += 1;
                                }
                            }
                            (s, s2, c)
                        },
                    )
                    .reduce(
                        || (0.0_f64, 0.0_f64, 0usize),
                        |(s1, sq1, c1), (s2, sq2, c2)| (s1 + s2, sq1 + sq2, c1 + c2),
                    );
                let g = if cnt > 1000 {
                    let m = sum / cnt as f64;
                    ((sum2 / cnt as f64) - m * m).max(0.0).sqrt() as f32
                } else {
                    0.02
                };
                t = (4.5 * g).clamp(0.035, 0.14);
            }
        }

        // Smooth paper field (linear RGB): multi-scale normalized convolution over bare paper,
        // overlapping bare-paper color estimation concurrently.
        let ((field_small, field_y_small, field_y, d), (paper_rgb, bare_cnt)) = rayon::join(
            || {
                let (wb, lins) =
                    rayon::join(|| block_mean_bool(&bare, w, h, f), || block_mean_rgb(&lin, f));
                let field_small = fill_field_rgb(&lins, &wb);
                let field_y_small = luminance_img(&field_small);
                let field_y = up_zoom_gray(&field_y_small, w, h);

                let d_data: Vec<f32> = y_lum
                    .data
                    .par_iter()
                    .zip(field_y.data.par_iter())
                    .map(|(&y, &fy)| (1.0 - y / fy.max(1e-4)).clamp(0.0, 1.0))
                    .collect();
                let d = GrayImg::from_vec(w, h, d_data);
                (field_small, field_y_small, field_y, d)
            },
            || {
                let eroded = binary_erosion_iter(&bare, w, h, 1);
                let (bare_cnt, bp_cnt) = bare
                    .par_iter()
                    .zip(eroded.par_iter())
                    .fold(
                        || (0usize, 0usize),
                        |(bc, ec), (&b, &e)| (bc + usize::from(b), ec + usize::from(b && e)),
                    )
                    .reduce(|| (0usize, 0usize), |(a1, b1), (a2, b2)| (a1 + a2, b1 + b2));

                let paper_rgb = if bp_cnt > 100 {
                    let strip_rows = 64usize;
                    let strips: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..h)
                        .into_par_iter()
                        .step_by(strip_rows)
                        .map(|y0| {
                            let y1 = (y0 + strip_rows).min(h);
                            let i0 = y0 * w;
                            let i1 = y1 * w;
                            let mut sr = Vec::new();
                            let mut sg = Vec::new();
                            let mut sb = Vec::new();
                            for i in i0..i1 {
                                if bare[i] && eroded[i] {
                                    let p = i * 3;
                                    sr.push(rgb.data[p]);
                                    sg.push(rgb.data[p + 1]);
                                    sb.push(rgb.data[p + 2]);
                                }
                            }
                            (sr, sg, sb)
                        })
                        .collect();
                    let mut r = Vec::with_capacity(bp_cnt);
                    let mut g = Vec::with_capacity(bp_cnt);
                    let mut b = Vec::with_capacity(bp_cnt);
                    for (sr, sg, sb) in strips {
                        r.extend_from_slice(&sr);
                        g.extend_from_slice(&sg);
                        b.extend_from_slice(&sb);
                    }
                    let (mr, (mg, mb)) = rayon::join(
                        || median_f32_mut(&mut r),
                        || rayon::join(|| median_f32_mut(&mut g), || median_f32_mut(&mut b)),
                    );
                    [mr, mg, mb]
                } else {
                    let mut order: Vec<usize> = (0..(w * h)).collect();
                    let k = order.len().min(1000);
                    if k == 0 {
                        [0.9, 0.9, 0.9]
                    } else {
                        let pivot = order.len() - k;
                        order.select_nth_unstable_by(pivot, |&a, &b| {
                            y_lum.data[a].total_cmp(&y_lum.data[b])
                        });
                        median_rgb_at(rgb, &order[pivot..])
                    }
                };
                (paper_rgb, bare_cnt)
            },
        );
        let paper_lin = srgb_to_linear_rgb(paper_rgb);
        let bare_frac = bare_cnt as f32 / (w * h).max(1) as f32;

        Self {
            rgb: if keep_rgb {
                rgb.clone()
            } else {
                RgbImg::zeros(0, 0)
            },
            lin,
            y_lum,
            bare,
            field_y,
            d,
            paper_rgb,
            paper_lin,
            bare_frac,
            f,
            field_small,
            field_y_small,
        }
    }

    /// Sample the smooth linear-RGB paper field at full-resolution pixel `(y, x)`.
    pub fn field_rgb_at_pixel(&self, y: usize, x: usize) -> [f32; 3] {
        let f = self.f as f32;
        let sy = (y as f32 + 0.5) / f - 0.5;
        let sx = (x as f32 + 0.5) / f - 0.5;
        let sw = self.field_small.w;
        let sh = self.field_small.h;
        if sw == 0 || sh == 0 {
            return self.paper_lin;
        }
        let yc = sy.clamp(0.0, (sh - 1) as f32);
        let xc = sx.clamp(0.0, (sw - 1) as f32);
        let y0 = yc.floor() as usize;
        let x0 = xc.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let x1 = (x0 + 1).min(sw - 1);
        let fy = yc - y0 as f32;
        let fx = xc - x0 as f32;
        let p00 = self.field_small.get(x0, y0);
        let p01 = self.field_small.get(x1, y0);
        let p10 = self.field_small.get(x0, y1);
        let p11 = self.field_small.get(x1, y1);
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let v0 = p00[c] + (p01[c] - p00[c]) * fx;
            let v1 = p10[c] + (p11[c] - p10[c]) * fx;
            out[c] = v0 + (v1 - v0) * fy;
        }
        out
    }
}

/// Block mean directly from a boolean mask without allocating a full-resolution `f32` buffer.
fn block_mean_bool(mask: &[bool], w: usize, h: usize, f: usize) -> GrayImg {
    if f <= 1 || w == 0 || h == 0 {
        let data: Vec<f32> = mask.par_iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        return GrayImg::from_vec(w, h, data);
    }
    let nw = w / f;
    let nh = h / f;
    if nw == 0 || nh == 0 {
        return GrayImg::zeros(nw, nh);
    }
    let inv = 1.0f32 / (f * f) as f32;
    let mut out = vec![0.0f32; nw * nh];
    out.par_chunks_exact_mut(nw)
        .enumerate()
        .for_each(|(by, dst_row)| {
            let y0 = by * f;
            for (bx, slot) in dst_row.iter_mut().enumerate() {
                let x0 = bx * f;
                let mut sum = 0u32;
                for dy in 0..f {
                    let srow = &mask[(y0 + dy) * w + x0..(y0 + dy) * w + x0 + f];
                    for &b in srow {
                        sum += u32::from(b);
                    }
                }
                *slot = sum as f32 * inv;
            }
        });
    GrayImg::from_vec(nw, nh, out)
}

/// Bilinear upsampling matching `scipy.ndimage.zoom(a_small, (H/sh, W/sw), order=1)`.
fn up_zoom_gray(src: &GrayImg, dst_w: usize, dst_h: usize) -> GrayImg {
    if src.w == 0 || src.h == 0 || dst_w == 0 || dst_h == 0 {
        return GrayImg::zeros(dst_w, dst_h);
    }
    if src.w == dst_w && src.h == dst_h {
        return src.clone();
    }
    let sw = src.w;
    let sh = src.h;
    let scale_x = if dst_w > 1 {
        (sw - 1) as f32 / (dst_w - 1) as f32
    } else {
        0.0
    };
    let scale_y = if dst_h > 1 {
        (sh - 1) as f32 / (dst_h - 1) as f32
    } else {
        0.0
    };

    let x_map: Vec<(usize, usize, f32)> = (0..dst_w)
        .map(|x| {
            let sx = (x as f32 * scale_x).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            (x0, x1, sx - x0 as f32)
        })
        .collect();

    let mut out = vec![0.0f32; dst_w * dst_h];
    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = (y as f32 * scale_y).clamp(0.0, (sh - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - y0 as f32;
            let wy0 = 1.0 - fy;
            let row0 = &src.data[y0 * sw..(y0 + 1) * sw];
            let row1 = &src.data[y1 * sw..(y1 + 1) * sw];
            for (x, &(x0, x1, fx)) in x_map.iter().enumerate() {
                let wx0 = 1.0 - fx;
                let v0 = row0[x0] * wx0 + row0[x1] * fx;
                let v1 = row1[x0] * wx0 + row1[x1] * fx;
                dst_row[x] = v0 * wy0 + v1 * fy;
            }
        });
    GrayImg::from_vec(dst_w, dst_h, out)
}

/// Multi-scale normalized convolution for all 3 RGB channels sharing the denominator blurs,
/// avoiding redundant per-channel denominator blurs.
fn fill_field_rgb(lins: &RgbImg, wb: &GrayImg) -> RgbImg {
    let n = lins.h.min(lins.w) as f32;
    let s0 = (n / 60.0).max(1.5);
    let scales = [s0, n / 20.0, n / 7.0, n / 2.5];

    let xw: [GrayImg; 3] = std::array::from_fn(|c| {
        let ch = lins.channel(c);
        let data: Vec<f32> = ch.data.iter().zip(&wb.data).map(|(&a, &b)| a * b).collect();
        GrayImg::from_vec(ch.w, ch.h, data)
    });

    // Blur wb once per scale (4 blurs instead of 12) concurrently with all 3x4 channel blurs.
    let (dens, nums): (Vec<GrayImg>, Vec<Vec<GrayImg>>) = rayon::join(
        || {
            scales
                .par_iter()
                .map(|&s| gaussian_filter_gray(wb, s, s, BorderMode::Reflect))
                .collect()
        },
        || {
            (0..3)
                .into_par_iter()
                .map(|c| {
                    scales
                        .par_iter()
                        .map(|&s| gaussian_filter_gray(&xw[c], s, s, BorderMode::Reflect))
                        .collect()
                })
                .collect()
        },
    );

    let w_sum: f64 = wb.data.iter().map(|&v| v as f64).sum();
    let ch_fields: Vec<GrayImg> = (0..3)
        .into_par_iter()
        .map(|c| {
            let mut sup = dens[0].data.clone();
            let mut out: Vec<f32> = nums[c][0]
                .data
                .iter()
                .zip(&sup)
                .map(|(&num, &den)| num / den.max(1e-6))
                .collect();
            for k in 1..4 {
                for (((o, &ns), &ds), sp) in out
                    .iter_mut()
                    .zip(nums[c][k].data.iter())
                    .zip(dens[k].data.iter())
                    .zip(sup.iter_mut())
                {
                    let wide = ns / ds.max(1e-6);
                    let a = (*sp / 0.1).clamp(0.0, 1.0);
                    *o = a * *o + (1.0 - a) * wide;
                    if ds > *sp {
                        *sp = ds;
                    }
                }
            }
            if w_sum < 1.0 {
                let ch = lins.channel(c);
                let p95 = percentile(&ch.data, 95.0);
                out.fill(p95);
            }
            let out_img = GrayImg::from_vec(lins.w, lins.h, out);
            gaussian_filter_gray(&out_img, s0 * 0.5, s0 * 0.5, BorderMode::Reflect)
        })
        .collect();

    RgbImg::from_channels(&ch_fields[0], &ch_fields[1], &ch_fields[2])
}

fn median_rgb_at(rgb: &RgbImg, indices: &[usize]) -> [f32; 3] {
    if indices.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let mut r = Vec::with_capacity(indices.len());
    let mut g = Vec::with_capacity(indices.len());
    let mut b = Vec::with_capacity(indices.len());
    for &idx in indices {
        let p = idx * 3;
        r.push(rgb.data[p]);
        g.push(rgb.data[p + 1]);
        b.push(rgb.data[p + 2]);
    }
    let (mr, (mg, mb)) = rayon::join(
        || median_f32_mut(&mut r),
        || rayon::join(|| median_f32_mut(&mut g), || median_f32_mut(&mut b)),
    );
    [mr, mg, mb]
}

// ============================================================================
// Tiles & Classification
// ============================================================================

#[derive(Clone, Debug)]
pub struct TileFeatures {
    pub ny: usize,
    pub nx: usize,
    pub mean: GrayImg,
    pub dark: GrayImg,
    pub light: GrayImg,
    pub bare: GrayImg,
    pub edge: GrayImg,
    pub mid_smooth: GrayImg,
}

pub fn tile_size_for(h: usize, w: usize) -> usize {
    let n = h.min(w) as f64;
    let raw = ((n / 45.0 / 8.0).round() as isize) * 8;
    raw.clamp(24, 128) as usize
}

fn crop_gray(img: &GrayImg, w: usize, h: usize) -> GrayImg {
    if img.w == w && img.h == h {
        return img.clone();
    }
    let mut data = vec![0.0f32; w * h];
    data.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst)| {
            dst.copy_from_slice(&img.data[y * img.w..y * img.w + w]);
        });
    GrayImg::from_vec(w, h, data)
}

pub fn tile_features(pm: &PaperModel, t: usize) -> TileFeatures {
    let h = pm.d.h;
    let w = pm.d.w;
    let ny = h / t;
    let nx = w / t;
    if ny == 0 || nx == 0 {
        let z = GrayImg::zeros(nx, ny);
        return TileFeatures {
            ny,
            nx,
            mean: z.clone(),
            dark: z.clone(),
            light: z.clone(),
            bare: z.clone(),
            edge: z.clone(),
            mid_smooth: z,
        };
    }

    let hc = ny * t;
    let wc = nx * t;
    let dd = crop_gray(&pm.d, wc, hc);

    // Compute mean, dark (>0.55), light (<0.12), bare block means directly in one parallel pass.
    let inv = 1.0f32 / (t * t) as f32;
    let mut mean_data = vec![0.0f32; ny * nx];
    let mut dark_data = vec![0.0f32; ny * nx];
    let mut light_data = vec![0.0f32; ny * nx];
    let mut bare_data = vec![0.0f32; ny * nx];

    mean_data
        .par_chunks_exact_mut(nx)
        .zip(dark_data.par_chunks_exact_mut(nx))
        .zip(light_data.par_chunks_exact_mut(nx))
        .zip(bare_data.par_chunks_exact_mut(nx))
        .enumerate()
        .for_each(|(by, (((m_row, d_row), l_row), b_row))| {
            let y0 = by * t;
            for bx in 0..nx {
                let x0 = bx * t;
                let mut sm = 0.0f32;
                let mut sd = 0u32;
                let mut sl = 0u32;
                let mut sb = 0u32;
                for dy in 0..t {
                    let row_d = &dd.data[(y0 + dy) * wc + x0..(y0 + dy) * wc + x0 + t];
                    let row_b = &pm.bare[(y0 + dy) * w + x0..(y0 + dy) * w + x0 + t];
                    for dx in 0..t {
                        let v = row_d[dx];
                        sm += v;
                        if v > 0.55 {
                            sd += 1;
                        }
                        if v < 0.12 {
                            sl += 1;
                        }
                        if row_b[dx] {
                            sb += 1;
                        }
                    }
                }
                m_row[bx] = sm * inv;
                d_row[bx] = sd as f32 * inv;
                l_row[bx] = sl as f32 * inv;
                b_row[bx] = sb as f32 * inv;
            }
        });

    let (edge, mid_smooth) = rayon::join(
        || {
            let ls = gaussian_filter_gray(&dd, 0.8, 0.8, BorderMode::Reflect);
            let (gy, gx) = sobel_gray(&ls);
            let edge_bin: Vec<f32> = gy
                .data
                .par_iter()
                .zip(gx.data.par_iter())
                .map(|(&y, &x)| if y.hypot(x) / 8.0 > 0.12 { 1.0 } else { 0.0 })
                .collect();
            block_mean_gray(&GrayImg::from_vec(wc, hc, edge_bin), t)
        },
        || {
            let sm_sigma = (t as f32 / 16.0).max(1.0);
            let sm = gaussian_filter_gray(&dd, sm_sigma, sm_sigma, BorderMode::Reflect);
            let mid_bin: Vec<f32> = sm
                .data
                .par_iter()
                .map(|&v| if v > 0.1 && v < 0.85 { 1.0 } else { 0.0 })
                .collect();
            block_mean_gray(&GrayImg::from_vec(wc, hc, mid_bin), t)
        },
    );

    TileFeatures {
        ny,
        nx,
        mean: GrayImg::from_vec(nx, ny, mean_data),
        dark: GrayImg::from_vec(nx, ny, dark_data),
        light: GrayImg::from_vec(nx, ny, light_data),
        bare: GrayImg::from_vec(nx, ny, bare_data),
        edge,
        mid_smooth,
    }
}

pub fn classify(feat: &TileFeatures, amp: Option<&GrayImg>, resolved: bool) -> Vec<u8> {
    let n = feat.ny * feat.nx;
    let mut lab = vec![OTHER; n];
    for (i, slot) in lab.iter_mut().enumerate() {
        let m = feat.mean.data[i];
        let dark = feat.dark.data[i];
        let light = feat.light.data[i];
        let bare = feat.bare.data[i];
        let edge = feat.edge.data[i];
        let mids = feat.mid_smooth.data[i];

        if m < 0.035 && dark < 0.002 && bare > 0.85 {
            *slot = PAPER;
        }
        let ht = if resolved {
            if let Some(a) = amp {
                let by = i / feat.nx;
                let bx = i % feat.nx;
                let av = if bx < a.w && by < a.h {
                    a.get(bx, by)
                } else {
                    0.0
                };
                av > SCREEN_TILE_STRENGTH && m > 0.04 && m < 0.92
            } else {
                false
            }
        } else {
            false
        };
        let tone = !ht && mids > 0.7 && m > 0.1 && m < 0.9 && edge < 0.2;
        let typ = !ht
            && !tone
            && m > 0.03
            && m < 0.5
            && light > 0.45
            && dark > 0.02
            && (light + dark) > 0.62;
        if typ {
            *slot = TYPE;
        }
        if tone {
            *slot = TONE;
        }
        if ht {
            *slot = HALFTONE;
        }
        if m > 0.82 && dark > 0.8 {
            *slot = SOLID;
        }
    }
    lab
}

pub fn tiles_to_mask(
    tile_mask: &[bool],
    ntx: usize,
    nty: usize,
    t: usize,
    w: usize,
    h: usize,
) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let max_y = (nty * t).min(h);
    let max_x = (ntx * t).min(w);
    out.par_chunks_exact_mut(w)
        .enumerate()
        .take(max_y)
        .for_each(|(y, row)| {
            let ty = y / t;
            let trow = &tile_mask[ty * ntx..(ty + 1) * ntx];
            for x in 0..max_x {
                row[x] = trow[x / t];
            }
        });
    out
}

pub fn tile_grid(
    h: usize,
    w: usize,
    t: usize,
    mask: Option<&[bool]>,
    min_frac: f32,
) -> Vec<(usize, usize)> {
    if t == 0 || h < t || w < t {
        return Vec::new();
    }
    let ny = h / t;
    let nx = w / t;
    let inv = 1.0f32 / (t * t) as f32;
    (0..ny)
        .into_par_iter()
        .flat_map_iter(|ty| {
            let y = ty * t;
            let mut row_out = Vec::new();
            for tx in 0..nx {
                let x = tx * t;
                let ok = match mask {
                    None => true,
                    Some(m) => {
                        let mut cnt = 0usize;
                        for dy in 0..t {
                            let row = &m[(y + dy) * w + x..(y + dy) * w + x + t];
                            for &b in row {
                                cnt += usize::from(b);
                            }
                        }
                        cnt as f32 * inv >= min_frac
                    }
                };
                if ok {
                    row_out.push((y, x));
                }
            }
            row_out
        })
        .collect()
}

// ============================================================================
// 2D FFT & Spectra (rustfft + rayon)
// ============================================================================

fn hann_2d(t: usize) -> Vec<f64> {
    if t <= 1 {
        return vec![1.0; t * t];
    }
    let denom = (t - 1) as f64;
    let h1d: Vec<f64> = (0..t)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos())
        .collect();
    let mut out = vec![0.0f64; t * t];
    for y in 0..t {
        for x in 0..t {
            out[y * t + x] = h1d[y] * h1d[x];
        }
    }
    out
}

/// Interior Hann window matching `np.hanning(t + 2)[1:-1]`.
fn hann_inner_2d(t: usize) -> Vec<f64> {
    let denom = (t + 1) as f64;
    let h1d: Vec<f64> = (1..=t)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos())
        .collect();
    let mut out = vec![0.0f64; t * t];
    for y in 0..t {
        for x in 0..t {
            out[y * t + x] = h1d[y] * h1d[x];
        }
    }
    out
}

struct FftWorkBufs {
    buf: Vec<Complex<f64>>,
    trans: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

impl FftWorkBufs {
    fn new(n: usize, scratch_len: usize) -> Self {
        Self {
            buf: vec![Complex::new(0.0, 0.0); n],
            trans: vec![Complex::new(0.0, 0.0); n],
            scratch: vec![Complex::new(0.0, 0.0); scratch_len],
        }
    }
}

/// Compute fftshifted 2D power spectrum `|FFT2((tile - mean) * win)|^2` for one `t x t` tile.
fn tile_power_fft_f64(
    tile: &[f32],
    t: usize,
    win: &[f64],
    fft: &dyn rustfft::Fft<f64>,
    work: &mut FftWorkBufs,
    out_shifted: &mut [f64],
) {
    let n = t * t;
    let mean = tile.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    for ((dst, &val), &w) in work.buf.iter_mut().zip(tile.iter()).zip(win.iter()) {
        *dst = Complex::new((val as f64 - mean) * w, 0.0);
    }
    // Row FFTs
    for y in 0..t {
        fft.process_with_scratch(&mut work.buf[y * t..(y + 1) * t], &mut work.scratch);
    }
    // Transpose into `trans` so columns are contiguous
    for y in 0..t {
        for x in 0..t {
            work.trans[x * t + y] = work.buf[y * t + x];
        }
    }
    // Column FFTs
    for x in 0..t {
        fft.process_with_scratch(&mut work.trans[x * t..(x + 1) * t], &mut work.scratch);
    }
    // Power & fftshift: index (y, x) -> ((y + t/2) % t, (x + t/2) % t)
    let half = t / 2;
    for x in 0..t {
        let sx = (x + half) % t;
        let col = &work.trans[x * t..(x + 1) * t];
        for (y, &c) in col.iter().enumerate() {
            let sy = (y + half) % t;
            out_shifted[sy * t + sx] = c.re * c.re + c.im * c.im;
        }
    }
}

fn power_spectrum_tiles_f64(tiles: &[GrayImg]) -> (usize, Vec<f64>) {
    if tiles.is_empty() {
        return (0, Vec::new());
    }
    let t = tiles[0].w;
    if t == 0 || tiles[0].h != t {
        return (t, vec![0.0; t * t]);
    }
    let win = hann_2d(t);
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(t);
    let scratch_len = fft.get_inplace_scratch_len();
    let n = t * t;

    let sum_spec: Vec<f64> = tiles
        .par_iter()
        .fold(
            || {
                (
                    vec![0.0f64; n],
                    FftWorkBufs::new(n, scratch_len),
                    vec![0.0f64; n],
                )
            },
            |(mut acc, mut work, mut tmp), tile| {
                if tile.w == t && tile.h == t {
                    tile_power_fft_f64(&tile.data, t, &win, fft.as_ref(), &mut work, &mut tmp);
                    for (a, &v) in acc.iter_mut().zip(tmp.iter()) {
                        *a += v;
                    }
                }
                (acc, work, tmp)
            },
        )
        .map(|(acc, _, _)| acc)
        .reduce(
            || vec![0.0f64; n],
            |mut a, b| {
                for (dst, &v) in a.iter_mut().zip(b.iter()) {
                    *dst += v;
                }
                a
            },
        );

    let inv = 1.0 / tiles.len() as f64;
    let avg = sum_spec.into_iter().map(|v| v * inv).collect();
    (t, avg)
}

/// Mean Hann-windowed 2D power spectrum (fftshifted) across a slice of square tiles.
pub fn power_spectrum_tiles(tiles: &[GrayImg]) -> GrayImg {
    let (t, avg) = power_spectrum_tiles_f64(tiles);
    GrayImg::from_vec(t, t, avg.into_iter().map(|v| v as f32).collect())
}

fn radial_profile_f64(p: &[f64], t: usize, use_median: bool) -> Vec<f64> {
    let c = t / 2;
    let nb = c + 1;
    let mut bins: Vec<Vec<f64>> = vec![Vec::new(); nb];
    for y in 0..t {
        let dy = y as f64 - c as f64;
        for x in 0..t {
            let dx = x as f64 - c as f64;
            let ri = dy.hypot(dx).round() as usize;
            if ri <= c {
                bins[ri].push(p[y * t + x]);
            }
        }
    }
    bins.into_iter()
        .map(|mut b| {
            if b.is_empty() {
                f64::NAN
            } else if use_median {
                median_f64_mut(&mut b)
            } else {
                b.iter().sum::<f64>() / b.len() as f64
            }
        })
        .collect()
}

fn whiten_f64(p: &[f64], t: usize) -> Vec<f64> {
    let prof = radial_profile_f64(p, t, true);
    let max_finite = prof
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    let prof_clean: Vec<f64> = prof
        .into_iter()
        .map(|v| if v.is_finite() { v } else { max_finite })
        .collect();

    let c = t / 2;
    let max_idx = (prof_clean.len() - 1) as f64;
    let mut out = vec![0.0f64; t * t];
    for y in 0..t {
        let dy = y as f64 - c as f64;
        for x in 0..t {
            let dx = x as f64 - c as f64;
            let r = dy.hypot(dx).clamp(0.0, max_idx);
            let lo = r.floor() as usize;
            let hi = (lo + 1).min(prof_clean.len() - 1);
            let frac = r - lo as f64;
            let base = prof_clean[lo] * (1.0 - frac) + prof_clean[hi] * frac;
            out[y * t + x] = p[y * t + x] / base.max(1e-20);
        }
    }
    out
}

/// Log-binned radial mean power spectrum of square tiles; returns `(freqs_cycles_per_px, power)`.
pub fn radial_spectrum(tiles: &[GrayImg], nbins: usize) -> (Vec<f64>, Vec<f64>) {
    let (t, p) = power_spectrum_tiles_f64(tiles);
    if t == 0 || nbins == 0 {
        return (Vec::new(), Vec::new());
    }
    let prof = radial_profile_f64(&p, t, false);
    let f_min = 2.0 / t as f64;
    let f_max = 0.5_f64;
    let ratio = f_max / f_min;
    let edges: Vec<f64> = (0..=nbins)
        .map(|i| f_min * ratio.powf(i as f64 / nbins as f64))
        .collect();

    let mut freqs = Vec::with_capacity(nbins);
    let mut out = Vec::with_capacity(nbins);
    for i in 0..nbins {
        let a = edges[i];
        let b = edges[i + 1];
        freqs.push((a * b).sqrt());
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for (k, &pv) in prof.iter().enumerate() {
            let fk = k as f64 / t as f64;
            if fk >= a && fk < b && pv.is_finite() {
                sum += pv;
                cnt += 1;
            }
        }
        out.push(if cnt > 0 { sum / cnt as f64 } else { f64::NAN });
    }
    (freqs, out)
}

// ============================================================================
// Halftone Screen Detection & Per-Tile Screen Strength
// ============================================================================

#[derive(Clone, Debug)]
pub struct ScreenPeak {
    pub fx: f64,
    pub fy: f64,
    pub period: f64,
    pub angle_deg: f64,
    pub ratio: f64,
    pub partner_ratio: f64,
    pub signature: [f64; 3],
    pub channel: Option<usize>,
}

fn subpix_peak(p: &[f64], t: usize, y: usize, x: usize) -> (f64, f64) {
    let par = |a: f64, b: f64, c: f64| -> f64 {
        let d = a - 2.0 * b + c;
        if d >= 0.0 {
            0.0
        } else {
            (0.5 * (a - c) / d).clamp(-0.5, 0.5)
        }
    };
    let at = |yy: usize, xx: usize| -> f64 { p[yy * t + xx].max(1e-30).ln() };
    let ym1 = (y + t - 1) % t;
    let yp1 = (y + 1) % t;
    let xm1 = (x + t - 1) % t;
    let xp1 = (x + 1) % t;
    let dy = par(at(ym1, x), at(y, x), at(yp1, x));
    let dx = par(at(y, xm1), at(y, x), at(y, xp1));
    (y as f64 + dy, x as f64 + dx)
}

fn peak_near(p: &[f64], t: usize, x: f64, y: f64, rad: isize) -> f64 {
    if !x.is_finite() || !y.is_finite() {
        return 0.0;
    }
    let xi = x.round() as isize;
    let yi = y.round() as isize;
    if xi < rad || xi >= t as isize - rad || yi < rad || yi >= t as isize - rad {
        return 0.0;
    }
    let mut best = 0.0_f64;
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let v = p[(yi + dy) as usize * t + (xi + dx) as usize];
            if v > best {
                best = v;
            }
        }
    }
    best
}

fn reflect_idx(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let p = (2 * n) as isize;
    let m = i.rem_euclid(p) as usize;
    if m < n {
        m
    } else {
        2 * n - 1 - m
    }
}

fn max_3x3_reflect(p: &[f64], t: usize, y: usize, x: usize) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for dy in -1..=1_isize {
        let yy = reflect_idx(y as isize + dy, t);
        let row = &p[yy * t..(yy + 1) * t];
        for dx in -1..=1_isize {
            let xx = reflect_idx(x as isize + dx, t);
            let v = row[xx];
            if v > best {
                best = v;
            }
        }
    }
    best
}

fn find_screen_peaks(
    pw: &[f64],
    t: usize,
    max_peaks: usize,
    min_ratio: f64,
    min_period: f64,
    max_period: f64,
) -> Vec<ScreenPeak> {
    let c = t / 2;
    let r_min = t as f64 / max_period;
    let r_max = t as f64 / min_period;
    let mut s = vec![0.0_f64; t * t];
    for y in 0..t {
        let fy = c as isize - y as isize;
        for x in 0..t {
            let fx = x as isize - c as isize;
            let r = (fx as f64).hypot(fy as f64);
            let ok = r >= r_min && r <= r_max && (fy > 0 || (fy == 0 && fx > 0));
            if ok {
                let v = pw[y * t + x];
                if v.is_finite() {
                    s[y * t + x] = v;
                }
            }
        }
    }
    // Suppress JPEG 8x8 grid harmonics on the axes at multiples of T/8
    for k in 1..5usize {
        for &(py, px) in &[
            (c as isize, (c + k * t / 8) as isize),
            (c as isize - (k * t / 8) as isize, c as isize),
        ] {
            let y0 = (py - 1).max(0) as usize;
            let y1 = (py + 2).clamp(0, t as isize) as usize;
            let x0 = (px - 1).max(0) as usize;
            let x1 = (px + 2).clamp(0, t as isize) as usize;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    s[yy * t + xx] *= 0.15;
                }
            }
        }
    }

    let mut peaks = Vec::new();
    let mut lattice: Vec<(f64, f64)> = Vec::new();

    for _ in 0..(max_peaks * 3) {
        if peaks.len() >= max_peaks {
            break;
        }
        let mut best_i = 0usize;
        let mut best_val = 0.0_f64;
        for (i, &v) in s.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_i = i;
            }
        }
        if best_val < min_ratio {
            break;
        }
        let y = best_i / t;
        let x = best_i % t;
        let (ys, xs) = subpix_peak(pw, t, y, x);
        let vfx = xs - c as f64;
        let vfy = c as f64 - ys;

        let mut is_h = false;
        for &(bx, by) in &lattice {
            for a in -3..=3_i32 {
                for b in -3..=3_i32 {
                    if a == 0 && b == 0 {
                        continue;
                    }
                    let af = a as f64;
                    let bf = b as f64;
                    let hx = af * bx - bf * by;
                    let hy = af * by + bf * bx;
                    if (vfx - hx).hypot(vfy - hy) < 1.6 || (vfx + hx).hypot(vfy + hy) < 1.6 {
                        is_h = true;
                    }
                }
            }
        }

        let rad = (0.06 * vfx.hypot(vfy)).max(1.5) as isize;
        let zero_box = |arr: &mut [f64], cy: isize, cx: isize| {
            let y0 = (cy - rad - 1).max(0) as usize;
            let y1 = (cy + rad + 2).clamp(0, t as isize) as usize;
            let x0 = (cx - rad - 1).max(0) as usize;
            let x1 = (cx + rad + 2).clamp(0, t as isize) as usize;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    arr[yy * t + xx] = 0.0;
                }
            }
        };
        zero_box(&mut s, y as isize, x as isize);
        let my = ((2 * c) as isize - y as isize).rem_euclid(t as isize);
        let mx = ((2 * c) as isize - x as isize).rem_euclid(t as isize);
        zero_box(&mut s, my, mx);

        if is_h {
            continue;
        }

        let f = vfx.hypot(vfy) / t as f64;
        let ang = vfy.atan2(vfx).to_degrees();
        let px_ = -vfy;
        let py_ = vfx;
        let pr1 = peak_near(pw, t, c as f64 + px_, c as f64 - py_, 1);
        let pr2 = peak_near(pw, t, c as f64 - px_, c as f64 + py_, 1);
        let partner = pr1.max(pr2);
        let pw_val = pw[y * t + x];
        peaks.push(ScreenPeak {
            fx: vfx / t as f64,
            fy: vfy / t as f64,
            period: 1.0 / f,
            angle_deg: ang,
            ratio: pw_val,
            partner_ratio: partner / pw_val.max(1e-9),
            signature: [1.0, 1.0, 1.0],
            channel: None,
        });
        lattice.push((vfx, vfy));
    }

    peaks
}

fn merge_peaks(mut peaks: Vec<ScreenPeak>) -> Vec<ScreenPeak> {
    peaks.sort_by(|a, b| b.ratio.total_cmp(&a.ratio));
    let mut out: Vec<ScreenPeak> = Vec::new();
    for p in peaks {
        let mut dup = false;
        for q in &out {
            let candidates = [
                (q.fx, q.fy),
                (-q.fy, q.fx),
                (q.fy, -q.fx),
                (-q.fx, -q.fy),
            ];
            for &(ax, ay) in &candidates {
                if (p.fx - ax).hypot(p.fy - ay) < 0.04 * ax.hypot(ay) + 1e-4 {
                    dup = true;
                    break;
                }
            }
            if dup {
                break;
            }
        }
        if !dup {
            out.push(p);
        }
    }
    out
}

fn filter_harmonics(mut peaks: Vec<ScreenPeak>) -> Vec<ScreenPeak> {
    peaks.sort_by(|a, b| a.fx.hypot(a.fy).total_cmp(&b.fx.hypot(b.fy)));
    let mut keep: Vec<ScreenPeak> = Vec::new();
    for p in peaks {
        let vn = p.fx.hypot(p.fy);
        let mut harm = false;
        for q in &keep {
            let (b1x, b1y) = (q.fx, q.fy);
            let (b2x, b2y) = (-q.fy, q.fx);
            'outer: for a in -3..=3_i32 {
                for b in -3..=3_i32 {
                    if a.abs() + b.abs() < 2 {
                        continue;
                    }
                    let hx = a as f64 * b1x + b as f64 * b2x;
                    let hy = a as f64 * b1y + b as f64 * b2y;
                    if (p.fx - hx).hypot(p.fy - hy) < 0.035 * vn
                        || (p.fx + hx).hypot(p.fy + hy) < 0.035 * vn
                    {
                        harm = true;
                        break 'outer;
                    }
                }
            }
            if harm {
                break;
            }
        }
        if !harm {
            keep.push(p);
        }
    }
    keep
}

/// Maximise summed Hann-windowed DFT power of tiles around `(fx, fy)` via 2D Nelder-Mead,
/// using separable complex exponentials for speed.
fn refine_frequency(tiles: &[Vec<f64>], t: usize, fx: f64, fy: f64) -> (f64, f64) {
    if tiles.is_empty() || t == 0 {
        return (fx, fy);
    }
    let n_sub = tiles.len().min(160);
    let win = hann_inner_2d(t);
    let sw: Vec<Vec<f64>> = tiles[..n_sub]
        .par_iter()
        .map(|tile| tile.iter().zip(&win).map(|(&a, &w)| a * w).collect())
        .collect();

    let eval_slice = |ex_re: &[f64], ex_im: &[f64], ey_re: &[f64], ey_im: &[f64]| -> f64 {
        let power: f64 = sw
            .par_iter()
            .map(|tile| {
                let mut sum_re = 0.0_f64;
                let mut sum_im = 0.0_f64;
                for y in 0..t {
                    let row = &tile[y * t..(y + 1) * t];
                    let mut rx = 0.0_f64;
                    let mut ix = 0.0_f64;
                    for x in 0..t {
                        let val = row[x];
                        rx += val * ex_re[x];
                        ix += val * ex_im[x];
                    }
                    let cy = ey_re[y];
                    let sy = ey_im[y];
                    sum_re += rx * cy - ix * sy;
                    sum_im += rx * sy + ix * cy;
                }
                sum_re * sum_re + sum_im * sum_im
            })
            .sum();
        -power
    };

    let eval = |v: [f64; 2]| -> f64 {
        if t <= 128 {
            let mut ex_re = [0.0f64; 128];
            let mut ex_im = [0.0f64; 128];
            let mut ey_re = [0.0f64; 128];
            let mut ey_im = [0.0f64; 128];
            for i in 0..t {
                let (sx, cx) = (-2.0 * PI * v[0] * i as f64).sin_cos();
                ex_re[i] = cx;
                ex_im[i] = sx;
                let (sy, cy) = (2.0 * PI * v[1] * i as f64).sin_cos();
                ey_re[i] = cy;
                ey_im[i] = sy;
            }
            eval_slice(&ex_re[..t], &ex_im[..t], &ey_re[..t], &ey_im[..t])
        } else {
            let mut ex_re = vec![0.0f64; t];
            let mut ex_im = vec![0.0f64; t];
            let mut ey_re = vec![0.0f64; t];
            let mut ey_im = vec![0.0f64; t];
            for i in 0..t {
                let (sx, cx) = (-2.0 * PI * v[0] * i as f64).sin_cos();
                ex_re[i] = cx;
                ex_im[i] = sx;
                let (sy, cy) = (2.0 * PI * v[1] * i as f64).sin_cos();
                ey_re[i] = cy;
                ey_im[i] = sy;
            }
            eval_slice(&ex_re, &ex_im, &ey_re, &ey_im)
        }
    };

    let step = 0.3 / t as f64;
    let mut simp = [[fx, fy], [fx + step, fy], [fx, fy + step]];
    let mut fvals = [eval(simp[0]), eval(simp[1]), eval(simp[2])];

    for _ in 0..300 {
        // Sort vertices so fvals[0] <= fvals[1] <= fvals[2]
        let mut idx = [0usize, 1, 2];
        idx.sort_by(|&a, &b| fvals[a].total_cmp(&fvals[b]));
        let s0 = simp[idx[0]];
        let s1 = simp[idx[1]];
        let s2 = simp[idx[2]];
        let f0 = fvals[idx[0]];
        let f1 = fvals[idx[1]];
        let f2 = fvals[idx[2]];
        simp = [s0, s1, s2];
        fvals = [f0, f1, f2];

        let max_dx = (s1[0] - s0[0])
            .abs()
            .max((s1[1] - s0[1]).abs())
            .max((s2[0] - s0[0]).abs())
            .max((s2[1] - s0[1]).abs());
        let max_df = (f1 - f0).abs().max((f2 - f0).abs());
        if max_dx <= 1e-6 && max_df <= 1e-12 {
            break;
        }

        // Centroid of best two
        let c = [0.5 * (s0[0] + s1[0]), 0.5 * (s0[1] + s1[1])];
        // Reflection
        let xr = [c[0] + (c[0] - s2[0]), c[1] + (c[1] - s2[1])];
        let fr = eval(xr);
        if fr < f0 {
            // Expansion
            let xe = [c[0] + 2.0 * (xr[0] - c[0]), c[1] + 2.0 * (xr[1] - c[1])];
            let fe = eval(xe);
            if fe < fr {
                simp[2] = xe;
                fvals[2] = fe;
            } else {
                simp[2] = xr;
                fvals[2] = fr;
            }
        } else if fr < f1 {
            simp[2] = xr;
            fvals[2] = fr;
        } else {
            // Contraction
            let mut shrink = false;
            if fr < f2 {
                let xc = [c[0] + 0.5 * (xr[0] - c[0]), c[1] + 0.5 * (xr[1] - c[1])];
                let fc = eval(xc);
                if fc <= fr {
                    simp[2] = xc;
                    fvals[2] = fc;
                } else {
                    shrink = true;
                }
            } else {
                let xc = [c[0] - 0.5 * (c[0] - s2[0]), c[1] - 0.5 * (c[1] - s2[1])];
                let fc = eval(xc);
                if fc < f2 {
                    simp[2] = xc;
                    fvals[2] = fc;
                } else {
                    shrink = true;
                }
            }
            if shrink {
                for j in 1..3 {
                    simp[j] = [
                        s0[0] + 0.5 * (simp[j][0] - s0[0]),
                        s0[1] + 0.5 * (simp[j][1] - s0[1]),
                    ];
                    fvals[j] = eval(simp[j]);
                }
            }
        }
    }

    let best = simp[0];
    let max_move = 1.5 / t as f64;
    if (best[0] - fx).hypot(best[1] - fy) > max_move {
        (fx, fy)
    } else {
        (best[0], best[1])
    }
}

/// Principal eigenvector magnitude of the 3x3 Hermitian cross-spectrum at `(fx, fy)`.
fn ink_signature(dens_tiles: &[&RgbImg], t: usize, fx: f64, fy: f64) -> [f64; 3] {
    if dens_tiles.is_empty() || t == 0 {
        return [1.0, 1.0, 1.0];
    }
    let win = hann_2d(t);
    let mut e_re = vec![0.0f64; t * t];
    let mut e_im = vec![0.0f64; t * t];
    for y in 0..t {
        for x in 0..t {
            let a = -2.0 * PI * (fx * x as f64 - fy * y as f64);
            let (s, c) = a.sin_cos();
            let w = win[y * t + x];
            e_re[y * t + x] = w * c;
            e_im[y * t + x] = w * s;
        }
    }

    let mut cov = [[Complex::new(0.0f64, 0.0f64); 3]; 3];
    let n = (t * t) as f64;
    for tile in dens_tiles {
        let mut mean = [0.0f64; 3];
        for px in tile.data.as_chunks::<3>().0 {
            mean[0] += px[0] as f64;
            mean[1] += px[1] as f64;
            mean[2] += px[2] as f64;
        }
        for m in &mut mean {
            *m /= n;
        }
        let mut f_vec = [Complex::new(0.0f64, 0.0f64); 3];
        for (idx, px) in tile.data.as_chunks::<3>().0.iter().enumerate() {
            let er = e_re[idx];
            let ei = e_im[idx];
            for c in 0..3 {
                let d = px[c] as f64 - mean[c];
                f_vec[c].re += d * er;
                f_vec[c].im += d * ei;
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += f_vec[i] * f_vec[j].conj();
            }
        }
    }

    // Power iteration on Hermitian PSD 3x3 matrix `cov` to find principal eigenvector
    let mut v = [
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
    ];
    for _ in 0..40 {
        let mut nv = [Complex::new(0.0, 0.0); 3];
        for i in 0..3 {
            for j in 0..3 {
                nv[i] += cov[i][j] * v[j];
            }
        }
        let norm = (nv[0].norm_sqr() + nv[1].norm_sqr() + nv[2].norm_sqr()).sqrt();
        if norm < 1e-18 {
            return [1.0, 1.0, 1.0];
        }
        for i in 0..3 {
            v[i] = nv[i] / norm;
        }
    }
    let mags = [v[0].norm(), v[1].norm(), v[2].norm()];
    let mx = mags[0].max(mags[1]).max(mags[2]).max(1e-9);
    [mags[0] / mx, mags[1] / mx, mags[2] / mx]
}

fn detect_screens_full(
    d: &GrayImg,
    dens: Option<&[RgbImg]>,
    corners: &[(usize, usize)],
    t_sz: usize,
    min_period: f64,
    allow_line: bool,
) -> (Vec<ScreenPeak>, usize) {
    if corners.len() < 4 || t_sz < 8 {
        return (Vec::new(), 0);
    }

    let c = t_sz / 2;
    let n_pix = t_sz * t_sz;
    let win = hann_2d(t_sz);

    // Precompute ring index and ring counts
    let mut ri = vec![0usize; n_pix];
    let mut max_ri = 0usize;
    for y in 0..t_sz {
        let dy = y as f64 - c as f64;
        for x in 0..t_sz {
            let dx = x as f64 - c as f64;
            let r = dy.hypot(dx).round() as usize;
            ri[y * t_sz + x] = r;
            if r > max_ri {
                max_ri = r;
            }
        }
    }
    let nb = max_ri + 1;
    let mut ring_cnt = vec![0usize; nb];
    for &r in &ri {
        ring_cnt[r] += 1;
    }

    // Band mask with JPEG 8x8 exclusions
    let r_max = t_sz as f64 / min_period;
    let mut band = vec![false; n_pix];
    for y in 0..t_sz {
        let fy = c as isize - y as isize;
        for x in 0..t_sz {
            let fx = x as isize - c as isize;
            let r = (fx as f64).hypot(fy as f64);
            if r >= 4.0 && r <= r_max && (fy > 0 || (fy == 0 && fx > 0)) {
                band[y * t_sz + x] = true;
            }
        }
    }
    for k in 1..5usize {
        let x_start = (c + k * t_sz / 8).saturating_sub(1);
        let x_end = (c + k * t_sz / 8 + 2).min(t_sz);
        for yy in c.saturating_sub(1)..(c + 2).min(t_sz) {
            for xx in x_start..x_end {
                band[yy * t_sz + xx] = false;
            }
        }
        let y_start = (c as isize - (k * t_sz / 8) as isize - 1).max(0) as usize;
        let y_end = (c as isize - (k * t_sz / 8) as isize + 2).clamp(0, t_sz as isize) as usize;
        for yy in y_start..y_end {
            for xx in c.saturating_sub(1)..(c + 2).min(t_sz) {
                band[yy * t_sz + xx] = false;
            }
        }
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(t_sz);
    let scratch_len = fft.get_inplace_scratch_len();

    struct TileVote {
        power: Vec<f64>,
        strong: bool,
        rb: i32,
        ab: i32,
    }

    let votes_per_tile: Vec<TileVote> = corners
        .par_iter()
        .map_init(
            || {
                (
                    vec![0.0f32; n_pix],
                    FftWorkBufs::new(n_pix, scratch_len),
                    vec![0.0f64; nb],
                    vec![0.0f64; nb],
                    vec![0.0f64; n_pix],
                )
            },
            |(tile, work, log_sum, base, pw), &(y0, x0)| {
                for dy in 0..t_sz {
                    let src = &d.data[(y0 + dy) * d.w + x0..(y0 + dy) * d.w + x0 + t_sz];
                    tile[dy * t_sz..(dy + 1) * t_sz].copy_from_slice(src);
                }
                let mut power = vec![0.0f64; n_pix];
                tile_power_fft_f64(tile, t_sz, &win, fft.as_ref(), work, &mut power);

                log_sum.fill(0.0);
                for (&p, &r) in power.iter().zip(ri.iter()) {
                    log_sum[r] += (p + 1e-12).ln();
                }
                for ((b, &ls), &rc) in base.iter_mut().zip(log_sum.iter()).zip(ring_cnt.iter()) {
                    *b = (ls / rc.max(1) as f64).exp();
                }
                let mut best_i = 0usize;
                let mut best_ratio = 0.0_f64;
                for i in 0..n_pix {
                    let v = power[i] / base[ri[i]].max(1e-20) / 1.8;
                    pw[i] = v;
                    if band[i] && v > best_ratio {
                        best_ratio = v;
                        best_i = i;
                    }
                }
                let py = best_i / t_sz;
                let px = best_i % t_sz;
                let vfx = px as isize - c as isize;
                let vfy = c as isize - py as isize;
                let rad = (vfx as f64).hypot(vfy as f64);
                let ang = (vfy as f64).atan2(vfx as f64).to_degrees().rem_euclid(90.0);

                let qx = c as isize - vfy;
                let qy = c as isize - vfx;
                let qx2 = c as isize + vfy;
                let qy2 = c as isize + vfx;
                let okq = qx >= 0 && qx < t_sz as isize && qy >= 0 && qy < t_sz as isize;
                let partner = if okq {
                    let p1 = max_3x3_reflect(pw, t_sz, qy as usize, qx as usize);
                    let p2 = max_3x3_reflect(
                        pw,
                        t_sz,
                        qy2.clamp(0, (t_sz - 1) as isize) as usize,
                        qx2.clamp(0, (t_sz - 1) as isize) as usize,
                    );
                    p1.max(p2)
                } else {
                    0.0
                };

                let strong = best_ratio > 30.0 && (partner > 0.15 * best_ratio || allow_line);
                let rb = rad.round() as i32;
                let ab = ((ang / 3.0).round() as i32).rem_euclid(30);
                TileVote {
                    power,
                    strong,
                    rb,
                    ab,
                }
            },
        )
        .collect();

    let strong_indices: Vec<usize> = votes_per_tile
        .iter()
        .enumerate()
        .filter_map(|(i, tv)| if tv.strong { Some(i) } else { None })
        .collect();
    let total = strong_indices.len();
    if total < 3 {
        return (Vec::new(), 0);
    }

    let mut vote_map: HashMap<i32, usize> = HashMap::new();
    for &i in &strong_indices {
        let key = votes_per_tile[i].rb * 100 + votes_per_tile[i].ab;
        *vote_map.entry(key).or_insert(0) += 1;
    }

    let neigh = |k: i32| -> usize {
        let r_ = k.div_euclid(100);
        let a_ = k.rem_euclid(100);
        let mut s = 0usize;
        for dr in -1..=1 {
            for da in -1..=1 {
                let nk = (r_ + dr) * 100 + (a_ + da).rem_euclid(30);
                s += vote_map.get(&nk).copied().unwrap_or(0);
            }
        }
        s
    };

    let mut scored: Vec<(usize, i32)> = vote_map.keys().map(|&k| (neigh(k), k)).collect();
    scored.sort_by(|a, b| b.cmp(a));

    let min_votes = (0.08 * total as f64).max(3.0);
    let mut winners: Vec<(i32, i32)> = Vec::new();
    for (cnt, k) in scored {
        if (cnt as f64) < min_votes {
            break;
        }
        let r_ = k.div_euclid(100);
        let a_ = k.rem_euclid(100);
        let near = winners.iter().any(|&(r2, a2)| {
            let da = (a_ - a2).abs();
            (r_ - r2).abs() <= 1 && da.min(30 - da) <= 1
        });
        if !near {
            winners.push((r_, a_));
        }
    }

    let mut sel_indices = Vec::new();
    for &i in &strong_indices {
        let rb = votes_per_tile[i].rb;
        let ab = votes_per_tile[i].ab;
        let ok = winners.iter().any(|&(r_, a_)| {
            let da = (ab - a_).abs();
            (rb - r_).abs() <= 1 && da.min(30 - da) <= 1
        });
        if ok {
            sel_indices.push(i);
        }
    }

    let tiles_used = sel_indices.len();
    if tiles_used == 0 {
        return (Vec::new(), 0);
    }

    // Averaged whitened luminance spectrum over selected tiles
    let mut mean_p = vec![0.0f64; n_pix];
    for &i in &sel_indices {
        let p = &votes_per_tile[i].power;
        for j in 0..n_pix {
            mean_p[j] += p[j];
        }
    }
    let inv_sel = 1.0 / tiles_used as f64;
    for v in &mut mean_p {
        *v *= inv_sel;
    }

    let pl = whiten_f64(&mean_p, t_sz);
    let mut all_found =
        find_screen_peaks(&pl, t_sz, 6, 8.0, min_period, t_sz as f64 / 4.0);

    // Per-channel density spectra for colour pages
    if let Some(dens_all) = dens {
        for ch in 0..3 {
            let ch_tiles: Vec<GrayImg> = sel_indices
                .iter()
                .map(|&i| dens_all[i].channel(ch))
                .collect();
            let (_, pc_raw) = power_spectrum_tiles_f64(&ch_tiles);
            let pc = whiten_f64(&pc_raw, t_sz);
            for mut pk in find_screen_peaks(&pc, t_sz, 5, 8.0, min_period, t_sz as f64 / 4.0) {
                pk.channel = Some(ch);
                all_found.push(pk);
            }
        }
    }

    let mut peaks = filter_harmonics(merge_peaks(all_found));
    if !allow_line {
        peaks.retain(|p| p.partner_ratio > 0.12);
    }
    if peaks.is_empty() {
        return (Vec::new(), tiles_used);
    }

    let p0 = peaks
        .iter()
        .max_by(|a, b| a.ratio.total_cmp(&b.ratio))
        .unwrap()
        .period;
    peaks.retain(|p| {
        let r = p.period / p0;
        r > 0.8 && r < 1.25
    });

    // Zero-mean selected luminance tiles for frequency refinement
    let src_tiles: Vec<Vec<f64>> = sel_indices
        .iter()
        .map(|&i| {
            let (y0, x0) = corners[i];
            let mut v = Vec::with_capacity(n_pix);
            let mut sum = 0.0_f64;
            for dy in 0..t_sz {
                let row = &d.data[(y0 + dy) * d.w + x0..(y0 + dy) * d.w + x0 + t_sz];
                for &val in row {
                    let f = val as f64;
                    sum += f;
                    v.push(f);
                }
            }
            let mean = sum / n_pix as f64;
            for val in &mut v {
                *val -= mean;
            }
            v
        })
        .collect();

    let dens_sel: Option<Vec<&RgbImg>> = dens.map(|da| sel_indices.iter().map(|&i| &da[i]).collect());

    for pk in &mut peaks {
        let (rfx, rfy) = if let (Some(ds), Some(ch)) = (&dens_sel, pk.channel) {
            let ch_tiles: Vec<Vec<f64>> = ds
                .iter()
                .map(|tile| {
                    let mut v = Vec::with_capacity(n_pix);
                    let mut sum = 0.0_f64;
                    for px in tile.data.as_chunks::<3>().0 {
                        let f = px[ch] as f64;
                        sum += f;
                        v.push(f);
                    }
                    let mean = sum / n_pix as f64;
                    for val in &mut v {
                        *val -= mean;
                    }
                    v
                })
                .collect();
            refine_frequency(&ch_tiles, t_sz, pk.fx, pk.fy)
        } else {
            refine_frequency(&src_tiles, t_sz, pk.fx, pk.fy)
        };
        pk.fx = rfx;
        pk.fy = rfy;
        let f = rfx.hypot(rfy);
        pk.period = 1.0 / f;
        pk.angle_deg = rfy.atan2(rfx).to_degrees();
        if let Some(ds) = &dens_sel {
            pk.signature = ink_signature(ds, t_sz, pk.fx, pk.fy);
        } else {
            pk.signature = [1.0, 1.0, 1.0];
        }
    }

    peaks.sort_by(|a, b| b.ratio.total_cmp(&a.ratio));
    (peaks, tiles_used)
}

pub fn detect_screens(d: &GrayImg, corners: &[(usize, usize)], t_sz: usize) -> Vec<ScreenPeak> {
    detect_screens_full(d, None, corners, t_sz, 2.1, false).0
}

pub fn tile_screen_strength(d: &GrayImg, t: usize, period: f32, allow_line: bool) -> GrayImg {
    let ny = d.h / t;
    let nx = d.w / t;
    if ny == 0 || nx == 0 {
        return GrayImg::zeros(nx.max(1), ny.max(1));
    }
    let c = t / 2;
    let n_pix = t * t;
    let win = hann_inner_2d(t);

    let mut ri = vec![0usize; n_pix];
    let mut max_ri = 0usize;
    let mut band = vec![false; n_pix];
    let r_lo = t as f64 / (1.35 * period as f64);
    let r_hi = t as f64 / (0.75 * period as f64);
    let mut any_band = false;
    for y in 0..t {
        let fy = c as isize - y as isize;
        for x in 0..t {
            let fx = x as isize - c as isize;
            let r = (fx as f64).hypot(fy as f64);
            let r_int = r.round() as usize;
            ri[y * t + x] = r_int;
            if r_int > max_ri {
                max_ri = r_int;
            }
            if r >= r_lo && r <= r_hi && (fy > 0 || (fy == 0 && fx > 0)) {
                band[y * t + x] = true;
                any_band = true;
            }
        }
    }
    if !any_band {
        return GrayImg::zeros(nx, ny);
    }

    let nb = max_ri + 1;
    let mut ring_cnt = vec![0usize; nb];
    for &r in &ri {
        ring_cnt[r] += 1;
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(t);
    let scratch_len = fft.get_inplace_scratch_len();

    let out: Vec<f32> = (0..(ny * nx))
        .into_par_iter()
        .map_init(
            || {
                (
                    vec![0.0f32; n_pix],
                    FftWorkBufs::new(n_pix, scratch_len),
                    vec![0.0f64; n_pix],
                    vec![0.0f64; nb],
                    vec![0.0f64; nb],
                    vec![0.0f64; n_pix],
                )
            },
            |(tile, work, power, log_sum, base, pw), idx| {
                let by = idx / nx;
                let bx = idx % nx;
                let y0 = by * t;
                let x0 = bx * t;
                for dy in 0..t {
                    let src = &d.data[(y0 + dy) * d.w + x0..(y0 + dy) * d.w + x0 + t];
                    tile[dy * t..(dy + 1) * t].copy_from_slice(src);
                }
                tile_power_fft_f64(tile, t, &win, fft.as_ref(), work, power);
                log_sum.fill(0.0);
                for (&p, &r) in power.iter().zip(ri.iter()) {
                    log_sum[r] += (p + 1e-12).ln();
                }
                for ((b, &ls), &rc) in base.iter_mut().zip(log_sum.iter()).zip(ring_cnt.iter()) {
                    *b = (ls / rc.max(1) as f64).exp();
                }
                let mut best_i = 0usize;
                let mut peak = 0.0_f64;
                for i in 0..n_pix {
                    let v = power[i] / base[ri[i]].max(1e-20) / 1.8;
                    pw[i] = v;
                    if band[i] && v > peak {
                        peak = v;
                        best_i = i;
                    }
                }
                if allow_line {
                    return peak as f32;
                }
                let py = best_i / t;
                let px = best_i % t;
                let vfx = px as isize - c as isize;
                let vfy = c as isize - py as isize;
                let qx = (c as isize - vfy).clamp(0, (t - 1) as isize) as usize;
                let qy = (c as isize - vfx).clamp(0, (t - 1) as isize) as usize;
                let qx2 = (c as isize + vfy).clamp(0, (t - 1) as isize) as usize;
                let qy2 = (c as isize + vfx).clamp(0, (t - 1) as isize) as usize;
                let partner =
                    max_3x3_reflect(pw, t, qy, qx).max(max_3x3_reflect(pw, t, qy2, qx2));
                peak.min(partner) as f32
            },
        )
        .collect();

    GrayImg::from_vec(nx, ny, out)
}

// ============================================================================
// Edges, Thick Strokes, Highpass
// ============================================================================

pub(crate) struct EdgeCandidates {
    w: usize,
    gx: Vec<f32>,
    gy: Vec<f32>,
    ink: f32,
    contrast: f32,
    candidates: Vec<(usize, usize)>,
}

pub(crate) fn edge_width_candidates(
    lrel: &GrayImg,
    mask: &[bool],
    ink_level: Option<f32>,
) -> Option<EdgeCandidates> {
    let w = lrel.w;
    let h = lrel.h;
    if w == 0 || h == 0 || mask.len() != w * h || !mask.iter().any(|&b| b) {
        return None;
    }

    let ls = gaussian_filter_gray(lrel, 0.8, 0.8, BorderMode::Reflect);
    let (gy_raw, gx_raw) = sobel_gray(&ls);
    let gy: Vec<f32> = gy_raw.data.into_par_iter().map(|v| v / 8.0).collect();
    let gx: Vec<f32> = gx_raw.data.into_par_iter().map(|v| v / 8.0).collect();
    let g: Vec<f32> = gx
        .par_iter()
        .zip(gy.par_iter())
        .map(|(&x, &y)| x.hypot(y))
        .collect();

    let ink = match ink_level {
        Some(v) => v,
        None => {
            let mut masked_vals: Vec<f32> = lrel
                .data
                .iter()
                .zip(mask.iter())
                .filter_map(|(&v, &m)| if m { Some(v) } else { None })
                .collect();
            percentile_mut(&mut masked_vals, 1.0)
        }
    };
    let contrast = (1.0 - ink).max(0.05);
    let g_thr = 0.15 * contrast;

    // Non-maximum suppression along the quantized gradient direction
    const DIRS: [(isize, isize); 4] = [(0, 1), (1, 1), (1, 0), (1, -1)];
    let candidates: Vec<(usize, usize)> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row_cands = Vec::new();
            for x in 0..w {
                let idx = y * w + x;
                if !mask[idx] || g[idx] <= g_thr {
                    continue;
                }
                let ang = ((gy[idx].atan2(gx[idx]) / std::f32::consts::FRAC_PI_4).round() as i32)
                    .rem_euclid(4) as usize;
                let (dy, dx) = DIRS[ang];
                let ya = (y as isize - dy).rem_euclid(h as isize) as usize;
                let xa = (x as isize - dx).rem_euclid(w as isize) as usize;
                let yb = (y as isize + dy).rem_euclid(h as isize) as usize;
                let xb = (x as isize + dx).rem_euclid(w as isize) as usize;
                let gv = g[idx];
                if gv >= g[ya * w + xa] && gv >= g[yb * w + xb] {
                    row_cands.push((y, x));
                }
            }
            row_cands
        })
        .collect();

    if candidates.is_empty() {
        return None;
    }
    Some(EdgeCandidates {
        w,
        gx,
        gy,
        ink,
        contrast,
        candidates,
    })
}

pub(crate) fn subsample_edge_candidates(
    cands: &mut EdgeCandidates,
    n: usize,
    rng: &mut NumpyPcg64,
) {
    if cands.candidates.len() > n {
        let chosen = rng.choice_no_replace(cands.candidates.len(), n);
        cands.candidates = chosen.into_iter().map(|i| cands.candidates[i]).collect();
    }
}

pub(crate) fn edge_widths_from_candidates(
    lrel: &GrayImg,
    cands: &EdgeCandidates,
    half: f32,
) -> Vec<f32> {
    if cands.candidates.is_empty() {
        return Vec::new();
    }
    let w = cands.w;
    let ink = cands.ink;
    let contrast = cands.contrast;

    // Build profile sampling offsets ts = arange(-half, half + 1e-6, 0.25)
    let mut ts = Vec::new();
    let mut t_val = -half as f64;
    while t_val <= half as f64 + 1e-6 {
        ts.push(t_val as f32);
        t_val += 0.25;
    }
    let m_len = ts.len();
    let k = (m_len / 8).max(6).min(m_len);

    let median_small = |slice: &[f32]| -> f32 {
        if slice.len() <= 32 {
            let mut buf = [0.0f32; 32];
            buf[..slice.len()].copy_from_slice(slice);
            median_f32_mut(&mut buf[..slice.len()])
        } else {
            let mut buf = slice.to_vec();
            median_f32_mut(&mut buf)
        }
    };

    let raw_widths: Vec<f32> = cands
        .candidates
        .par_iter()
        .filter_map(|&(y, x)| {
            let idx = y * w + x;
            let ux0 = cands.gx[idx];
            let uy0 = cands.gy[idx];
            let nrm = ux0.hypot(uy0) + 1e-9;
            let ux = ux0 / nrm;
            let uy = uy0 / nrm;

            let mut prof = vec![0.0f32; m_len];
            for (j, &tv) in ts.iter().enumerate() {
                let py = y as f32 + uy * tv;
                let px = x as f32 + ux * tv;
                prof[j] = sample_bilinear_gray(lrel, py, px, BorderMode::Nearest);
            }

            let lo_slice = &prof[..k];
            let hi_slice = &prof[m_len - k..];
            let lo = median_small(lo_slice);
            let hi = median_small(hi_slice);

            let (mut lo_min, mut lo_max) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in lo_slice {
                lo_min = lo_min.min(v);
                lo_max = lo_max.max(v);
            }
            let (mut hi_min, mut hi_max) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in hi_slice {
                hi_min = hi_min.min(v);
                hi_max = hi_max.max(v);
            }
            let flat_ends =
                (lo_max - lo_min) < 0.15 * contrast && (hi_max - hi_min) < 0.15 * contrast;
            let good = (hi - lo > 0.55 * contrast)
                && (lo < ink + 0.35 * contrast)
                && (hi > 1.0 - 0.3 * contrast)
                && flat_ends;
            if !good {
                return None;
            }

            let inv_span = 1.0 / (hi - lo);
            let mut acc = 0.0f32;
            let mut q = vec![0.0f64; m_len];
            for (j, (&pv, q_slot)) in prof.iter().zip(q.iter_mut()).enumerate() {
                let p = ((pv - lo) * inv_span).clamp(0.0, 1.0);
                if p > acc {
                    acc = p;
                }
                *q_slot = acc as f64 + j as f64 * 1e-7;
            }
            let t90 = interp_1d(0.9, &q, &ts);
            let t10 = interp_1d(0.1, &q, &ts);
            Some((t90 - t10) as f32)
        })
        .collect();

    if raw_widths.len() < 10 {
        return Vec::new();
    }
    raw_widths
        .into_iter()
        .filter(|&wv| wv > 0.05 && wv < half * 1.5)
        .collect()
}

pub fn edge_widths_with_rng(
    lrel: &GrayImg,
    mask: &[bool],
    n: usize,
    half: f32,
    ink_level: Option<f32>,
    rng: &mut NumpyPcg64,
) -> Vec<f32> {
    let Some(mut cands) = edge_width_candidates(lrel, mask, ink_level) else {
        return Vec::new();
    };
    subsample_edge_candidates(&mut cands, n, rng);
    edge_widths_from_candidates(lrel, &cands, half)
}

pub fn edge_widths(
    lrel: &GrayImg,
    mask: &[bool],
    n: usize,
    half: f32,
    ink_level: Option<f32>,
) -> Vec<f32> {
    let mut rng = NumpyPcg64::from_seed(0);
    edge_widths_with_rng(lrel, mask, n, half, ink_level, &mut rng)
}

fn interp_1d(target: f64, xp: &[f64], fp: &[f32]) -> f64 {
    let n = xp.len();
    if n == 0 {
        return 0.0;
    }
    if target <= xp[0] {
        return fp[0] as f64;
    }
    if target >= xp[n - 1] {
        return fp[n - 1] as f64;
    }
    let idx = xp.partition_point(|&x| x < target);
    let i1 = idx.min(n - 1);
    let i0 = i1.saturating_sub(1);
    let dx = xp[i1] - xp[i0];
    if dx.abs() < 1e-18 {
        fp[i0] as f64
    } else {
        let frac = (target - xp[i0]) / dx;
        fp[i0] as f64 * (1.0 - frac) + fp[i1] as f64 * frac
    }
}

pub fn thick_strokes(lrel: &GrayImg) -> Vec<bool> {
    let dark: Vec<bool> = lrel.data.iter().map(|&v| v < 0.5).collect();
    let edt = distance_transform_edt(&dark, lrel.w, lrel.h);
    let core: Vec<bool> = edt.data.iter().map(|&v| v >= 2.0).collect();
    binary_dilation_iter(&core, lrel.w, lrel.h, 4)
}

pub fn highpass(img: &GrayImg, sigma: f32) -> GrayImg {
    let blurred = gaussian_filter_gray(img, sigma, sigma, BorderMode::Reflect);
    let data: Vec<f32> = img
        .data
        .par_iter()
        .zip(blurred.data.par_iter())
        .map(|(&a, &b)| a - b)
        .collect();
    GrayImg::from_vec(img.w, img.h, data)
}

fn measure_edge_width(
    lrel: &GrayImg,
    mask: &[bool],
    ink_level: Option<f32>,
    rng: &mut NumpyPcg64,
) -> (Option<f64>, usize) {
    let mut w = edge_widths_with_rng(lrel, mask, 2500, 6.0, ink_level, rng);
    if w.len() < 20 {
        return (None, w.len());
    }
    let m = median_f32_mut(&mut w) as f64;
    if m > 3.0 {
        let mut w2 =
            edge_widths_with_rng(lrel, mask, 2500, (3.5 * m as f32).max(6.0), ink_level, rng);
        if w2.len() >= 20 {
            return (Some(median_f32_mut(&mut w2) as f64), w2.len());
        }
    }
    (Some(m), w.len())
}

// ============================================================================
// Full Page Analysis
// ============================================================================

#[derive(Clone, Debug)]
pub struct SpectrumData {
    pub freq: Vec<f64>,
    pub power: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct HalftoneResult {
    pub resolved: bool,
    pub period: Option<f64>,
    pub angles: BTreeMap<String, f64>,
    pub dot_shape: String,
    pub strength: Option<f64>,
    pub confidence: f64,
    pub tone_range: Option<[f64; 2]>,
    pub weak_peak_strength: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct NoiseResult {
    pub std: f64,
    pub std_rgb: [f64; 3],
    pub corr1: f64,
    pub chroma_std: f64,
    pub spectrum: Option<SpectrumData>,
}

#[derive(Clone, Debug)]
pub struct PaperStatsResult {
    pub color_rgb: [f32; 3],
    pub grain_std: f64,
    pub bare_fraction: f32,
}

#[derive(Clone, Debug)]
pub struct AnalysisResult {
    pub pm: PaperModel,
    pub lab: Vec<u8>,
    pub nty: usize,
    pub ntx: usize,
    pub t: usize,
    pub work: usize,
    pub is_grey: bool,
    pub dpi: f64,
    pub color_mode: String,
    pub black_point: [f32; 3],
    pub density: f64,
    pub paper_relative_ink: f32,
    pub halftone: HalftoneResult,
    pub edge_width: Option<f64>,
    pub edge_samples: usize,
    pub noise: NoiseResult,
    pub paper: PaperStatsResult,
    pub lrel: GrayImg,
    pub tile_counts: BTreeMap<String, usize>,
}

fn dot_shape_of(partner_ratio: f64) -> &'static str {
    if partner_ratio < 0.12 {
        "line"
    } else if partner_ratio < 0.55 {
        "elliptical"
    } else {
        "round"
    }
}

fn norm_angle(a: f64, shape: &str) -> f64 {
    let m = if shape == "line" { 180.0 } else { 90.0 };
    a.rem_euclid(m)
}

fn name_screens(peaks: &[ScreenPeak], is_grey: bool) -> BTreeMap<String, ScreenPeak> {
    let mut out = BTreeMap::new();
    if peaks.is_empty() {
        return out;
    }
    if is_grey || peaks.len() == 1 {
        out.insert("K".to_string(), peaks[0].clone());
        return out;
    }
    let k = peaks.len().min(4);
    let mut best_perm: Vec<usize> = (0..k).collect();
    let mut best_score = f64::NEG_INFINITY;

    let mut perm = [0usize, 1, 2, 3];
    // Generate all 4! permutations via Heap's algorithm and score first k assignments
    let mut c = [0usize; 4];
    let score_perm = |p: &[usize; 4]| -> f64 {
        let mut s = 0.0_f64;
        for i in 0..k {
            let a = peaks[i].signature;
            let b = INK_TEMPLATES[p[i]].1;
            let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            let nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
            s += dot / (na * nb + 1e-9);
        }
        s
    };

    let s0 = score_perm(&perm);
    if s0 > best_score {
        best_score = s0;
        best_perm = perm[..k].to_vec();
    }
    let mut i = 0;
    while i < 4 {
        if c[i] < i {
            if i % 2 == 0 {
                perm.swap(0, i);
            } else {
                perm.swap(c[i], i);
            }
            let sc = score_perm(&perm);
            if sc > best_score {
                best_score = sc;
                best_perm = perm[..k].to_vec();
            }
            c[i] += 1;
            i = 0;
        } else {
            c[i] = 0;
            i += 1;
        }
    }

    for (idx, &tmpl_i) in best_perm.iter().enumerate() {
        out.insert(INK_TEMPLATES[tmpl_i].0.to_string(), peaks[idx].clone());
    }
    out
}

fn detect_color_mode(
    rgb: &RgbImg,
    pm: &PaperModel,
    seps: &BTreeMap<String, ScreenPeak>,
    is_grey: bool,
) -> String {
    if is_grey {
        return "bw".to_string();
    }
    let mut sel: Vec<u32> = pm
        .d
        .data
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v > 0.15 { Some(i as u32) } else { None })
        .collect();
    if sel.len() < 500 {
        return "bw".to_string();
    }
    let sample_n = sel.len().min(60_000);
    if sel.len() > sample_n {
        let mut rng = NumpyPcg64::from_seed(1);
        for i in (1..sel.len()).rev() {
            let j = rng.random_interval(i as u64) as usize;
            sel.swap(i, j);
        }
        sel.truncate(sample_n);
    }

    let plab = rgb_to_lab([
        pm.paper_rgb[0] as f64,
        pm.paper_rgb[1] as f64,
        pm.paper_rgb[2] as f64,
    ]);
    let pl0 = plab[0].max(1.0);

    let pairs: Vec<(f32, Option<f64>)> = sel
        .par_iter()
        .map(|&idx| {
            let p = (idx as usize) * 3;
            let lab = rgb_to_lab([
                rgb.data[p] as f64,
                rgb.data[p + 1] as f64,
                rgb.data[p + 2] as f64,
            ]);
            let scale = (lab[0] / pl0).clamp(0.0, 1.0);
            let a = lab[1] - plab[1] * scale;
            let b = lab[2] - plab[2] * scale;
            let ch = a.hypot(b);
            let hue = if ch > 12.0 {
                Some(b.atan2(a).to_degrees().rem_euclid(360.0))
            } else {
                None
            };
            (ch as f32, hue)
        })
        .collect();

    let mut chromas = Vec::with_capacity(pairs.len());
    let mut colored_hues = Vec::new();
    for (ch, hue) in pairs {
        chromas.push(ch);
        if let Some(h) = hue {
            colored_hues.push(h);
        }
    }

    let chroma_p95 = percentile_mut(&mut chromas, 95.0) as f64;
    let colored_frac = colored_hues.len() as f64 / chromas.len().max(1) as f64;
    let named_colour = seps
        .keys()
        .filter(|k| matches!(k.as_str(), "C" | "M" | "Y"))
        .count();

    if chroma_p95 < 9.0 || colored_frac < 0.02 {
        return "bw".to_string();
    }

    let mut hist = [0usize; 12];
    for &h in &colored_hues {
        let bin = ((h / 30.0).floor() as usize).min(11);
        hist[bin] += 1;
    }
    let hsum = colored_hues.len() as f64;
    let spread = hist.iter().filter(|&&c| (c as f64) > 0.06 * hsum).count();
    if named_colour >= 2 || spread >= 4 {
        "process".to_string()
    } else {
        "duotone".to_string()
    }
}

fn estimate_dpi(
    pm: &PaperModel,
    lab: &[u8],
    nty: usize,
    ntx: usize,
    t: usize,
    dpi_hint: Option<f32>,
    full_w: usize,
) -> f64 {
    if let Some(d) = dpi_hint {
        if d.is_finite() && d > 0.0 {
            return d as f64;
        }
    }

    let mut typ_tiles = Vec::new();
    for ty in 0..nty {
        for tx in 0..ntx {
            if lab[ty * ntx + tx] == TYPE {
                typ_tiles.push((ty, tx));
            }
        }
    }
    let mut rng = NumpyPcg64::from_seed(3);
    let order = rng.permutation(typ_tiles.len());
    let n_sample = typ_tiles.len().min(120);

    let mut pitches = Vec::new();
    for &idx in &order[..n_sample] {
        let (ty, tx) = typ_tiles[idx];
        let y0 = ty * t;
        let x0 = tx * t;
        let y1 = (y0 + 4 * t).min(pm.d.h);
        let x1 = (x0 + t).min(pm.d.w);
        let rows = y1 - y0;
        let cols = x1 - x0;
        if rows < 3 * t || cols == 0 {
            continue;
        }
        let mut prof = vec![0.0f64; rows];
        let mut total = 0.0f64;
        for (r, slot) in prof.iter_mut().enumerate() {
            let row = &pm.d.data[(y0 + r) * pm.d.w + x0..(y0 + r) * pm.d.w + x1];
            let m = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
            *slot = m;
            total += m;
        }
        let mean = total / rows as f64;
        for v in &mut prof {
            *v -= mean;
        }
        // Autocorrelation for lags 0..rows
        let mut ac = vec![0.0f64; rows];
        for (lag, ac_slot) in ac.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for i in 0..(rows - lag) {
                s += prof[i] * prof[i + lag];
            }
            *ac_slot = s;
        }
        let ac0 = ac[0] + 1e-9;
        for v in &mut ac {
            *v /= ac0;
        }
        let Some(lo) = ac.iter().position(|&v| v < 0.0) else {
            continue;
        };
        let hi = rows / 2;
        if hi <= lo + 2 {
            continue;
        }
        let mut best_k = lo;
        let mut best_v = f64::NEG_INFINITY;
        for (offset, &v) in ac[lo..hi].iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_k = lo + offset;
            }
        }
        if best_v > 0.3 && best_k >= 6 {
            pitches.push(best_k as f64);
        }
    }

    if pitches.len() >= 8 {
        let p = median_f64_mut(&mut pitches);
        let dpi = p / 0.145;
        if (50.0..=2000.0).contains(&dpi) {
            return dpi;
        }
    }
    full_w as f64 / 8.5
}

pub fn analyse(rgb: &RgbImg, dpi_hint: Option<f32>) -> AnalysisResult {
    analyse_inner(rgb, dpi_hint, true).0
}

/// Fast analysis entry point for realism scoring: borrows `rgb` without cloning when `work == 1`,
/// drops `pm.lin` immediately after screen detection, and skips fields unused by the scorer
/// (`thick_strokes`/`measure_edge_width`, `std_rgb`/`corr1`/`chroma_std`).
/// Returns `(AnalysisResult, Option<RgbImg>)` where the second element holds the downsampled
/// working image when `work > 1` (or `None` when `work == 1`, so callers borrow `rgb`).
pub fn analyse_for_score(rgb: &RgbImg, dpi_hint: Option<f32>) -> (AnalysisResult, Option<RgbImg>) {
    analyse_inner(rgb, dpi_hint, false)
}

fn analyse_inner(
    rgb: &RgbImg,
    dpi_hint: Option<f32>,
    full_profile: bool,
) -> (AnalysisResult, Option<RgbImg>) {
    let h0 = rgb.h;
    let w0 = rgb.w;
    let mut work = 1usize;
    while (h0 * w0) as f64 / (work * work) as f64 > MAX_WORK_PX {
        work += 1;
    }
    let owned_work_rgb = if work > 1 {
        Some(block_mean_rgb(rgb, work))
    } else {
        None
    };
    let work_rgb: &RgbImg = owned_work_rgb.as_ref().unwrap_or(rgb);
    let h = work_rgb.h;
    let w = work_rgb.w;

    let tol_grey = 1.0f32 / 255.0 + 1e-6;
    let is_grey = work_rgb
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .all(|px| (px[0] - px[1]).abs() <= tol_grey && (px[1] - px[2]).abs() <= tol_grey);

    let mut pm = if full_profile {
        PaperModel::new(work_rgb)
    } else {
        PaperModel::new_for_score(work_rgb)
    };
    let t = tile_size_for(h, w);
    let feat = tile_features(&pm, t);
    let lab0 = classify(&feat, None, false);
    let nty = feat.ny;
    let ntx = feat.nx;

    let mut rng = NumpyPcg64::from_seed(0);

    // ---------------------------------------------------------------- screen detection
    let t_exp = ((h.min(w) as f64 / 14.0).log2().round().clamp(5.0, 7.0)) as u32;
    let t_fft = 1usize << t_exp;

    let mut cand_tiles = Vec::new();
    for ty in 0..nty {
        for tx in 0..ntx {
            let idx = ty * ntx + tx;
            let m = feat.mean.data[idx];
            let l = feat.light.data[idx];
            if m > 0.1 && m < 0.88 && l < 0.75 && lab0[idx] != PAPER {
                cand_tiles.push((ty, tx));
            }
        }
    }
    let order = rng.permutation(cand_tiles.len());
    let n_cand = cand_tiles.len().min(400);

    let mut corners = Vec::new();
    for &idx in &order[..n_cand] {
        let (cy, cx) = cand_tiles[idx];
        let y = cy as isize * t as isize + (t / 2) as isize - (t_fft / 2) as isize;
        let x = cx as isize * t as isize + (t / 2) as isize - (t_fft / 2) as isize;
        if y >= 0 && (y as usize + t_fft) <= h && x >= 0 && (x as usize + t_fft) <= w {
            corners.push((y as usize, x as usize));
        }
    }

    let mut resolved = false;
    let mut weak_peak_strength: Option<f64> = None;
    let mut seps: BTreeMap<String, ScreenPeak> = BTreeMap::new();
    let mut sep_conf: BTreeMap<String, f64> = BTreeMap::new();
    let mut sep_shape: BTreeMap<String, String> = BTreeMap::new();
    let mut sep_angle: BTreeMap<String, f64> = BTreeMap::new();

    if corners.len() >= 4 {
        let dens_tiles: Option<Vec<RgbImg>> = if !is_grey {
            Some(
                corners
                    .par_iter()
                    .map(|&(y0, x0)| {
                        let c = pm.field_rgb_at_pixel(y0, x0);
                        let c0 = c[0].max(1e-3);
                        let c1 = c[1].max(1e-3);
                        let c2 = c[2].max(1e-3);
                        let mut data = vec![0.0f32; t_fft * t_fft * 3];
                        for dy in 0..t_fft {
                            let src_row = (y0 + dy) * w + x0;
                            for dx in 0..t_fft {
                                let sp = (src_row + dx) * 3;
                                let dp = (dy * t_fft + dx) * 3;
                                data[dp] = -(pm.lin.data[sp] / c0).clamp(0.01, 1.0).log10();
                                data[dp + 1] = -(pm.lin.data[sp + 1] / c1).clamp(0.01, 1.0).log10();
                                data[dp + 2] = -(pm.lin.data[sp + 2] / c2).clamp(0.01, 1.0).log10();
                            }
                        }
                        RgbImg::from_vec(t_fft, t_fft, data)
                    })
                    .collect(),
            )
        } else {
            None
        };

        let (allp, _tiles_used) =
            detect_screens_full(&pm.d, dens_tiles.as_deref(), &corners, t_fft, 2.1, false);
        if !allp.is_empty() {
            let named = name_screens(&allp, is_grey || dens_tiles.is_none());
            let strongest = named
                .values()
                .map(|p| p.ratio)
                .fold(0.0_f64, f64::max);
            if strongest < MIN_SCREEN_STRENGTH {
                weak_peak_strength = Some(strongest);
                resolved = false;
            } else {
                resolved = true;
                for (name, pk) in named {
                    if pk.ratio < 25.0 {
                        continue;
                    }
                    let shape = dot_shape_of(pk.partner_ratio);
                    let ang = norm_angle(pk.angle_deg, shape);
                    let mut conf = ((pk.ratio.log10() - 1.6) / 1.0).clamp(0.0, 1.0);
                    if pk.period < 2.4 {
                        conf = conf.min(0.4);
                    }
                    sep_shape.insert(name.clone(), shape.to_string());
                    sep_angle.insert(name.clone(), ang);
                    sep_conf.insert(name.clone(), conf);
                    seps.insert(name, pk);
                }
                if seps.is_empty() {
                    resolved = false;
                }
            }
        }
    }

    if !full_profile {
        // Release linear RGB buffer (~125 MB at full res) immediately after screen detection.
        pm.lin = RgbImg::zeros(0, 0);
    }

    let main_key = if seps.contains_key("K") {
        Some("K".to_string())
    } else {
        seps.iter()
            .max_by(|a, b| a.1.ratio.total_cmp(&b.1.ratio))
            .map(|(k, _)| k.clone())
    };
    let main_period = main_key.as_ref().map(|k| seps[k].period);
    let main_angle = main_key.as_ref().map(|k| sep_angle[k]).unwrap_or(45.0);
    let main_shape = main_key
        .as_ref()
        .map(|k| sep_shape[k].clone())
        .unwrap_or_else(|| "round".to_string());
    let main_strength = main_key.as_ref().map(|k| seps[k].ratio);
    let main_conf = main_key.as_ref().map(|k| sep_conf[k]).unwrap_or(0.0);

    // ---------------------------------------------------------------- second-pass tile classes
    let lab = if resolved {
        if let Some(per) = main_period {
            let amp = tile_screen_strength(&pm.d, t, per as f32, main_shape == "line");
            classify(&feat, Some(&amp), true)
        } else {
            lab0
        }
    } else {
        lab0
    };

    let mut tile_counts = BTreeMap::new();
    for (k, name) in [
        (PAPER, "paper"),
        (TYPE, "type"),
        (HALFTONE, "halftone"),
        (TONE, "tone"),
        (SOLID, "solid"),
        (OTHER, "other"),
    ] {
        let cnt = lab.iter().filter(|&&v| v == k).count();
        tile_counts.insert(name.to_string(), cnt);
    }

    // ---------------------------------------------------------------- DPI estimate
    let dpi = estimate_dpi(&pm, &lab, nty, ntx, t, dpi_hint, w * work);
    let dpi_w = dpi / work as f64;

    // ---------------------------------------------------------------- ink & colour mode
    let lenc = luminance_img(work_rgb);
    let lrel_data: Vec<f32> = lenc
        .data
        .par_iter()
        .zip(pm.field_y.data.par_iter())
        .map(|(&l, &fy)| {
            let penc = linear_to_srgb_val(fy);
            l / penc.max(1e-3)
        })
        .collect();
    let lrel = GrayImg::from_vec(w, h, lrel_data);

    let tilemask = |kinds: &[u8]| -> Vec<bool> {
        let tm: Vec<bool> = lab.iter().map(|c| kinds.contains(c)).collect();
        tiles_to_mask(&tm, ntx, nty, t, w, h)
    };

    let mut inkzone = tilemask(&[TYPE, SOLID, HALFTONE, OTHER]);
    if inkzone.par_iter().filter(|&&b| b).count() < 1000 {
        inkzone = pm.d.data.par_iter().map(|&v| v > 0.3).collect();
    }

    let (black_point, color_mode) = rayon::join(
        || {
            let mut ink_lenc: Vec<f32> = lenc
                .data
                .iter()
                .zip(inkzone.iter())
                .filter_map(|(&v, &m)| if m { Some(v) } else { None })
                .collect();
            if ink_lenc.len() > 50 {
                let (lo_b, lo_t) = percentiles_pair_mut(&mut ink_lenc, 0.02, 0.4);
                let sel_idx: Vec<usize> = (0..(w * h))
                    .filter(|&i| inkzone[i] && lenc.data[i] <= lo_t && lenc.data[i] >= lo_b)
                    .collect();
                if sel_idx.len() > 5 {
                    median_rgb_at(work_rgb, &sel_idx)
                } else {
                    let mut mn = [f32::INFINITY; 3];
                    for (i, &m) in inkzone.iter().enumerate() {
                        if m {
                            let p = i * 3;
                            mn[0] = mn[0].min(work_rgb.data[p]);
                            mn[1] = mn[1].min(work_rgb.data[p + 1]);
                            mn[2] = mn[2].min(work_rgb.data[p + 2]);
                        }
                    }
                    mn
                }
            } else {
                [0.12, 0.12, 0.12]
            }
        },
        || detect_color_mode(work_rgb, &pm, &seps, is_grey),
    );

    let black_lin = srgb_to_linear_rgb(black_point);
    let density = -(luminance_rgb(black_lin).max(1e-4) as f64
        / luminance_rgb(pm.paper_lin).max(1e-4) as f64)
        .log10();

    // ---------------------------------------------------------------- tone range & halftone summary
    let tink = (1.0 - 10.0_f64.powf(-density)).max(0.2) as f32;
    let compute_tone_range = || {
        let ht_mask = if resolved {
            tilemask(&[HALFTONE])
        } else {
            tilemask(&[TONE, HALFTONE])
        };
        let ht_cnt = ht_mask.par_iter().filter(|&&b| b).count();
        if ht_cnt > 2000 {
            let per = main_period.unwrap_or(3.0) as f32;
            let sig = (per * 0.7).max(1.5);
            let cov = gaussian_filter_gray(&pm.d, sig, sig, BorderMode::Reflect);
            let mut cv: Vec<f32> = cov
                .data
                .iter()
                .zip(ht_mask.iter())
                .filter_map(|(&v, &m)| if m { Some(v / tink) } else { None })
                .collect();
            let (p2, p98) = percentiles_pair_mut(&mut cv, 2.0, 98.0);
            Some([(p2 as f64).clamp(0.0, 0.5), (p98 as f64).clamp(0.5, 1.0)])
        } else {
            Some([0.03, 0.92])
        }
    };

    let compute_ink_rel = || {
        let mut vals: Vec<f32> = lrel
            .data
            .iter()
            .zip(inkzone.iter())
            .filter_map(|(&v, &m)| if m { Some(v) } else { None })
            .collect();
        if vals.is_empty() {
            0.2
        } else {
            percentile_mut(&mut vals, 1.0)
        }
    };

    let compute_noise_and_grain = || {
        let bare_er3 = binary_erosion_iter(&pm.bare, w, h, 3);
        let bare_in: Vec<bool> = pm
            .bare
            .par_iter()
            .zip(bare_er3.par_iter())
            .map(|(&a, &b)| a && b)
            .collect();
        let bare_in_cnt = bare_in.par_iter().filter(|&&b| b).count();

        let (noise_quad, grain_std) = rayon::join(
            || {
                if bare_in_cnt > 500 {
                    let hpl = highpass(&lenc, 1.0);
                    let std_l = masked_std_f32(&hpl.data, &bare_in);
                    if !full_profile {
                        return (std_l, [0.0, 0.0, 0.0], 0.0, 0.0);
                    }
                    let hp_c: Vec<GrayImg> = (0..3)
                        .into_par_iter()
                        .map(|c| highpass(&work_rgb.channel(c), 1.0))
                        .collect();
                    let std_r = masked_std_f32(&hp_c[0].data, &bare_in);
                    let std_g = masked_std_f32(&hp_c[1].data, &bare_in);
                    let std_b = masked_std_f32(&hp_c[2].data, &bare_in);

                    let mut num = 0.0_f64;
                    let mut den = 0.0_f64;
                    for y in 0..h {
                        let row = y * w;
                        for x in 0..w {
                            let a = if bare_in[row + x] {
                                hpl.data[row + x] as f64
                            } else {
                                0.0
                            };
                            den += a * a;
                            if x + 1 < w {
                                let b = if bare_in[row + x + 1] {
                                    hpl.data[row + x + 1] as f64
                                } else {
                                    0.0
                                };
                                num += a * b;
                            }
                        }
                    }
                    let corr = num / (den + 1e-9);

                    let mut csum = 0.0_f64;
                    let mut csum2 = 0.0_f64;
                    let mut ccnt = 0usize;
                    for (((&bi, &r0), &g0), &b0) in bare_in
                        .iter()
                        .zip(hp_c[0].data.iter())
                        .zip(hp_c[1].data.iter())
                        .zip(hp_c[2].data.iter())
                    {
                        if bi {
                            let r = r0 as f64;
                            let g = g0 as f64;
                            let b = b0 as f64;
                            let m = (r + g + b) / 3.0;
                            for d in [r - m, g - m, b - m] {
                                csum += d;
                                csum2 += d * d;
                                ccnt += 1;
                            }
                        }
                    }
                    let cm = csum / ccnt.max(1) as f64;
                    let cstd = ((csum2 / ccnt.max(1) as f64) - cm * cm).max(0.0).sqrt();
                    (std_l, [std_r, std_g, std_b], corr, cstd)
                } else {
                    (0.01, [0.01, 0.01, 0.01], 0.2, 0.0)
                }
            },
            || {
                if bare_in_cnt > 100 {
                    let (sum, sum2, cnt) = bare_in
                        .par_iter()
                        .zip(pm.y_lum.data.par_iter())
                        .zip(pm.field_y.data.par_iter())
                        .fold(
                            || (0.0_f64, 0.0_f64, 0usize),
                            |(mut s, mut s2, mut c), ((&bi, &y), &fy)| {
                                if bi {
                                    let v = (y / fy.max(1e-4) - 1.0) as f64;
                                    s += v;
                                    s2 += v * v;
                                    c += 1;
                                }
                                (s, s2, c)
                            },
                        )
                        .reduce(
                            || (0.0_f64, 0.0_f64, 0usize),
                            |(s1, sq1, c1), (s2, sq2, c2)| (s1 + s2, sq1 + sq2, c1 + c2),
                        );
                    let m = sum / cnt as f64;
                    ((sum2 / cnt as f64) - m * m).max(0.0).sqrt()
                } else {
                    0.0
                }
            },
        );
        (noise_quad, grain_std)
    };

    let bare_cnt = pm.bare.par_iter().filter(|&&b| b).count();
    let compute_spectrum = |rng: &mut NumpyPcg64| {
        if bare_cnt > 5000 {
            let corners_p = tile_grid(h, w, 32, Some(&pm.bare), 1.0);
            if corners_p.len() >= 3 {
                let order = rng.permutation(corners_p.len());
                let n_sel = corners_p.len().min(64);
                let tiles: Vec<GrayImg> = order[..n_sel]
                    .iter()
                    .map(|&idx| {
                        let (y0, x0) = corners_p[idx];
                        let mut data = vec![0.0f32; 32 * 32];
                        for dy in 0..32 {
                            data[dy * 32..(dy + 1) * 32].copy_from_slice(
                                &lenc.data[(y0 + dy) * w + x0..(y0 + dy) * w + x0 + 32],
                            );
                        }
                        GrayImg::from_vec(32, 32, data)
                    })
                    .collect();
                let (fr, pw) = radial_spectrum(&tiles, 10);
                let pw_clean: Vec<f64> = pw
                    .into_iter()
                    .map(|v| if v.is_finite() { v } else { 0.0 })
                    .collect();
                Some(SpectrumData {
                    freq: fr,
                    power: pw_clean,
                })
            } else {
                None
            }
        } else {
            None
        }
    };

    let (tone_range, ink_rel, edge_width, ne, (noise_std, std_rgb, corr1, chroma_std), grain_std, spectrum) =
        if full_profile {
            let (tone_range, ink_rel) = rayon::join(compute_tone_range, compute_ink_rel);
            let ht_tone_dil = binary_dilation_iter(&tilemask(&[HALFTONE, TONE]), w, h, 2);
            let thick = thick_strokes(&lrel);
            let tso = tilemask(&[TYPE, SOLID, OTHER]);
            let mask1: Vec<bool> = (0..(w * h))
                .map(|i| thick[i] && !ht_tone_dil[i] && tso[i])
                .collect();
            let (mut ew, mut ne) = measure_edge_width(&lrel, &mask1, Some(ink_rel), &mut rng);
            if ew.is_none() || ne < 50 {
                let tm = tilemask(&[TYPE]);
                let mask2: Vec<bool> = (0..(w * h)).map(|i| tm[i] && !ht_tone_dil[i]).collect();
                let (ew2, ne2) = measure_edge_width(&lrel, &mask2, Some(ink_rel), &mut rng);
                ew = ew2;
                ne = ne2;
            }
            let edge_width = ew.map(|v| v * work as f64);
            let ((noise_quad, grain_std), spectrum) =
                rayon::join(compute_noise_and_grain, || compute_spectrum(&mut rng));
            (tone_range, ink_rel, edge_width, ne, noise_quad, grain_std, spectrum)
        } else {
            let ((tone_range, ink_rel), ((noise_quad, grain_std), spectrum)) = rayon::join(
                || rayon::join(compute_tone_range, compute_ink_rel),
                || rayon::join(compute_noise_and_grain, || compute_spectrum(&mut rng)),
            );
            (tone_range, ink_rel, None, 0, noise_quad, grain_std, spectrum)
        };

    let paper_mean = (pm.paper_rgb[0] + pm.paper_rgb[1] + pm.paper_rgb[2]) / 3.0;
    let kind = if paper_mean < 0.78 && color_mode == "bw" {
        "newsprint"
    } else {
        "magazine"
    };

    let final_period_w = if resolved {
        main_period.unwrap_or(1.0)
    } else {
        let lpi_guess = if kind == "newsprint" { 85.0 } else { 133.0 };
        if dpi_w > 0.0 {
            dpi_w / lpi_guess
        } else {
            1.0
        }
    };

    let mut angles = BTreeMap::new();
    if color_mode == "process" {
        for &(name, def_ang) in &DEFAULT_ANGLES {
            let ang = if let Some(&a) = sep_angle.get(name) {
                a
            } else {
                (main_angle - 45.0 + def_ang).rem_euclid(90.0)
            };
            angles.insert(name.to_string(), ang);
        }
    } else {
        angles.insert("K".to_string(), main_angle);
    }

    let halftone = HalftoneResult {
        resolved,
        period: Some(final_period_w * work as f64),
        angles,
        dot_shape: main_shape,
        strength: weak_peak_strength.or(main_strength),
        confidence: if resolved { main_conf } else { 0.0 },
        tone_range,
        weak_peak_strength,
    };

    let noise = NoiseResult {
        std: noise_std,
        std_rgb,
        corr1,
        chroma_std,
        spectrum,
    };

    let paper = PaperStatsResult {
        color_rgb: pm.paper_rgb,
        grain_std,
        bare_fraction: pm.bare_frac,
    };

    (
        AnalysisResult {
            pm,
            lab,
            nty,
            ntx,
            t,
            work,
            is_grey,
            dpi,
            color_mode,
            black_point,
            density,
            paper_relative_ink: ink_rel,
            halftone,
            edge_width,
            edge_samples: ne,
            noise,
            paper,
            lrel,
            tile_counts,
        },
        owned_work_rgb,
    )
}

fn masked_std_f32(vals: &[f32], mask: &[bool]) -> f64 {
    let (sum, sum2, cnt) = vals
        .par_iter()
        .zip(mask.par_iter())
        .fold(
            || (0.0_f64, 0.0_f64, 0usize),
            |(mut s, mut s2, mut c), (&v, &m)| {
                if m {
                    let f = v as f64;
                    s += f;
                    s2 += f * f;
                    c += 1;
                }
                (s, s2, c)
            },
        )
        .reduce(
            || (0.0_f64, 0.0_f64, 0usize),
            |(s1, sq1, c1), (s2, sq2, c2)| (s1 + s2, sq1 + sq2, c1 + c2),
        );
    if cnt == 0 {
        return 0.0;
    }
    let m = sum / cnt as f64;
    ((sum2 / cnt as f64) - m * m).max(0.0).sqrt()
}

fn median_f64_mut(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (_, &mut hi, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        hi
    } else {
        let lo = vals[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::img::gaussian_filter_gray;

    #[test]
    fn test_tile_size_for() {
        assert_eq!(tile_size_for(2800, 2300), 48);
        assert_eq!(tile_size_for(400, 400), 24);
        assert_eq!(tile_size_for(10000, 10000), 128);
    }

    #[test]
    fn test_detect_screens_synthetic_halftone() {
        let w = 256;
        let h = 256;
        let period = 4.0_f64;
        let ang = 45.0_f64.to_radians();
        let fx = ang.cos() / period;
        let fy = ang.sin() / period;
        let mut data = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let p1 = 2.0 * PI * (fx * x as f64 - fy * y as f64);
                let p2 = 2.0 * PI * (-fy * x as f64 - fx * y as f64);
                let v = 0.5 + 0.22 * p1.cos() + 0.22 * p2.cos();
                data[y * w + x] = v as f32;
            }
        }
        let d = GrayImg::from_vec(w, h, data);
        let t_sz = 64;
        let mut corners = Vec::new();
        for y in (0..=(h - t_sz)).step_by(32) {
            for x in (0..=(w - t_sz)).step_by(32) {
                corners.push((y, x));
            }
        }
        let peaks = detect_screens(&d, &corners, t_sz);
        assert!(!peaks.is_empty(), "expected synthetic halftone screen peak");
        let pk = &peaks[0];
        assert!(
            (pk.period - period).abs() < 0.05,
            "period={} expected {}",
            pk.period,
            period
        );
        let norm_a = pk.angle_deg.rem_euclid(90.0);
        assert!(
            (norm_a - 45.0).abs() < 1.0,
            "angle={} expected 45.0",
            norm_a
        );
        let strength = tile_screen_strength(&d, 32, period as f32, false);
        assert!(
            strength.mean() > SCREEN_TILE_STRENGTH,
            "tile_screen_strength mean {} too low",
            strength.mean()
        );
    }

    #[test]
    fn test_edge_widths_gaussian_step() {
        let w = 160;
        let h = 160;
        let mut step = vec![1.0f32; w * h];
        for y in 40..120 {
            for x in 40..120 {
                step[y * w + x] = 0.1;
            }
        }
        let sigma = 1.5_f32;
        let blurred = gaussian_filter_gray(&GrayImg::from_vec(w, h, step), sigma, sigma, BorderMode::Reflect);
        let mask = vec![true; w * h];
        let mut widths = edge_widths(&blurred, &mask, 2000, 8.0, Some(0.1));
        assert!(widths.len() >= 20, "too few edge samples: {}", widths.len());
        let med = median_f32_mut(&mut widths);
        let expected = 2.563 * sigma;
        assert!(
            (med - expected).abs() < 0.35,
            "edge width {} vs expected {}",
            med,
            expected
        );
    }

    #[test]
    fn test_power_and_radial_spectrum() {
        let t = 32;
        let mut tile = vec![0.0f32; t * t];
        for y in 0..t {
            for x in 0..t {
                tile[y * t + x] = (2.0 * PI * (x as f64) / 4.0).cos() as f32;
            }
        }
        let tiles = vec![GrayImg::from_vec(t, t, tile)];
        let ps = power_spectrum_tiles(&tiles);
        assert_eq!((ps.w, ps.h), (t, t));
        // Frequency fx = 1/4 => bin c + t/4 = 16 + 8 = 24 at y = 16
        assert!(ps.get(24, 16) > ps.get(16, 16) * 100.0);
        let (f, p) = radial_spectrum(&tiles, 10);
        assert_eq!(f.len(), 10);
        assert_eq!(p.len(), 10);
    }
}
