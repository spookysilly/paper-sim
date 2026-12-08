//! Stage 3 (Type & Line Ink): tint separation, counter fill-in, baseline wobble,
//! riding sorts, multi-scale impression field, spread/bleed/roughness level-set,
//! type breaks, edge sharpness variation, metal damage, skeleton preservation,
//! film/solid density, mottle, pinholes, squash halo, ghosting, and flat tint treatment.

use std::collections::HashMap;
use std::f32::consts::PI;

use rand::Rng;
use rayon::prelude::*;

use crate::img::{
    binary_dilation_iter, binary_erosion_iter, binary_fill_holes, binary_opening, component_bboxes,
    connected_components, distance_transform_edt, gaussian_filter_gray, gradient_gray,
    max_filter_gray, ndtr, ndtri, rand_normal, rand_poisson, rng_for, sample_bilinear_gray,
    shift_gray, smooth_noise, BorderMode, GrayImg,
};
use crate::model::TypeParams;

// ============================================================================
// Split Tints
// ============================================================================

/// Split flat mid-coverage tints from solid line work.
pub fn split_tints(cov: &GrayImg, px_per_mm: f32) -> (GrayImg, GrayImg) {
    let w = cov.w;
    let h = cov.h;
    if w == 0 || h == 0 {
        return (cov.clone(), GrayImg::zeros(w, h));
    }

    let mid: Vec<bool> = cov
        .data
        .par_iter()
        .map(|&v| v > 0.03 && v < 0.95)
        .collect();
    if !mid.iter().any(|&b| b) {
        return (cov.clone(), GrayImg::zeros(w, h));
    }

    let r = ((0.12 * px_per_mm).round() as isize).max(1) as usize;
    let opened = binary_opening(&mid, w, h, r);
    if !opened.iter().any(|&b| b) {
        return (cov.clone(), GrayImg::zeros(w, h));
    }

    let dil = binary_dilation_iter(&opened, w, h, 1);
    let n = w * h;
    let mut solid = vec![0.0f32; n];
    let mut tint = vec![0.0f32; n];

    solid
        .par_iter_mut()
        .zip(tint.par_iter_mut())
        .enumerate()
        .for_each(|(i, (s, t))| {
            let v = cov.data[i];
            if dil[i] && v > 0.01 && v < 0.97 {
                *s = 0.0;
                *t = v;
            } else {
                *s = v;
                *t = 0.0;
            }
        });

    (GrayImg::from_vec(w, h, solid), GrayImg::from_vec(w, h, tint))
}

// ============================================================================
// Counter Fill-In
// ============================================================================

fn fill_counters(
    c: &GrayImg,
    frac: f32,
    ppmm: f32,
    rng: &mut impl Rng,
    by_area: bool,
) -> GrayImg {
    let w = c.w;
    let h = c.h;
    let n = w * h;
    let m: Vec<bool> = c.data.par_iter().map(|&v| v > 0.5).collect();
    let filled = binary_fill_holes(&m, w, h);
    let holes: Vec<bool> = (0..n).into_par_iter().map(|i| filled[i] && !m[i]).collect();

    let (hl, nh) = connected_components(&holes, w, h, false);
    if nh == 0 {
        return c.clone();
    }
    let nh_us = nh as usize;

    let over = smooth_noise(h, w, (4.0 * ppmm).max(2.0), (1.0, 1.0), rng);
    let mut area = vec![0usize; nh_us + 1];
    let mut over_sum = vec![0.0_f64; nh_us + 1];
    for (&l_u32, &ov) in hl.iter().zip(over.data.iter()) {
        let l = l_u32 as usize;
        if l != 0 {
            area[l] += 1;
            over_sum[l] += ov as f64;
        }
    }

    let max_area = (0.7 * ppmm).powi(2);
    let mut cy = vec![0.0f32; nh_us + 1];
    for i in 1..=nh_us {
        if area[i] > 0 {
            cy[i] = (over_sum[i] / area[i] as f64) as f32;
        }
    }

    let mut pick = vec![false; nh_us + 1];
    let mut any_pick = false;
    if by_area {
        let thr = ndtri(1.0 - (frac as f64).clamp(1e-4, 0.99)) as f32;
        let over_sd = {
            let s = over.std();
            if s > 0.0 { s } else { 1.0 }
        };
        let cutoff = thr * over_sd;
        for i in 1..=nh_us {
            if (area[i] as f32) <= max_area && cy[i] > cutoff {
                pick[i] = true;
                any_pick = true;
            }
        }
    } else {
        // Consume rng in index order 0..=nh_us to mirror rng.random(nh + 1)
        let _ = rng.gen::<f32>();
        for i in 1..=nh_us {
            let u = rng.gen::<f32>();
            if (area[i] as f32) <= max_area && u < frac * (1.0 + 1.5 * cy[i]).clamp(0.0, 3.0) {
                pick[i] = true;
                any_pick = true;
            }
        }
    }

    if !any_pick {
        return c.clone();
    }

    let bboxes = component_bboxes(&hl, w, h, nh);
    let mut out = c.clone();

    for i in 1..=nh_us {
        if !pick[i] {
            continue;
        }
        let Some((x0, y0, x1, y1)) = bboxes[i] else {
            continue;
        };
        let label_u32 = i as u32;
        let mut pts: Vec<(usize, usize)> = Vec::with_capacity(area[i]);
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        for y in y0..y1 {
            let row_off = y * w;
            for x in x0..x1 {
                if hl[row_off + x] == label_u32 {
                    pts.push((x, y));
                    sum_x += x as f64;
                    sum_y += y as f64;
                }
            }
        }
        if pts.is_empty() {
            continue;
        }
        let mean_x = (sum_x / pts.len() as f64) as f32;
        let mean_y = (sum_y / pts.len() as f64) as f32;
        let a = rng.gen_range(0.0f32..2.0 * PI);
        let sa = a.sin();
        let ca = a.cos();

        let mut pmin = f32::INFINITY;
        let mut pmax = f32::NEG_INFINITY;
        let mut projs = Vec::with_capacity(pts.len());
        for &(px, py) in &pts {
            let proj = (py as f32 - mean_y) * sa + (px as f32 - mean_x) * ca;
            if proj < pmin {
                pmin = proj;
            }
            if proj > pmax {
                pmax = proj;
            }
            projs.push(proj);
        }
        let span = (pmax - pmin).max(1.0);
        let cut = pmin + (rng.gen_range(0.15f32..0.4) + 0.25 * cy[i].clamp(0.0, 1.0)) * span;
        for (&(px, py), &proj) in pts.iter().zip(projs.iter()) {
            let v = ((cut - proj) / 1.2 + 0.5).clamp(0.0, 1.0) * 0.85;
            let idx = py * w + px;
            if v > out.data[idx] {
                out.data[idx] = v;
            }
        }
    }

    out
}

// ============================================================================
// Sparse Local 2D Gaussian Splatting (matches BorderMode::Reflect)
// ============================================================================

const SPLAT_TILE: usize = 64;

#[inline]
fn reflect_index(i: isize, n: usize) -> usize {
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

fn gaussian_kernel_1d(sigma: f32) -> (Vec<f32>, usize) {
    if sigma <= 1e-4 {
        return (vec![1.0], 0);
    }
    let radius = (4.0 * sigma + 0.5) as usize;
    if radius == 0 {
        return (vec![1.0], 0);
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
    let kf: Vec<f32> = k.into_iter().map(|w| (w / sum) as f32).collect();
    (kf, radius)
}

struct SparseGrid {
    w: usize,
    h: usize,
    tx_cnt: usize,
    tiles: Vec<Option<Vec<f32>>>,
}

impl SparseGrid {
    fn new(w: usize, h: usize) -> Self {
        let tx_cnt = w.div_ceil(SPLAT_TILE);
        let ty_cnt = h.div_ceil(SPLAT_TILE);
        Self {
            w,
            h,
            tx_cnt,
            tiles: vec![None; tx_cnt * ty_cnt],
        }
    }

    fn splat_impulses(&mut self, impulses: &[(usize, f32)], k: &[f32], r: usize) {
        let w = self.w;
        let h = self.h;
        let mut y_coords = vec![0usize; k.len()];
        let mut x_coords = vec![0usize; k.len()];

        for &(idx, val) in impulses {
            let cy = idx / w;
            let cx = idx % w;
            if r == 0 {
                let ty = cy / SPLAT_TILE;
                let tx = cx / SPLAT_TILE;
                let tile = self.tiles[ty * self.tx_cnt + tx]
                    .get_or_insert_with(|| vec![0.0f32; SPLAT_TILE * SPLAT_TILE]);
                tile[(cy - ty * SPLAT_TILE) * SPLAT_TILE + (cx - tx * SPLAT_TILE)] += val;
                continue;
            }
            if cy >= r && cy + r < h && cx >= r && cx + r < w {
                let y0 = cy - r;
                let y1 = cy + r + 1;
                let x0 = cx - r;
                let x1 = cx + r + 1;
                let ty0 = y0 / SPLAT_TILE;
                let ty1 = (y1 - 1) / SPLAT_TILE;
                let tx0 = x0 / SPLAT_TILE;
                let tx1 = (x1 - 1) / SPLAT_TILE;
                for ty in ty0..=ty1 {
                    let tile_y0 = ty * SPLAT_TILE;
                    let iy0 = y0.max(tile_y0);
                    let iy1 = y1.min(tile_y0 + SPLAT_TILE);
                    for tx in tx0..=tx1 {
                        let tile_x0 = tx * SPLAT_TILE;
                        let ix0 = x0.max(tile_x0);
                        let ix1 = x1.min(tile_x0 + SPLAT_TILE);
                        let tile = self.tiles[ty * self.tx_cnt + tx]
                            .get_or_insert_with(|| vec![0.0f32; SPLAT_TILE * SPLAT_TILE]);
                        let kx_slice = &k[(ix0 - x0)..(ix1 - x0)];
                        let lx0 = ix0 - tile_x0;
                        let lx1 = ix1 - tile_x0;
                        for y in iy0..iy1 {
                            let wy = val * k[y - y0];
                            let row_off = (y - tile_y0) * SPLAT_TILE;
                            let dst = &mut tile[row_off + lx0..row_off + lx1];
                            for (d, &kx) in dst.iter_mut().zip(kx_slice.iter()) {
                                *d += wy * kx;
                            }
                        }
                    }
                }
            } else {
                let r_i = r as isize;
                for (dy, slot) in y_coords.iter_mut().enumerate() {
                    *slot = reflect_index(cy as isize + dy as isize - r_i, h);
                }
                for (dx, slot) in x_coords.iter_mut().enumerate() {
                    *slot = reflect_index(cx as isize + dx as isize - r_i, w);
                }
                for (&py, &ky) in y_coords.iter().zip(k.iter()) {
                    let wy = val * ky;
                    let ty = py / SPLAT_TILE;
                    let ly = py - ty * SPLAT_TILE;
                    let ly_off = ly * SPLAT_TILE;
                    let tile_row = ty * self.tx_cnt;
                    for (&px, &kx) in x_coords.iter().zip(k.iter()) {
                        let tx = px / SPLAT_TILE;
                        let lx = px - tx * SPLAT_TILE;
                        let tile = self.tiles[tile_row + tx]
                            .get_or_insert_with(|| vec![0.0f32; SPLAT_TILE * SPLAT_TILE]);
                        tile[ly_off + lx] += wy * kx;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Ink Line
// ============================================================================

/// Printed coverage and density multiplier for solid line work.
pub fn ink_line(
    cov: &GrayImg,
    p: &TypeParams,
    spread_um: f32,
    ppmm: f32,
    seed: i64,
    ink: &str,
    enabled: bool,
) -> (GrayImg, GrayImg) {
    let w = cov.w;
    let h = cov.h;
    if !enabled || w == 0 || h == 0 || cov.max() <= 0.0 {
        return (cov.clone(), GrayImg::filled(w, h, 1.0));
    }

    let n = w * h;
    let inv_ppmm = 1.0 / ppmm.max(1e-6);
    let mut c = cov.clone();

    // 1. Counter fill-in
    {
        let mut rng = rng_for(seed, &format!("type{ink}:fill"));
        if p.fill_in > 0.0 {
            c = fill_counters(&c, p.fill_in, ppmm, &mut rng, p.fill_by_area);
        }
    }

    // 2. Baseline wobble
    {
        let mut rng = rng_for(seed, &format!("type{ink}:wobble"));
        if p.baseline_wobble_um > 0.0 {
            let amp = p.baseline_wobble_um / 1000.0 * ppmm;
            let dy = smooth_noise(h, w, 1.0, (1.2 * ppmm, 4.0 * ppmm), &mut rng);
            let mut warped = GrayImg::zeros(w, h);
            warped
                .data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let yf = y as f32;
                    let dy_row = dy.row(y);
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        *dst = sample_bilinear_gray(
                            &c,
                            yf - amp * dy_row[x],
                            x as f32,
                            BorderMode::Constant(0.0),
                        );
                    }
                });
            c = warped;
        }
    }

    // 3. Riding sorts
    {
        let mut rng = rng_for(seed, &format!("type{ink}:riding"));
        if p.riding > 0.0 {
            let coords: Vec<usize> = c
                .data
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| if v > 0.5 { Some(i) } else { None })
                .collect();
            let ink_cm2 = (coords.len() as f64) / (10.0 * ppmm as f64).powi(2);
            let n_r = rand_poisson(&mut rng, (p.riding as f64) * ink_cm2.max(0.0) * 4.0);
            if n_r > 0 && !coords.is_empty() {
                let k_cnt = n_r.min(50_000);
                let mut map: HashMap<usize, f32> = HashMap::with_capacity(k_cnt.min(1024));
                for _ in 0..k_cnt {
                    let idx = coords[rng.gen_range(0..coords.len())];
                    let sign = if rng.gen::<bool>() { 1.0f32 } else { -1.0f32 };
                    map.insert(idx, sign * rng.gen_range(0.5f32..1.0));
                }
                let mut impulses: Vec<(usize, f32)> = map.into_iter().collect();
                impulses.sort_unstable_by_key(|&(idx, _)| idx);

                let s_ = (0.45 * ppmm).max(1.0);
                let factor = 2.0 * PI * s_ * s_ * 0.05 * ppmm;
                let (kern, rad) = gaussian_kernel_1d(s_);
                let splat_ops = (impulses.len() as u64)
                    .saturating_mul(kern.len() as u64)
                    .saturating_mul(kern.len() as u64);

                if splat_ops <= (n as u64).saturating_mul(4) {
                    let mut grid = SparseGrid::new(w, h);
                    grid.splat_impulses(&impulses, &kern, rad);
                    let tx_cnt = grid.tx_cnt;
                    let updates: Vec<Vec<(usize, f32)>> = grid
                        .tiles
                        .par_iter()
                        .enumerate()
                        .filter_map(|(tid, opt_tile)| {
                            let tile = opt_tile.as_ref()?;
                            let ty = tid / tx_cnt;
                            let tx = tid % tx_cnt;
                            let y0 = ty * SPLAT_TILE;
                            let x0 = tx * SPLAT_TILE;
                            let y1 = (y0 + SPLAT_TILE).min(h);
                            let x1 = (x0 + SPLAT_TILE).min(w);
                            let mut local_updates = Vec::new();
                            for y in y0..y1 {
                                let yf = y as f32;
                                let tile_row = (y - y0) * SPLAT_TILE;
                                let dst_row = y * w;
                                for x in x0..x1 {
                                    let bv = tile[tile_row + (x - x0)];
                                    if bv != 0.0 {
                                        let nv = sample_bilinear_gray(
                                            &c,
                                            yf + bv * factor,
                                            x as f32,
                                            BorderMode::Constant(0.0),
                                        );
                                        local_updates.push((dst_row + x, nv));
                                    }
                                }
                            }
                            Some(local_updates)
                        })
                        .collect();
                    for chunk in updates {
                        for (idx, nv) in chunk {
                            c.data[idx] = nv;
                        }
                    }
                } else {
                    let mut bump = GrayImg::zeros(w, h);
                    for &(idx, val) in &impulses {
                        bump.data[idx] = val;
                    }
                    let bump_blur = gaussian_filter_gray(&bump, s_, s_, BorderMode::Reflect);
                    let mut warped = GrayImg::zeros(w, h);
                    warped
                        .data
                        .par_chunks_exact_mut(w)
                        .enumerate()
                        .for_each(|(y, dst_row)| {
                            let yf = y as f32;
                            let b_row = bump_blur.row(y);
                            let c_row = c.row(y);
                            for (x, dst) in dst_row.iter_mut().enumerate() {
                                let bv = b_row[x];
                                *dst = if bv == 0.0 {
                                    c_row[x]
                                } else {
                                    sample_bilinear_gray(
                                        &c,
                                        yf + bv * factor,
                                        x as f32,
                                        BorderMode::Constant(0.0),
                                    )
                                };
                            }
                        });
                    c = warped;
                }
            }
        }
    }

    // 4. Multi-scale impression field (z for edge weight, z_ink for darkness)
    let (z, z_ink): (Option<GrayImg>, Option<GrayImg>) = {
        let mut rng = rng_for(seed, &format!("type{ink}:impr"));
        if p.impression_um > 0.0 || p.impression_ink > 0.0 || p.breaks > 0.0 {
            let sheet = smooth_noise(h, w, (20.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
            let col = smooth_noise(h, w, (4.0 * ppmm).max(2.0), (1.0, 12.0), &mut rng);
            let nl = smooth_noise(h, w, (0.5 * ppmm).max(0.8), (1.0, 60.0), &mut rng);
            let let_ = smooth_noise(h, w, (0.12 * ppmm).max(0.5), (1.0, 1.0), &mut rng);

            let inv_z_norm =
                1.0 / (0.55f32.powi(2) + 0.70f32.powi(2) + 0.20f32.powi(2) + 0.25f32.powi(2))
                    .sqrt();
            let z_data: Vec<f32> = (0..n)
                .into_par_iter()
                .map(|i| {
                    (0.55 * sheet.data[i]
                        + 0.70 * col.data[i]
                        + 0.20 * nl.data[i]
                        + 0.25 * let_.data[i])
                        * inv_z_norm
                })
                .collect();

            let wl = p.letter_ink;
            let wa = p.area_ink;
            let area = if wa > 0.0 {
                let a1 = smooth_noise(h, w, (3.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
                let a2 = smooth_noise(h, w, (10.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
                let data: Vec<f32> = a1
                    .data
                    .par_iter()
                    .zip(a2.data.par_iter())
                    .map(|(&v1, &v2)| (v1 + 0.8 * v2) / 1.28)
                    .collect();
                Some(GrayImg::from_vec(w, h, data))
            } else {
                None
            };

            let inv_zi_norm =
                1.0 / (0.3f32.powi(2) + 0.3f32.powi(2) + 0.1f32.powi(2) + wl * wl + wa * wa)
                    .sqrt();
            let zi_data: Vec<f32> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let av = area.as_ref().map_or(0.0, |a| a.data[i]);
                    (0.3 * sheet.data[i]
                        + 0.3 * col.data[i]
                        + 0.1 * nl.data[i]
                        + wl * let_.data[i]
                        + wa * av)
                        * inv_zi_norm
                })
                .collect();

            (
                Some(GrayImg::from_vec(w, h, z_data)),
                Some(GrayImg::from_vec(w, h, zi_data)),
            )
        } else {
            (None, None)
        }
    };

    // Preserve pre-damage coverage for skeleton ridge preservation
    let need_keep = p.breaks > 0.0 || p.damage > 0.0;
    let may_modify_c = (p.damage > 0.0 && p.damage_in_ink) || p.dot_variation > 0.0;
    let c_keep = if need_keep && may_modify_c {
        Some(c.clone())
    } else {
        None
    };
    let mut c_modified_after_keep = false;

    // 5. Pre-spread metal damage (damage_in_ink)
    {
        let mut rng = rng_for(seed, &format!("type{ink}:damage"));
        if p.damage > 0.0 && p.damage_in_ink {
            let m: Vec<bool> = c.data.par_iter().map(|&v| v > 0.5).collect();
            let er = binary_erosion_iter(&m, w, h, 1);
            let mut ink_count = 0usize;
            let mut edge_idx = Vec::new();
            for i in 0..n {
                if m[i] {
                    ink_count += 1;
                    if !er[i] {
                        edge_idx.push(i);
                    }
                }
            }
            let ink_cm2 = (ink_count as f64) / (10.0 * ppmm as f64).powi(2);
            let n_d = rand_poisson(&mut rng, (p.damage as f64) * ink_cm2 * 4.0);
            if n_d > 0 && !edge_idx.is_empty() {
                c_modified_after_keep = true;
                let k_cnt = n_d.min(50_000);
                let mut map: HashMap<usize, f32> = HashMap::with_capacity(k_cnt.min(1024));
                for _ in 0..k_cnt {
                    let idx = edge_idx[rng.gen_range(0..edge_idx.len())];
                    map.insert(idx, rng.gen_range(0.5f32..1.0));
                }
                let mut impulses: Vec<(usize, f32)> = map.into_iter().collect();
                impulses.sort_unstable_by_key(|&(idx, _)| idx);

                let r_ = (rng.gen_range(0.03f32..0.06) * ppmm).max(0.6);
                let scale_n = 2.0 * PI * r_ * r_;
                let (kern, rad) = gaussian_kernel_1d(r_);
                let splat_ops = (impulses.len() as u64)
                    .saturating_mul(kern.len() as u64)
                    .saturating_mul(kern.len() as u64);

                if splat_ops <= (n as u64).saturating_mul(4) {
                    let mut grid = SparseGrid::new(w, h);
                    grid.splat_impulses(&impulses, &kern, rad);
                    let tx_cnt = grid.tx_cnt;
                    for (tid, opt_tile) in grid.tiles.iter().enumerate() {
                        let Some(tile) = opt_tile.as_ref() else {
                            continue;
                        };
                        let ty = tid / tx_cnt;
                        let tx = tid % tx_cnt;
                        let y0 = ty * SPLAT_TILE;
                        let x0 = tx * SPLAT_TILE;
                        let y1 = (y0 + SPLAT_TILE).min(h);
                        let x1 = (x0 + SPLAT_TILE).min(w);
                        for y in y0..y1 {
                            let tile_row = (y - y0) * SPLAT_TILE;
                            let dst_row = y * w;
                            for x in x0..x1 {
                                let nv = tile[tile_row + (x - x0)];
                                if nv != 0.0 {
                                    c.data[dst_row + x] *= 1.0 - (nv * scale_n).clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                } else {
                    let mut nick = GrayImg::zeros(w, h);
                    for &(idx, val) in &impulses {
                        nick.data[idx] = val;
                    }
                    let nick_blur = gaussian_filter_gray(&nick, r_, r_, BorderMode::Reflect);
                    c.data
                        .par_iter_mut()
                        .zip(nick_blur.data.par_iter())
                        .for_each(|(cv, &nv)| {
                            *cv *= 1.0 - (nv * scale_n).clamp(0.0, 1.0);
                        });
                }
            }
        }
    }

    // 6. Small dot variation (periods, leader dots, i-dots)
    {
        let mut rng = rng_for(seed, &format!("type{ink}:dots"));
        if p.dot_variation > 0.0 {
            let m: Vec<bool> = c.data.par_iter().map(|&v| v > 0.5).collect();
            let (lab_d, n_dd) = connected_components(&m, w, h, false);
            if n_dd > 0 {
                let n_us = n_dd as usize;
                let mut area_d = vec![0usize; n_us + 1];
                for &l in &lab_d {
                    if l != 0 {
                        area_d[l as usize] += 1;
                    }
                }
                let bboxes = component_bboxes(&lab_d, w, h, n_dd);
                let max_a = (0.4 * ppmm).powi(2);
                let mut small = vec![false; n_us + 1];
                let mut any_small = false;
                for l in 1..=n_us {
                    let box_area = match bboxes[l] {
                        Some((x0, y0, x1, y1)) => (x1 - x0) * (y1 - y0),
                        None => 1,
                    };
                    let af = area_d[l] as f32;
                    if af <= max_a && af >= 0.55 * (box_area as f32) {
                        small[l] = true;
                        any_small = true;
                    }
                }
                if any_small {
                    c_modified_after_keep = true;
                    let mut g_ = vec![0.0f32; n_us + 1];
                    let mut any_grow = false;
                    // Draw normal for 0..=n_us, keeping only small labels
                    let _ = rand_normal(&mut rng);
                    for l in 1..=n_us {
                        let v = rand_normal(&mut rng);
                        if small[l] {
                            g_[l] = v;
                            if v > 0.8 {
                                any_grow = true;
                            }
                        }
                    }
                    let dv = p.dot_variation;
                    c.data
                        .par_iter_mut()
                        .zip(lab_d.par_iter())
                        .for_each(|(cv, &l)| {
                            if l > 0 {
                                *cv = (*cv * (1.0 + dv * 0.25 * g_[l as usize])).clamp(0.0, 1.0);
                            }
                        });
                    if any_grow && dv > 0.3 {
                        let grow_src = GrayImg {
                            w,
                            h,
                            data: c
                                .data
                                .par_iter()
                                .zip(lab_d.par_iter())
                                .map(|(&cv, &l)| if g_[l as usize] > 0.8 { cv } else { 0.0 })
                                .collect(),
                        };
                        let grow = max_filter_gray(&grow_src, 3);
                        c.data
                            .par_iter_mut()
                            .zip(grow.data.par_iter())
                            .for_each(|(cv, &gv)| {
                                *cv = cv.max(0.6 * gv);
                            });
                    }
                }
            }
        }
    }

    // 7. Spread + impression + wander + roughness -> anti-aliased gradient level-set
    let spread = (spread_um + p.bleed_um + p.weight_um) / 1000.0 * ppmm;
    let rough = p.edge_roughness_um / 1000.0 * ppmm;
    let mut shift = match &z {
        Some(z_img) => {
            let imp_px = p.impression_um / 1000.0 * ppmm;
            GrayImg {
                w,
                h,
                data: z_img
                    .data
                    .par_iter()
                    .map(|&zv| spread + imp_px * zv)
                    .collect(),
            }
        }
        None => GrayImg::filled(w, h, spread),
    };

    {
        let mut rng = rng_for(seed, &format!("type{ink}:wander"));
        if p.wander_um > 0.0 {
            let w1 = smooth_noise(h, w, (1.2 * ppmm).max(1.0), (1.0, 1.0), &mut rng);
            let w2 = smooth_noise(h, w, (0.4 * ppmm).max(0.8), (1.0, 1.0), &mut rng);
            let amp = p.wander_um / 1000.0 * ppmm;
            shift
                .data
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, sv)| {
                    *sv += amp * (0.8 * w1.data[i] + 0.6 * w2.data[i]);
                });
        }
    }

    let sb = 0.55f32
        .max(0.6 * spread.abs())
        .max(0.35 * rough)
        .max(0.5 * p.impression_um / 1000.0 * ppmm)
        .clamp(0.55, 3.0);
    let b = gaussian_filter_gray(&c, sb, sb, BorderMode::Reflect);

    let mut cached_keep_edt: Option<(Vec<bool>, GrayImg)> = None;
    {
        let mut rng = rng_for(seed, &format!("type{ink}:rough"));
        if rough > 0.02 {
            let n1 = smooth_noise(h, w, (0.05 * ppmm).max(0.6), (1.0, 1.0), &mut rng);
            let n2 = smooth_noise(h, w, (0.015 * ppmm).max(0.45), (1.0, 1.0), &mut rng);
            if p.bold_smooth > 0.0 {
                let m: Vec<bool> = c.data.par_iter().map(|&v| v > 0.5).collect();
                let edt = distance_transform_edt(&m, w, h);
                let hw0 = max_filter_gray(&edt, 5);
                if need_keep && !c_modified_after_keep {
                    cached_keep_edt = Some((m, edt));
                }
                let bs = p.bold_smooth;
                shift
                    .data
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, sv)| {
                        let nz = 0.8 * n1.data[i] + 0.45 * n2.data[i];
                        let rr = rough
                            * (1.0 - bs * ((hw0.data[i] * inv_ppmm - 0.1) / 0.2).clamp(0.0, 1.0))
                                .clamp(0.2, 1.0);
                        *sv += rr * nz.abs() - 0.25 * rr * (-nz).max(0.0);
                    });
            } else {
                shift
                    .data
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, sv)| {
                        let nz = 0.8 * n1.data[i] + 0.45 * n2.data[i];
                        *sv += rough * nz.abs() - 0.25 * rough * (-nz).max(0.0);
                    });
            }
        }
    }

    let (gy, gx) = gradient_gray(&b);
    let inv_sb = 1.0 / sb;
    let rough_keep = if rough > 0.0 { 0.85f32 } else { 1.0f32 };
    let mut out = GrayImg {
        w,
        h,
        data: (0..n)
            .into_par_iter()
            .map(|i| {
                let bi = b.data[i];
                if bi <= 0.003 {
                    let ci = c.data[i];
                    if ci > 0.98 && shift.data[i] >= 0.0 {
                        return (ci * rough_keep).clamp(0.0, 1.0);
                    }
                    return 0.0;
                }
                let level = ndtr(-shift.data[i] * inv_sb);
                let g = gx.data[i].hypot(gy.data[i]).max(1e-4);
                let mut v = ((bi - level) / g + 0.5).clamp(0.0, 1.0);
                v *= ((bi - 0.003) / 0.02).clamp(0.0, 1.0);
                let ci = c.data[i];
                if ci > 0.98 && shift.data[i] >= 0.0 {
                    v = v.max((ci * rough_keep).clamp(0.0, 1.0));
                }
                v
            })
            .collect(),
    };

    // 8. Worn type breaks
    {
        let mut rng = rng_for(seed, &format!("type{ink}:breaks"));
        if p.breaks > 0.0 {
            if let Some(ref z_img) = z {
                let m: Vec<bool> = out.data.par_iter().map(|&v| v > 0.5).collect();
                let half = distance_transform_edt(&m, w, h);
                let nb1 = smooth_noise(h, w, (0.06 * ppmm).max(0.8), (1.0, 1.0), &mut rng);
                let nb2 = smooth_noise(h, w, (0.15 * ppmm).max(1.2), (1.0, 1.0), &mut rng);
                let t0 = ndtri(1.0 - (p.breaks.min(0.95) as f64) * 0.5) as f32;
                out.data.par_iter_mut().enumerate().for_each(|(i, ov)| {
                    let nb = 0.8 * nb1.data[i] + 0.6 * nb2.data[i];
                    let kill = nb - (t0 + 6.0 * (half.data[i] * inv_ppmm) - 0.6 * z_img.data[i]);
                    *ov *= (1.0 - 1.5 * kill).clamp(0.0, 1.0);
                });
            }
        }
    }

    // 9. Edge sharpness variation
    {
        let mut rng = rng_for(seed, &format!("type{ink}:edgevar"));
        if p.edge_variation > 0.0 {
            let s = (0.035 * ppmm).max(0.5);
            let soft = gaussian_filter_gray(&out, s, s, BorderMode::Reflect);
            let ev = smooth_noise(h, w, (3.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
            let ev_amt = p.edge_variation;
            out.data.par_iter_mut().enumerate().for_each(|(i, ov)| {
                let w_ = (0.5 + 0.6 * ev.data[i]).clamp(0.0, 1.0) * ev_amt;
                *ov = *ov * (1.0 - w_) + soft.data[i] * w_;
            });
        }
    }

    // 10. Post-edge metal damage (nicks & spurs)
    {
        let mut rng = rng_for(seed, &format!("type{ink}:damage2"));
        if p.damage > 0.0 && !p.damage_in_ink {
            let m: Vec<bool> = out.data.par_iter().map(|&v| v > 0.5).collect();
            let er = binary_erosion_iter(&m, w, h, 1);
            let mut ink_count = 0usize;
            let mut edge_idx = Vec::new();
            for i in 0..n {
                if m[i] {
                    ink_count += 1;
                    if !er[i] {
                        edge_idx.push(i);
                    }
                }
            }
            let ink_cm2 = (ink_count as f64) / (10.0 * ppmm as f64).powi(2);
            let n_d = rand_poisson(&mut rng, (p.damage as f64) * ink_cm2 * 4.0);
            if n_d > 0 && !edge_idx.is_empty() {
                let k_cnt = n_d.min(50_000);
                let mut nick_map: HashMap<usize, f32> = HashMap::with_capacity(k_cnt.min(1024));
                let mut spur_map: HashMap<usize, f32> = HashMap::with_capacity((k_cnt / 4).min(256));
                for _ in 0..k_cnt {
                    let idx = edge_idx[rng.gen_range(0..edge_idx.len())];
                    if rng.gen::<f32>() < 0.2 {
                        spur_map.insert(idx, 1.0);
                    } else {
                        nick_map.insert(idx, 1.0);
                    }
                }
                let mut nick_imp: Vec<(usize, f32)> = nick_map.into_iter().collect();
                nick_imp.sort_unstable_by_key(|&(idx, _)| idx);
                let mut spur_imp: Vec<(usize, f32)> = spur_map.into_iter().collect();
                spur_imp.sort_unstable_by_key(|&(idx, _)| idx);

                let r_ = (0.05 * ppmm).max(0.6);
                let r_s = r_ * 0.8;
                let sn = 2.0 * PI * r_ * r_ * 1.3;
                let ss = 2.0 * PI * r_s * r_s * 1.1;
                let (kn, rn) = gaussian_kernel_1d(r_);
                let (ks, rs) = gaussian_kernel_1d(r_s);
                let splat_ops = (nick_imp.len() as u64)
                    .saturating_mul(kn.len() as u64)
                    .saturating_mul(kn.len() as u64)
                    .saturating_add(
                        (spur_imp.len() as u64)
                            .saturating_mul(ks.len() as u64)
                            .saturating_mul(ks.len() as u64),
                    );

                if splat_ops <= (n as u64).saturating_mul(4) {
                    let mut nick_grid = SparseGrid::new(w, h);
                    nick_grid.splat_impulses(&nick_imp, &kn, rn);
                    let mut spur_grid = SparseGrid::new(w, h);
                    spur_grid.splat_impulses(&spur_imp, &ks, rs);
                    let tx_cnt = nick_grid.tx_cnt;
                    for (tid, (opt_n, opt_s)) in nick_grid
                        .tiles
                        .iter()
                        .zip(spur_grid.tiles.iter())
                        .enumerate()
                    {
                        if opt_n.is_none() && opt_s.is_none() {
                            continue;
                        }
                        let ty = tid / tx_cnt;
                        let tx = tid % tx_cnt;
                        let y0 = ty * SPLAT_TILE;
                        let x0 = tx * SPLAT_TILE;
                        let y1 = (y0 + SPLAT_TILE).min(h);
                        let x1 = (x0 + SPLAT_TILE).min(w);
                        let nt = opt_n.as_deref();
                        let st = opt_s.as_deref();
                        for y in y0..y1 {
                            let tile_row = (y - y0) * SPLAT_TILE;
                            let dst_row = y * w;
                            for x in x0..x1 {
                                let local = tile_row + (x - x0);
                                let nv = nt.map_or(0.0, |t| (t[local] * sn).clamp(0.0, 1.0));
                                let sv = st.map_or(0.0, |t| (t[local] * ss).clamp(0.0, 1.0));
                                if nv != 0.0 || sv != 0.0 {
                                    let idx = dst_row + x;
                                    out.data[idx] =
                                        (out.data[idx] * (1.0 - nv) + sv).clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                } else {
                    let mut nick = GrayImg::zeros(w, h);
                    for &(idx, val) in &nick_imp {
                        nick.data[idx] = val;
                    }
                    let mut spur = GrayImg::zeros(w, h);
                    for &(idx, val) in &spur_imp {
                        spur.data[idx] = val;
                    }
                    let nick_blur = gaussian_filter_gray(&nick, r_, r_, BorderMode::Reflect);
                    let spur_blur = gaussian_filter_gray(&spur, r_s, r_s, BorderMode::Reflect);
                    out.data.par_iter_mut().enumerate().for_each(|(i, ov)| {
                        let nv = (nick_blur.data[i] * sn).clamp(0.0, 1.0);
                        let sv = (spur_blur.data[i] * ss).clamp(0.0, 1.0);
                        *ov = (*ov * (1.0 - nv) + sv).clamp(0.0, 1.0);
                    });
                }
            }
        }
    }

    // 11. Skeleton ridge preservation when breaks or damage are active
    if need_keep {
        let (m0, dt0) = match cached_keep_edt {
            Some(pair) => pair,
            None => {
                let ck = c_keep.as_ref().unwrap_or(&c);
                let m0: Vec<bool> = ck.data.par_iter().map(|&v| v > 0.5).collect();
                let dt0 = distance_transform_edt(&m0, w, h);
                (m0, dt0)
            }
        };
        let dt0_max = max_filter_gray(&dt0, 3);
        let ridge = GrayImg {
            w,
            h,
            data: (0..n)
                .into_par_iter()
                .map(|i| {
                    if m0[i] && dt0.data[i] >= dt0_max.data[i] - 1e-6 {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        };
        let keep = gaussian_filter_gray(&ridge, 0.6, 0.6, BorderMode::Reflect);
        out.data
            .par_iter_mut()
            .zip(keep.data.par_iter())
            .for_each(|(ov, &kv)| {
                let k = (kv * 2.5).clamp(0.0, 1.0) * 0.65;
                if k > *ov {
                    *ov = k;
                }
            });
    }

    // 12. Ink film density + solid mottle + pinholes
    let need_edt_out = p.film_density != 1.0
        || p.solid_density != 1.0
        || p.solid_mottle > 0.0
        || p.pinholes > 0.0;
    let dt_out = if need_edt_out {
        let m: Vec<bool> = out.data.par_iter().map(|&v| v > 0.5).collect();
        Some(distance_transform_edt(&m, w, h))
    } else {
        None
    };

    let mut dens = if p.film_density != 1.0 || p.solid_density != 1.0 {
        let base_d = if p.film_density != 1.0 {
            p.film_density
        } else {
            1.0
        };
        solid_density_map(dt_out.as_ref().unwrap(), base_d, p.solid_density, inv_ppmm)
    } else {
        GrayImg::filled(w, h, 1.0)
    };

    {
        let mut rng = rng_for(seed, &format!("type{ink}:solids"));
        if p.solid_mottle > 0.0 || p.pinholes > 0.0 {
            let inner = solid_interior_weight(dt_out.as_ref().unwrap(), inv_ppmm);

            if p.solid_mottle > 0.0 {
                apply_solid_mottle(
                    &mut dens,
                    &inner,
                    p.solid_mottle,
                    &[
                        ((0.08 * ppmm).max(0.6), 0.7),
                        ((1.0 * ppmm).max(1.0), 0.7),
                    ],
                    &mut rng,
                );
            }

            if p.pinholes > 0.0 {
                apply_pinholes(
                    &mut out,
                    &inner,
                    p.pinholes,
                    p.pinhole_clustering,
                    ppmm,
                    &mut rng,
                );
            }
        }
    }

    // 13. Impression ink darkness
    if p.impression_ink > 0.0 {
        if let Some(ref zi) = z_ink {
            let imp_ink = p.impression_ink;
            dens.data
                .par_iter_mut()
                .zip(zi.data.par_iter())
                .for_each(|(dv, &zv)| {
                    *dv *= (1.0 + imp_ink * zv).clamp(0.25, 2.0);
                });
        }
    }

    // 14. Inking variation
    {
        let mut rng = rng_for(seed, &format!("type{ink}:inkvar"));
        if p.inking_variation > 0.0 {
            let iv1 = smooth_noise(h, w, (4.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);
            let iv2 = smooth_noise(h, w, (0.08 * ppmm).max(0.5), (1.0, 1.0), &mut rng);
            let iv = p.inking_variation;
            dens.data.par_iter_mut().enumerate().for_each(|(i, dv)| {
                *dv *= 1.0 + iv * (0.85 * iv1.data[i] + 0.4 * iv2.data[i]);
            });
        }
    }

    // 15. Letterpress squash halo
    if p.squash_halo > 0.0 {
        let s = (0.08 * ppmm).max(1.0);
        let inner = gaussian_filter_gray(&out, s, s, BorderMode::Reflect);
        let sh = p.squash_halo;
        dens.data.par_iter_mut().enumerate().for_each(|(i, dv)| {
            let ov = out.data[i];
            let rim = (ov - inner.data[i]).clamp(0.0, 1.0);
            *dv *= 1.0 - 0.5 * sh * ov + 2.5 * sh * rim;
        });
    }

    // 16. Ghosting
    if p.ghost > 0.0 {
        let d = p.ghost_mm * ppmm;
        let s = (0.04 * ppmm).max(0.7);
        let blurred = gaussian_filter_gray(&out, s, s, BorderMode::Reflect);
        let shifted = shift_gray(&blurred, d, 0.35 * d, BorderMode::Constant(0.0));
        let ghost_amt = p.ghost;
        let film_d = p.film_density;
        out.data
            .par_iter_mut()
            .zip(dens.data.par_iter_mut())
            .zip(shifted.data.par_iter())
            .for_each(|((ov, dv), &sv)| {
                let gh = (sv * ghost_amt).clamp(0.0, 1.0);
                let o = *ov;
                let tot = 1.0 - (1.0 - o) * (1.0 - gh);
                if tot > 1e-4 {
                    *dv = (o * *dv + gh * (1.0 - o) * film_d) / tot;
                }
                *ov = tot;
            });
    }

    dens.data.par_iter_mut().for_each(|v| {
        *v = v.clamp(0.05, 2.5);
    });

    (out, dens)
}

// ============================================================================
// Treat Tints
// ============================================================================

/// Offset flat tint regions per component and add uneven patchy fill.
pub fn treat_tints(
    tint: &GrayImg,
    p: &TypeParams,
    ppmm: f32,
    seed: i64,
    ink: &str,
) -> GrayImg {
    let w = tint.w;
    let h = tint.h;
    if w == 0 || h == 0 || tint.max() <= 0.0 || (p.tint_offset_um <= 0.0 && p.tint_unevenness <= 0.0)
    {
        return tint.clone();
    }

    let mut rng = rng_for(seed, &format!("tint{ink}"));
    let mut out = tint.clone();

    if p.tint_offset_um > 0.0 {
        let mask: Vec<bool> = tint.data.par_iter().map(|&v| v > 0.01).collect();
        let (lab, n) = connected_components(&mask, w, h, false);
        let bboxes = component_bboxes(&lab, w, h, n);
        let mut res = GrayImg::zeros(w, h);

        for (i, bbox) in bboxes.iter().enumerate().skip(1) {
            let Some((x0, y0, x1, y1)) = *bbox else {
                continue;
            };
            let a = rng.gen_range(0.0f32..2.0 * PI);
            let r = rng.gen_range(0.3f32..1.0) * p.tint_offset_um / 1000.0 * ppmm;
            let pad = (r.ceil() as usize) + 2;
            let ys0 = y0.saturating_sub(pad);
            let ys1 = (y1 + pad).min(h);
            let xs0 = x0.saturating_sub(pad);
            let xs1 = (x1 + pad).min(w);
            let sub_w = xs1 - xs0;
            let sub_h = ys1 - ys0;
            if sub_w == 0 || sub_h == 0 {
                continue;
            }

            let label_u32 = i as u32;
            let mut part = GrayImg::zeros(sub_w, sub_h);
            for dy in 0..sub_h {
                let src_off = (ys0 + dy) * w + xs0;
                let dst_row = part.row_mut(dy);
                for dx in 0..sub_w {
                    if lab[src_off + dx] == label_u32 {
                        dst_row[dx] = out.data[src_off + dx];
                    }
                }
            }

            let shifted = shift_gray(&part, r * a.cos(), r * a.sin(), BorderMode::Constant(0.0));
            for dy in 0..sub_h {
                let dst_off = (ys0 + dy) * w + xs0;
                let src_row = shifted.row(dy);
                for (dst, &v) in res.data[dst_off..dst_off + sub_w]
                    .iter_mut()
                    .zip(src_row.iter())
                {
                    if v > *dst {
                        *dst = v;
                    }
                }
            }
        }
        out = res;
    }

    if p.tint_unevenness > 0.0 {
        let u1 = smooth_noise(h, w, (1.5 * ppmm).max(1.0), (1.0, 1.0), &mut rng);
        let u2 = smooth_noise(h, w, (0.3 * ppmm).max(0.7), (1.0, 1.0), &mut rng);
        let tu = p.tint_unevenness;
        out.data.par_iter_mut().enumerate().for_each(|(i, v)| {
            *v *= (1.0 + tu * (0.7 * u1.data[i] + 0.5 * u2.data[i])).clamp(0.0, 1.6);
        });
    }

    out.data.par_iter_mut().for_each(|v| {
        *v = v.clamp(0.0, 1.0);
    });
    out
}


// ============================================================================
// Shared solid-ink film helpers (also used by the composable `ink_lay` transfer)
// ============================================================================

/// Per-pixel ink film density that ramps from `base_d` on fine strokes to
/// `solid_d` inside solids wider than ~0.6 mm (`dt` = inside distance, px).
pub(crate) fn solid_density_map(dt: &GrayImg, base_d: f32, solid_d: f32, inv_ppmm: f32) -> GrayImg {
    let hw = max_filter_gray(dt, 3);
    let delta_d = solid_d - base_d;
    GrayImg {
        w: dt.w,
        h: dt.h,
        data: hw
            .data
            .par_iter()
            .map(|&v| {
                let wide = ((v * inv_ppmm - 0.25) / 0.35).clamp(0.0, 1.0);
                base_d + delta_d * wide
            })
            .collect(),
    }
}

/// 0..1 weight of how far a pixel sits inside a solid (0 on edges and thin
/// strokes, 1 from ~0.45 mm inside), from an inside-distance map in px.
pub(crate) fn solid_interior_weight(dt: &GrayImg, inv_ppmm: f32) -> Vec<f32> {
    dt.data
        .par_iter()
        .map(|&v| ((v * inv_ppmm - 0.15) / 0.3).clamp(0.0, 1.0))
        .collect()
}

/// Multiply `dens` by `1 + amount * inner * sum(weight_i * noise_i)`, one
/// smooth-noise layer per `(sigma_px, weight)` (noise drawn in order from `rng`).
pub(crate) fn apply_solid_mottle(
    dens: &mut GrayImg,
    inner: &[f32],
    amount: f32,
    layers: &[(f32, f32)],
    rng: &mut impl Rng,
) {
    let (w, h) = (dens.w, dens.h);
    let noises: Vec<(GrayImg, f32)> = layers
        .iter()
        .map(|&(sig, wt)| (smooth_noise(h, w, sig, (1.0, 1.0), rng), wt))
        .collect();
    dens.data.par_iter_mut().enumerate().for_each(|(i, dv)| {
        let mut acc = 0.0f32;
        for (nz, wt) in &noises {
            acc += wt * nz.data[i];
        }
        *dv *= 1.0 + amount * inner[i] * acc;
    });
}

/// Punch Poisson-distributed pinholes (`pinholes` per cm² of solid interior)
/// into the coverage map `out`, only where `inner > 0.5`.
pub(crate) fn apply_pinholes(
    out: &mut GrayImg,
    inner: &[f32],
    pinholes: f32,
    pinhole_clustering: f32,
    ppmm: f32,
    rng: &mut impl Rng,
) {
    let (w, h) = (out.w, out.h);
    let n = w * h;
    let inner_sum: f64 = inner.par_iter().map(|&v| v as f64).sum();
    let n_ = rand_poisson(
        rng,
        (pinholes as f64) * inner_sum / (10.0 * ppmm as f64).powi(2),
    );
    if n_ > 0 {
        let thin = if pinhole_clustering > 0.0 {
            Some(smooth_noise(
                h,
                w,
                (2.5 * ppmm).max(2.0),
                (1.0, 1.0),
                rng,
            ))
        } else {
            None
        };
        let thr = 2.2 * pinhole_clustering - 1.0;
        let sel: Vec<usize> = match &thin {
            Some(th) => (0..n)
                .filter(|&i| inner[i] > 0.5 && th.data[i] > thr)
                .collect(),
            None => (0..n).filter(|&i| inner[i] > 0.5).collect(),
        };
        if !sel.is_empty() {
            let k_cnt = n_.min(200_000);
            let mut map: HashMap<usize, f32> = HashMap::with_capacity(k_cnt.min(1024));
            for _ in 0..k_cnt {
                let idx = sel[rng.gen_range(0..sel.len())];
                map.insert(idx, rng.gen_range(0.5f32..1.0));
            }
            let mut impulses: Vec<(usize, f32)> = map.into_iter().collect();
            impulses.sort_unstable_by_key(|&(idx, _)| idx);

            let s = (0.025 * ppmm).max(0.5);
            let (kern, rad) = gaussian_kernel_1d(s);
            let splat_ops = (impulses.len() as u64)
                .saturating_mul(kern.len() as u64)
                .saturating_mul(kern.len() as u64);

            if splat_ops <= (n as u64).saturating_mul(4) {
                let mut grid = SparseGrid::new(w, h);
                grid.splat_impulses(&impulses, &kern, rad);
                let tx_cnt = grid.tx_cnt;
                for (tid, opt_tile) in grid.tiles.iter().enumerate() {
                    let Some(tile) = opt_tile.as_ref() else {
                        continue;
                    };
                    let ty = tid / tx_cnt;
                    let tx = tid % tx_cnt;
                    let y0 = ty * SPLAT_TILE;
                    let x0 = tx * SPLAT_TILE;
                    let y1 = (y0 + SPLAT_TILE).min(h);
                    let x1 = (x0 + SPLAT_TILE).min(w);
                    for y in y0..y1 {
                        let tile_row = (y - y0) * SPLAT_TILE;
                        let dst_row = y * w;
                        for x in x0..x1 {
                            let pv = tile[tile_row + (x - x0)];
                            if pv != 0.0 {
                                out.data[dst_row + x] *=
                                    1.0 - (pv * 6.0).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            } else {
                let mut pin = GrayImg::zeros(w, h);
                for &(idx, val) in &impulses {
                    pin.data[idx] = val;
                }
                let pin_blur = gaussian_filter_gray(&pin, s, s, BorderMode::Reflect);
                out.data
                    .par_iter_mut()
                    .zip(pin_blur.data.par_iter())
                    .for_each(|(ov, &pv)| {
                        *ov *= 1.0 - (pv * 6.0).clamp(0.0, 1.0);
                    });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_tints_separates_solid_and_flat_tint() {
        let mut cov = GrayImg::zeros(80, 80);
        // Solid block on left
        for y in 10..30 {
            for x in 10..30 {
                cov.set(x, y, 1.0);
            }
        }
        // Flat 50% tint block on right
        for y in 40..70 {
            for x in 40..70 {
                cov.set(x, y, 0.5);
            }
        }
        let (solid, tint) = split_tints(&cov, 10.0);
        assert!((solid.get(20, 20) - 1.0).abs() < 1e-6);
        assert_eq!(tint.get(20, 20), 0.0);
        assert_eq!(solid.get(55, 55), 0.0);
        assert!((tint.get(55, 55) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_ink_line_all_effects() {
        // Draw a ring (counter) and a solid bar
        let mut cov = GrayImg::zeros(128, 128);
        for y in 20..50 {
            for x in 20..50 {
                let outer = !(25..45).contains(&y) || !(25..45).contains(&x);
                if outer {
                    cov.set(x, y, 1.0);
                }
            }
        }
        // Small dot for dot_variation
        for y in 70..74 {
            for x in 30..34 {
                cov.set(x, y, 1.0);
            }
        }
        // Wide solid bar for solid_mottle / pinholes / solid_density
        for y in 70..115 {
            for x in 60..115 {
                cov.set(x, y, 1.0);
            }
        }

        let p = TypeParams {
            fill_in: 0.5,
            baseline_wobble_um: 20.0,
            riding: 2.0,
            impression_um: 10.0,
            impression_ink: 0.15,
            area_ink: 0.2,
            dot_variation: 0.5,
            wander_um: 8.0,
            edge_roughness_um: 8.0,
            bold_smooth: 0.5,
            breaks: 0.15,
            edge_variation: 0.2,
            damage: 2.0,
            film_density: 0.85,
            solid_density: 1.0,
            solid_mottle: 0.1,
            pinholes: 10.0,
            pinhole_clustering: 0.3,
            inking_variation: 0.08,
            squash_halo: 0.2,
            ghost: 0.1,
            ..Default::default()
        };

        let (out, dens) = ink_line(&cov, &p, 10.0, 10.0, 123, "K", true);
        assert_eq!((out.w, out.h), (128, 128));
        assert_eq!((dens.w, dens.h), (128, 128));
        assert!(out.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        assert!(dens.data.iter().all(|v| v.is_finite() && *v >= 0.05 && *v <= 2.5));
        assert!(out.max() > 0.9);
    }

    #[test]
    fn test_treat_tints() {
        let mut tint = GrayImg::zeros(80, 80);
        for y in 20..60 {
            for x in 20..60 {
                tint.set(x, y, 0.4);
            }
        }
        let p = TypeParams {
            tint_offset_um: 200.0,
            tint_unevenness: 0.2,
            ..Default::default()
        };
        let out = treat_tints(&tint, &p, 10.0, 99, "C");
        assert_eq!((out.w, out.h), (80, 80));
        assert!(out.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        assert!(out.max() > 0.2);
    }

    #[test]
    fn test_sparse_grid_matches_gaussian_filter_reflect() {
        let (w, h) = (150, 140);
        let impulses = vec![
            (0, 0.9),              // top-left corner (border reflect)
            (w - 1, -0.7),         // top-right corner
            (3 * w + 2, 0.6),      // near top-left border (overlaps corner)
            (70 * w + 75, 1.0),    // interior
            (72 * w + 77, -0.5),   // overlapping interior
            ((h - 1) * w + w - 2, 0.8), // bottom-right border
        ];
        let mut dense = GrayImg::zeros(w, h);
        for &(idx, val) in &impulses {
            dense.data[idx] = val;
        }
        let sigma = 3.2_f32;
        let expected = gaussian_filter_gray(&dense, sigma, sigma, BorderMode::Reflect);

        let (kern, rad) = gaussian_kernel_1d(sigma);
        let mut grid = SparseGrid::new(w, h);
        grid.splat_impulses(&impulses, &kern, rad);

        let mut max_diff = 0.0f32;
        for y in 0..h {
            let ty = y / SPLAT_TILE;
            let ly = y - ty * SPLAT_TILE;
            for x in 0..w {
                let tx = x / SPLAT_TILE;
                let lx = x - tx * SPLAT_TILE;
                let got = grid.tiles[ty * grid.tx_cnt + tx]
                    .as_ref()
                    .map_or(0.0, |t| t[ly * SPLAT_TILE + lx]);
                let diff = (got - expected.get(x, y)).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        assert!(max_diff < 1e-6, "max_diff={max_diff}");
    }
}
