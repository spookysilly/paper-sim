//! Procedural print simulator orchestrator: executes all 5 stages
//! (`paper`, `photo`, `type`, `press` [screen + ink], `scan`), per-page seeded
//! parameter variation (`page_variant`), setoff/reverse helpers, and layer
//! directory loader (`load_layers_dir`) for benchmark parity testing.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use rand::Rng;
use rayon::prelude::*;
use serde::Deserialize;

use crate::img::{
    gaussian_filter_gray, linear_to_srgb_val, load_f32_gray, load_rgba_image, resize_cov, rng_for,
    smooth_noise, srgb_to_linear_rgb, BorderMode, GrayImg, RgbImg,
};
use crate::model::{PageArtwork, PhotoItem, PressParams, RenderInfo};
use crate::np_rng::NumpyPcg64;
use crate::press::{apply_inks, compensate_gain, dot_gain_curve, screen, ScreenOpts};
use crate::scan::scan_stage;

/// Standard normal sample using Box-Muller driven by `NumpyPcg64::next_double`.
fn np_normal(rng: &mut NumpyPcg64) -> f64 {
    let u1 = rng.next_double().max(f64::MIN_POSITIVE);
    let u2 = rng.next_double();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Gamma(shape, scale) sample using Marsaglia-Tsang driven by `NumpyPcg64::next_double`.
fn np_gamma(rng: &mut NumpyPcg64, shape: f64, scale: f64) -> f64 {
    if shape <= 0.0 || scale <= 0.0 {
        return 0.0;
    }
    if shape < 1.0 {
        let g = np_gamma(rng, shape + 1.0, 1.0);
        let u = rng.next_double().max(f64::MIN_POSITIVE);
        return g * u.powf(1.0 / shape) * scale;
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = np_normal(rng);
        let v_base = 1.0 + c * x;
        if v_base <= 0.0 {
            continue;
        }
        let v = v_base * v_base * v_base;
        let u = rng.next_double();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v * scale;
        }
        if u.max(f64::MIN_POSITIVE).ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v * scale;
        }
    }
}

/// Draw this page's own sheet and scan from the preset's variation ranges using `params.page.seed`.
pub fn page_variant(params: &PressParams) -> PressParams {
    let (pa, sc) = (&params.paper, &params.scan);
    if !(pa.stock_spread > 0.0
        || pa.age_variation > 0.0
        || sc.exposure_jitter > 0.0
        || sc.wb_jitter > 0.0
        || sc.edge_shade > 0.0
        || sc.banding > 0.0
        || pa.hairs > 0.0
        || !sc.jpeg_choices.is_empty()
        || pa.setoff > 0.0
        || sc.blur_jitter > 0.0
        || sc.lighting_jitter > 0.0
        || pa.tint_gradient > 0.0
        || sc.sharpen_share > 0.0
        || sc.wb_warm > 0.0
        || pa.speck_page_spread > 0.0
        || sc.light_blotch > 0.0)
    {
        return params.clone();
    }

    let mut q = params.clone();
    let variant_seed = params.page.seed.wrapping_mul(7919).wrapping_add(1013);
    let mut rng = NumpyPcg64::from_seed(variant_seed);

    let n_cols = pa.stock_colors.len() / 3;
    if pa.stock_spread > 0.0 && n_cols > 0 {
        let idx = rng.integers(n_cols);
        let tgt = srgb_to_linear_rgb([
            pa.stock_colors[idx * 3],
            pa.stock_colors[idx * 3 + 1],
            pa.stock_colors[idx * 3 + 2],
        ]);
        let base = srgb_to_linear_rgb(pa.color);
        let t = (pa.stock_spread as f64 * rng.uniform(0.6, 1.0)) as f32;
        let mut color_out = [0.0f32; 3];
        for (c, slot) in color_out.iter_mut().enumerate() {
            let lin =
                (base[c] * (1.0 - t) + tgt[c] * t) * (1.0 + 0.01 * (np_normal(&mut rng) as f32));
            *slot = linear_to_srgb_val(lin).clamp(0.0, 1.0);
        }
        q.paper.color = color_out;
    }

    if pa.age_variation > 0.0 {
        let a = pa.age_variation;
        q.paper.toning = (pa.toning * (rng.uniform(0.2, 1.8) as f32)
            + a * (rng.uniform(0.0, 0.08) as f32))
            .clamp(0.0, 0.4);
        q.paper.edge_yellowing =
            (pa.edge_yellowing + a * (rng.uniform(0.0, 0.35) as f32)).clamp(0.0, 1.0);
        let fox_add = if rng.next_double() < 0.35 {
            a * (rng.uniform(0.0, 0.25) as f32)
        } else {
            0.0
        };
        q.paper.foxing = (pa.foxing + fox_add).clamp(0.0, 1.0);
        q.paper.mottle = (pa.mottle * (rng.uniform(0.6, 1.6) as f32)).clamp(0.0, 0.2);
    }

    if sc.edge_shade > 0.0 {
        q.scan.edge_shade = if rng.next_double() < 0.6 {
            sc.edge_shade * (rng.uniform(0.3, 1.6) as f32)
        } else {
            0.0
        };
    }

    if sc.banding > 0.0 {
        q.scan.banding = if rng.next_double() < 0.15 {
            sc.banding * (rng.uniform(0.3, 1.5) as f32)
        } else {
            0.0
        };
    }

    if !sc.jpeg_choices.is_empty() {
        let idx = rng.integers(sc.jpeg_choices.len());
        q.scan.jpeg_quality = sc.jpeg_choices[idx].round() as i32;
    }

    if pa.setoff > 0.0 {
        q.paper.setoff = if rng.next_double() < 0.5 {
            pa.setoff * (rng.uniform(0.0, 1.5) as f32)
        } else {
            0.0
        };
    }

    if pa.hairs > 0.0 {
        q.paper.hairs = pa.hairs * (rng.uniform(0.0, 2.0) as f32);
    }

    if sc.focus_variation > 0.0 {
        q.scan.focus_variation =
            (sc.focus_variation * (rng.uniform(0.4, 1.6) as f32)).clamp(0.0, 1.0);
    }

    if pa.speck_page_spread > 0.0 && (pa.specks > 0.0 || pa.flecks > 0.0) {
        let k_ = if rng.next_double() < 0.3 * (pa.speck_page_spread as f64) {
            0.0_f32
        } else {
            let scale_g = (pa.speck_page_spread as f64).max(0.1);
            let shape_g = 1.0 / scale_g;
            np_gamma(&mut rng, shape_g, scale_g) as f32
        };
        q.paper.specks = pa.specks * k_;
        q.paper.flecks = pa.flecks * k_;
    }

    if sc.light_blotch > 0.0 {
        q.scan.light_blotch = sc.light_blotch * (rng.uniform(0.5, 1.5) as f32);
    }

    if sc.sharpen_share > 0.0 {
        q.scan.sharpen = if rng.next_double() < (sc.sharpen_share as f64) {
            sc.sharpen * (rng.uniform(0.5, 1.5) as f32)
        } else {
            0.0
        };
    }

    if sc.blur_jitter > 0.0 {
        let u = rng.uniform(0.0, 1.0);
        q.scan.blur_um =
            (sc.blur_um * (1.0 + sc.blur_jitter * (u.powf(1.5) as f32))).clamp(0.0, 200.0);
    }

    if sc.lighting_jitter > 0.0 {
        q.scan.lighting_falloff = (sc.lighting_falloff
            + sc.lighting_jitter * (rng.uniform(0.0, 1.0) as f32))
            .clamp(0.0, 0.8);
        q.scan.lighting_angle_deg = rng.uniform(0.0, 360.0) as f32;
    }

    if pa.tint_gradient > 0.0 {
        q.paper.tint_gradient = pa.tint_gradient * (rng.uniform(0.2, 1.6) as f32);
    }

    if sc.exposure_jitter > 0.0 {
        q.scan.white_level = (sc.white_level
            * (1.0 + sc.exposure_jitter * (np_normal(&mut rng) as f32)))
            .clamp(0.7, 1.0);
    }

    if sc.wb_jitter > 0.0 || sc.wb_warm > 0.0 {
        let w_ = sc.wb_warm * (rng.uniform(0.0, 1.0) as f32);
        let warm = [1.0 + w_, 1.0 - 0.3 * w_, 1.0 - w_];
        for ((dst, &wb_c), &wk) in q
            .scan
            .white_balance
            .iter_mut()
            .zip(sc.white_balance.iter())
            .zip(warm.iter())
        {
            let jitter = if sc.wb_jitter > 0.0 {
                sc.wb_jitter * (np_normal(&mut rng) as f32)
            } else {
                0.0
            };
            *dst = (wb_c * wk * (1.0 + jitter)).clamp(0.8, 1.2);
        }
    }

    q
}

/// Mirror horizontally and roll by `(dy, dx)` modulo `(h, w)`.
fn mirror_and_roll(k: &GrayImg, dy: isize, dx: isize) -> GrayImg {
    let (w, h) = (k.w, k.h);
    if w == 0 || h == 0 {
        return GrayImg::zeros(w, h);
    }
    let wi = w as isize;
    let hi = h as isize;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = (y as isize - dy).rem_euclid(hi) as usize;
            let src_row = k.row(sy);
            for (x, slot) in dst_row.iter_mut().enumerate() {
                let sx_rolled = (x as isize - dx).rem_euclid(wi) as usize;
                let sx = w - 1 - sx_rolled;
                *slot = src_row[sx];
            }
        });
    GrayImg { w, h, data: out }
}

/// Set-off: ink of the facing page transferred onto this one (mirrored, soft, faint)
/// in a few patches.
pub fn setoff_map(k: &GrayImg, amount: f32, ppmm: f32, seed: i64) -> GrayImg {
    let (h, w) = (k.h, k.w);
    if w == 0 || h == 0 {
        return GrayImg::zeros(w, h);
    }
    let mut rng = rng_for(seed.wrapping_add(4421), "setoff");
    let dy = (rng.gen_range(0.1_f32..0.9_f32) * h as f32) as isize;
    let dx = (rng.gen_range(0.1_f32..0.9_f32) * w as f32) as isize;
    let rolled = mirror_and_roll(k, dy, dx);
    let sig = (0.08 * ppmm).max(0.6);
    let src = gaussian_filter_gray(&rolled, sig, sig, BorderMode::Reflect);
    let patches = smooth_noise(h, w, (12.0 * ppmm).max(2.0), (1.0, 1.0), &mut rng);

    let data: Vec<f32> = src
        .data
        .par_iter()
        .zip(patches.data.par_iter())
        .map(|(&s, &p)| {
            let pm = ((p - 1.3).max(0.0) * 2.5).clamp(0.0, 1.0);
            (amount * s * pm).clamp(0.0, 0.3)
        })
        .collect();
    GrayImg { w, h, data }
}

/// Stand-in for the reverse page when none is given: this page's own line work
/// mirrored and shifted so it never lines up with the front.
pub fn synthetic_reverse(k: &GrayImg, seed: i64) -> GrayImg {
    let (h, w) = (k.h, k.w);
    if w == 0 || h == 0 {
        return GrayImg::zeros(w, h);
    }
    let mut rng = rng_for(seed.wrapping_add(9173), "synthetic_reverse");
    let dy = (rng.gen_range(0.15_f32..0.4_f32) * h as f32) as isize;
    let dx = (rng.gen_range(0.2_f32..0.45_f32) * w as f32) as isize;
    mirror_and_roll(k, dy, dx)
}

/// Execute all 5 simulation stages (`paper`, `photo`, `type`, `screen`, `ink`, `scan`)
/// and return the rendered sRGB image plus detailed stage timings in `RenderInfo`.
pub fn render(
    artwork: &PageArtwork,
    params: &PressParams,
    scale: f32,
    block: bool,
) -> Result<(RgbImg, RenderInfo)> {
    let params = if !block {
        page_variant(params)
    } else {
        params.clone()
    };

    let t_all = Instant::now();

    let w = ((artwork.size_px.0 as f32 * scale).round() as usize).max(1);
    let h = ((artwork.size_px.1 as f32 * scale).round() as usize).max(1);

    let line: HashMap<String, GrayImg> = artwork
        .line
        .iter()
        .map(|(k, v)| (k.clone(), resize_cov(v, w, h)))
        .collect();
    let spot: HashMap<String, GrayImg> = artwork
        .spot
        .iter()
        .map(|(k, v)| (k.clone(), resize_cov(v, w, h)))
        .collect();
    let mut rev: Option<GrayImg> = artwork.reverse.as_ref().map(|r| resize_cov(r, w, h));

    let seed = params.page.seed as i64;
    if rev.is_none() && !block && params.paper.show_through > 0.0 {
        if let Some(k_line) = line.get("K") {
            rev = Some(synthetic_reverse(k_line, seed));
        }
    }

    let dpi = artwork.dpi * scale;
    let ppmm = dpi / 25.4;
    let pr = &params.press;

    let mut timings_ms: HashMap<String, f64> = HashMap::new();
    let mut notes: Vec<String> = Vec::new();

    // Stage 1: paper ---------------------------------------------------------------------------
    let t0 = Instant::now();
    let (mut paper_lin, relief, tex) = crate::paper::render_paper(
        h,
        w,
        ppmm,
        &params.paper,
        seed,
        rev.as_ref(),
        block,
        true,
    )?;
    if params.paper.setoff > 0.0 && !block {
        if let Some(k_line) = line.get("K") {
            let so = setoff_map(k_line, params.paper.setoff, ppmm, seed);
            paper_lin
                .data
                .par_chunks_exact_mut(3)
                .zip(so.data.par_iter())
                .for_each(|(px, &s)| {
                    let m = 1.0 - s;
                    px[0] *= m;
                    px[1] *= m;
                    px[2] *= m;
                });
        }
    }
    timings_ms.insert("paper".to_string(), t0.elapsed().as_secs_f64() * 1000.0);

    // Custom multi-process print engine dispatch (leaves legacy 5-stage pipeline untouched) ----
    if params.has_custom_process() {
        let t_proc = Instant::now();
        let ctx = crate::processes::ProcessCtx {
            artwork,
            params: &params,
            dpi,
            ppmm,
            scale,
            seed,
            block,
        };
        let lin = crate::processes::render_process(paper_lin, &ctx, &mut notes);
        timings_ms.insert("process".to_string(), t_proc.elapsed().as_secs_f64() * 1000.0);

        let t0 = Instant::now();
        let out = scan_stage(
            lin,
            Some(&relief),
            &params.scan,
            ppmm,
            seed,
            block,
            true,
            tex.as_ref(),
            scale,
        );
        timings_ms.insert("scan".to_string(), t0.elapsed().as_secs_f64() * 1000.0);
        timings_ms.insert("total".to_string(), t_all.elapsed().as_secs_f64() * 1000.0);

        let info = RenderInfo {
            size_px: (w, h),
            scale,
            dpi,
            timings_ms,
            notes,
        };
        return Ok((out, info));
    }

    // Stage 2: photo ---------------------------------------------------------------------------
    let t0 = Instant::now();
    let (maps, _pmask) = crate::photo::render_photos(
        &artwork.photo,
        h,
        w,
        scale,
        ppmm,
        &params.photo,
        pr,
        seed,
        true,
    );
    timings_ms.insert("photo".to_string(), t0.elapsed().as_secs_f64() * 1000.0);

    // Stage 3: type ----------------------------------------------------------------------------
    let t0 = Instant::now();
    let mut layers = line;
    for (k, v) in spot {
        layers
            .entry(k)
            .and_modify(|existing| {
                existing
                    .data
                    .par_iter_mut()
                    .zip(v.data.par_iter())
                    .for_each(|(e, &sv)| {
                        if sv > *e {
                            *e = sv;
                        }
                    });
            })
            .or_insert(v);
    }

    let mut tcov: HashMap<String, GrayImg> = HashMap::new();
    let mut tdens: HashMap<String, GrayImg> = HashMap::new();
    let mut tints: HashMap<String, GrayImg> = HashMap::new();

    let mut layer_keys: Vec<String> = layers.keys().cloned().collect();
    layer_keys.sort();
    for ink in layer_keys {
        let c = &layers[&ink];
        let (solid, tint) = crate::typeink::split_tints(c, ppmm);
        let (cov_i, dens_i) = crate::typeink::ink_line(
            &solid,
            &params.r#type,
            pr.ink_spread_um,
            ppmm,
            seed,
            &ink,
            true,
        );
        tcov.insert(ink.clone(), cov_i);
        tdens.insert(ink.clone(), dens_i);
        if tint.any_nonzero() {
            let treated = crate::typeink::treat_tints(&tint, &params.r#type, ppmm, seed, &ink);
            tints.insert(ink, treated);
        }
    }
    timings_ms.insert("type".to_string(), t0.elapsed().as_secs_f64() * 1000.0);

    // Stage 4a: press screening ----------------------------------------------------------------
    let t0 = Instant::now();
    let mut scr: HashMap<String, GrayImg> = HashMap::new();
    let period = dpi / pr.lpi.max(1.0);
    let mut scr_inks: Vec<String> = maps.keys().chain(tints.keys()).cloned().collect();
    scr_inks.sort();
    scr_inks.dedup();

    for ink in &scr_inks {
        // When tints are absent, compensate_gain(m, g, 1.0) followed by dot_gain_curve(_, g)
        // is mathematically the identity for g >= 0, so skip both full-page passes.
        let c_cow: Cow<'_, GrayImg> = match (maps.get(ink), tints.get(ink)) {
            (Some(m), Some(t)) => {
                let cm = compensate_gain(m, pr.dot_gain, 1.0);
                let ct = compensate_gain(t, pr.dot_gain, pr.gain_compensation);
                let data: Vec<f32> = cm
                    .data
                    .par_iter()
                    .zip(ct.data.par_iter())
                    .map(|(&a, &b)| a.max(b))
                    .collect();
                Cow::Owned(dot_gain_curve(&GrayImg { w, h, data }, pr.dot_gain))
            }
            (Some(m), None) if pr.dot_gain >= 0.0 => Cow::Borrowed(m),
            (Some(m), None) => {
                let cm = compensate_gain(m, pr.dot_gain, 1.0);
                Cow::Owned(dot_gain_curve(&cm, pr.dot_gain))
            }
            (None, Some(t)) if pr.dot_gain >= 0.0 && (pr.gain_compensation - 1.0).abs() <= 1e-6 => {
                Cow::Borrowed(t)
            }
            (None, Some(t)) => {
                let ct = compensate_gain(t, pr.dot_gain, pr.gain_compensation);
                Cow::Owned(dot_gain_curve(&ct, pr.dot_gain))
            }
            (None, None) => continue,
        };
        let c = c_cow.as_ref();
        let angle_deg = pr.angles.get(ink).copied().unwrap_or(45.0);
        let gain_var = if maps.contains_key(ink) {
            pr.picture_gain_variation
        } else {
            0.0
        };
        let opts = ScreenOpts {
            period_px: period,
            angle_deg,
            shape: &pr.dot_shape,
            screening: &pr.screening,
            fm_dot_px: pr.fm_dot_um / 1000.0 * ppmm,
            seed,
            ink,
            offset: (0.0, 0.0),
            s: None,
            roughness_px: pr.dot_roughness_um / 1000.0 * ppmm,
            min_dot: pr.min_dot,
            plug: pr.shadow_plug,
            dot_noise: pr.dot_noise,
            grid_drift: pr.grid_drift,
            gain_variation: gain_var,
            alias: pr.scan_alias,
        };
        let mut sc = screen(c, &opts);
        if pr.dot_blur_um > 0.0 {
            let sbl = pr.dot_blur_um / 1000.0 * ppmm;
            if sbl > 0.2 {
                sc = gaussian_filter_gray(&sc, sbl, sbl, BorderMode::Reflect);
            }
        }
        scr.insert(ink.clone(), sc);
    }

    if period < crate::press::MIN_SCREEN_PERIOD_PX
        && pr.screening == "am"
        && !scr_inks.is_empty()
    {
        notes.push(format!(
            "screen period {period:.2} px at this scale: printed as continuous tone"
        ));
    } else if period < crate::press::FINE_SCREEN_PERIOD_PX
        && pr.screening == "am"
        && !scr_inks.is_empty()
    {
        notes.push(format!(
            "screen period {period:.2} px is below what a scan resolves: rendered finer and softened by the optics"
        ));
    }
    timings_ms.insert("screen".to_string(), t0.elapsed().as_secs_f64() * 1000.0);

    // Stage 4b: press inks on paper ------------------------------------------------------------
    let t0 = Instant::now();
    let mut cov: HashMap<String, GrayImg> = HashMap::new();
    let mut all_inks: Vec<String> = tcov.keys().chain(scr.keys()).cloned().collect();
    all_inks.sort();
    all_inks.dedup();
    for ink in all_inks {
        let merged = match (tcov.remove(&ink), scr.remove(&ink)) {
            (Some(a), Some(b)) => {
                let data: Vec<f32> = a
                    .data
                    .par_iter()
                    .zip(b.data.par_iter())
                    .map(|(&va, &vb)| 1.0 - (1.0 - va) * (1.0 - vb))
                    .collect();
                GrayImg { w, h, data }
            }
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => continue,
        };
        cov.insert(ink, merged);
    }
    let lin = apply_inks(
        paper_lin,
        &cov,
        pr,
        ppmm,
        seed,
        &tdens,
        &artwork.spot_colors,
        true,
    );
    timings_ms.insert("ink".to_string(), t0.elapsed().as_secs_f64() * 1000.0);

    // Stage 5: scan ----------------------------------------------------------------------------
    let t0 = Instant::now();
    let out = scan_stage(
        lin,
        Some(&relief),
        &params.scan,
        ppmm,
        seed,
        block,
        true,
        tex.as_ref(),
        scale,
    );
    timings_ms.insert("scan".to_string(), t0.elapsed().as_secs_f64() * 1000.0);
    timings_ms.insert("total".to_string(), t_all.elapsed().as_secs_f64() * 1000.0);

    let info = RenderInfo {
        size_px: (w, h),
        scale,
        dpi,
        timings_ms,
        notes,
    };
    Ok((out, info))
}

/// Render a full page (with page furniture: edges, gutter, creases, lighting, skew).
pub fn render_page(
    artwork: &PageArtwork,
    params: &PressParams,
    scale: f32,
) -> Result<(RgbImg, RenderInfo)> {
    render(artwork, params, scale, false)
}

/// Render an isolated block (no page edges, gutter, creases, skew, or page-wide lighting).
pub fn render_block(
    artwork: &PageArtwork,
    params: &PressParams,
    scale: f32,
) -> Result<(RgbImg, RenderInfo)> {
    render(artwork, params, scale, true)
}

/// Fast preview render scaled so the longest side is at most `max_px`.
pub fn preview(
    artwork: &PageArtwork,
    params: &PressParams,
    max_px: usize,
) -> Result<(RgbImg, RenderInfo)> {
    let long_side = artwork.size_px.0.max(artwork.size_px.1).max(1) as f32;
    let scale = (max_px as f32 / long_side).min(1.0);
    render(artwork, params, scale, false)
}

fn crop_gray(img: &GrayImg, x0: usize, y0: usize, w: usize, h: usize) -> GrayImg {
    let mut data = vec![0.0f32; w * h];
    let x1 = (x0 + w).min(img.w);
    let y1 = (y0 + h).min(img.h);
    if x0 < x1 && y0 < y1 {
        let copy_w = x1 - x0;
        for y in y0..y1 {
            let dst = (y - y0) * w;
            let src = y * img.w + x0;
            data[dst..dst + copy_w].copy_from_slice(&img.data[src..src + copy_w]);
        }
    }
    GrayImg { w, h, data }
}

fn crop_rgb(img: &RgbImg, x0: usize, y0: usize, w: usize, h: usize) -> RgbImg {
    let mut data = vec![0.0f32; w * h * 3];
    let x1 = (x0 + w).min(img.w);
    let y1 = (y0 + h).min(img.h);
    if x0 < x1 && y0 < y1 {
        let copy_floats = (x1 - x0) * 3;
        for y in y0..y1 {
            let dst = (y - y0) * w * 3;
            let src = (y * img.w + x0) * 3;
            data[dst..dst + copy_floats].copy_from_slice(&img.data[src..src + copy_floats]);
        }
    }
    RgbImg { w, h, data }
}

/// Crop `PageArtwork` to `box_px = [x, y, w, h]`.
pub fn crop_artwork(art: &PageArtwork, box_px: [f32; 4]) -> PageArtwork {
    let x = box_px[0].round().max(0.0) as usize;
    let y = box_px[1].round().max(0.0) as usize;
    let w = (box_px[2].round() as usize).max(1);
    let h = (box_px[3].round() as usize).max(1);

    let line = art
        .line
        .iter()
        .map(|(k, v)| (k.clone(), crop_gray(v, x, y, w, h)))
        .collect();
    let spot = art
        .spot
        .iter()
        .map(|(k, v)| (k.clone(), crop_gray(v, x, y, w, h)))
        .collect();
    let reverse = art.reverse.as_ref().map(|r| crop_gray(r, x, y, w, h));
    let source_rgb = art.source_rgb.as_ref().map(|s| crop_rgb(s, x, y, w, h));

    let xf = x as f32;
    let yf = y as f32;
    let wf = w as f32;
    let hf = h as f32;

    let mut photo = Vec::new();
    for p in &art.photo {
        let [px, py, pw, ph] = p.box_px;
        let ix0 = px.max(xf);
        let iy0 = py.max(yf);
        let ix1 = (px + pw).min(xf + wf);
        let iy1 = (py + ph).min(yf + hf);
        if ix1 <= ix0 || iy1 <= iy0 || pw <= 0.0 || ph <= 0.0 {
            continue;
        }
        let sx = p.image.w as f32 / pw;
        let sy = p.image.h as f32 / ph;
        let cx0 = (((ix0 - px) * sx).floor().max(0.0) as usize).min(p.image.w);
        let cy0 = (((iy0 - py) * sy).floor().max(0.0) as usize).min(p.image.h);
        let cx1 = (((ix1 - px) * sx).ceil().max(0.0) as usize).min(p.image.w);
        let cy1 = (((iy1 - py) * sy).ceil().max(0.0) as usize).min(p.image.h);
        if cx1 <= cx0 || cy1 <= cy0 {
            continue;
        }
        let sub_img = crop_rgb(&p.image, cx0, cy0, cx1 - cx0, cy1 - cy0);
        let sub_alpha = p.alpha.as_ref().map(|a| {
            let asx = a.w as f32 / pw;
            let asy = a.h as f32 / ph;
            let ax0 = (((ix0 - px) * asx).floor().max(0.0) as usize).min(a.w);
            let ay0 = (((iy0 - py) * asy).floor().max(0.0) as usize).min(a.h);
            let ax1 = (((ix1 - px) * asx).ceil().max(0.0) as usize).min(a.w);
            let ay1 = (((iy1 - py) * asy).ceil().max(0.0) as usize).min(a.h);
            crop_gray(a, ax0, ay0, (ax1 - ax0).max(1), (ay1 - ay0).max(1))
        });
        photo.push(PhotoItem {
            image: sub_img,
            box_px: [ix0 - xf, iy0 - yf, ix1 - ix0, iy1 - iy0],
            ink: p.ink.clone(),
            alpha: sub_alpha,
        });
    }

    PageArtwork {
        size_px: (w, h),
        dpi: art.dpi,
        line,
        photo,
        spot,
        spot_colors: art.spot_colors.clone(),
        reverse,
        source_rgb,
        name: art.name.clone(),
    }
}

// ============================================================================
// Benchmark layer directory loader
// ============================================================================

#[derive(Deserialize)]
struct ManifestPhoto {
    file: String,
    #[serde(default)]
    alpha: Option<String>,
    #[serde(rename = "box")]
    box_px: [f32; 4],
    #[serde(default)]
    ink: Option<String>,
}

#[derive(Deserialize)]
struct LayersManifest {
    #[serde(default)]
    case: String,
    size_px: [usize; 2],
    dpi: f32,
    preset: String,
    block: bool,
    seed: i64,
    #[serde(default)]
    line: HashMap<String, String>,
    #[serde(default)]
    spot: HashMap<String, String>,
    #[serde(default)]
    spot_colors: HashMap<String, [f32; 3]>,
    #[serde(default)]
    reverse: Option<String>,
    #[serde(default)]
    photos: Vec<ManifestPhoto>,
}

/// Load exported `PageArtwork` layers from a directory
/// (containing `manifest.json`, `.f32` coverage planes, and photo PNGs).
/// Returns `(artwork, preset, block, seed)`.
pub fn load_layers_dir(dir: &Path) -> Result<(PageArtwork, String, bool, i64)> {
    let manifest_path = dir.join("manifest.json");
    let raw = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("reading layers manifest '{}'", manifest_path.display()))?;
    let m: LayersManifest = serde_json::from_str(&raw)
        .with_context(|| format!("parsing layers manifest '{}'", manifest_path.display()))?;

    let w = m.size_px[0];
    let h = m.size_px[1];

    let mut line = HashMap::with_capacity(m.line.len());
    for (ink, fname) in &m.line {
        let img = load_f32_gray(&dir.join(fname), w, h)
            .with_context(|| format!("loading line layer '{ink}' from '{fname}'"))?;
        line.insert(ink.clone(), img);
    }

    let mut spot = HashMap::with_capacity(m.spot.len());
    for (ink, fname) in &m.spot {
        let img = load_f32_gray(&dir.join(fname), w, h)
            .with_context(|| format!("loading spot layer '{ink}' from '{fname}'"))?;
        spot.insert(ink.clone(), img);
    }

    let reverse = match &m.reverse {
        Some(fname) => Some(
            load_f32_gray(&dir.join(fname), w, h)
                .with_context(|| format!("loading reverse layer from '{fname}'"))?,
        ),
        None => None,
    };

    let mut photo = Vec::with_capacity(m.photos.len());
    for pm in &m.photos {
        let (image, png_alpha) = load_rgba_image(&dir.join(&pm.file))
            .with_context(|| format!("loading photo '{}'", pm.file))?;
        let alpha = if let Some(ref af) = pm.alpha {
            Some(
                load_f32_gray(&dir.join(af), image.w, image.h)
                    .with_context(|| format!("loading photo alpha '{af}'"))?,
            )
        } else if png_alpha.data.iter().any(|&a| a < 1.0 - 1e-6) {
            Some(png_alpha)
        } else {
            None
        };
        photo.push(PhotoItem {
            image,
            box_px: pm.box_px,
            ink: pm.ink.clone(),
            alpha,
        });
    }

    let artwork = PageArtwork {
        size_px: (w, h),
        dpi: m.dpi,
        line,
        photo,
        spot,
        spot_colors: m.spot_colors,
        reverse,
        source_rgb: None,
        name: m.case,
    };

    Ok((artwork, m.preset, m.block, m.seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_page_variant_noop_when_spreads_zero() {
        let prm = PressParams::default();
        let out = page_variant(&prm);
        assert_eq!(out.paper.color, prm.paper.color);
        assert_eq!(out.scan.white_balance, prm.scan.white_balance);
    }

    #[test]
    fn test_page_variant_deterministic_with_spreads() {
        let mut prm = PressParams::default();
        prm.page.seed = 42;
        prm.paper.age_variation = 0.5;
        prm.scan.exposure_jitter = 0.05;
        prm.scan.wb_warm = 0.1;
        let a = page_variant(&prm);
        let b = page_variant(&prm);
        assert_eq!(a.paper.toning, b.paper.toning);
        assert_eq!(a.scan.white_level, b.scan.white_level);
        assert_eq!(a.scan.white_balance, b.scan.white_balance);
    }

    #[test]
    fn test_page_variant_numpy_pcg64_stock_selection() {
        let mut prm = PressParams::default();
        prm.page.seed = 0;
        prm.paper.color = [0.95, 0.94, 0.90];
        prm.paper.stock_spread = 0.5;
        // Two distinct stocks: index 0 is warm, index 1 is cool.
        // NumpyPcg64::from_seed(1013).integers(2) == 0, uniform(0.6, 1.0) == 0.6315917886297024.
        prm.paper.stock_colors = vec![0.85, 0.78, 0.65, 0.70, 0.80, 0.95];
        let out = page_variant(&prm);
        // Should move toward stock 0 (warmer: R > G > B), NOT stock 1 (blue-dominant)
        assert!(out.paper.color[0] > out.paper.color[2] + 0.05);
        assert!(out.paper.color[0] < prm.paper.color[0]);
    }

    #[test]
    fn test_synthetic_reverse_and_setoff_dimensions() {
        let mut k = GrayImg::zeros(64, 48);
        for y in 10..20 {
            for x in 10..30 {
                k.set(x, y, 1.0);
            }
        }
        let rev = synthetic_reverse(&k, 7);
        assert_eq!((rev.w, rev.h), (64, 48));
        assert!((rev.mean() - k.mean()).abs() < 1e-6);

        let so = setoff_map(&k, 0.2, 11.0, 7);
        assert_eq!((so.w, so.h), (64, 48));
        assert!(so.min() >= 0.0 && so.max() <= 0.3);
    }

    #[test]
    fn test_render_end_to_end_timings() {
        let mut art = PageArtwork::blank(64, 48, 300.0);
        let mut k = GrayImg::zeros(64, 48);
        for y in 10..38 {
            for x in 10..54 {
                k.set(x, y, 0.8);
            }
        }
        art.line.insert("K".to_string(), k);

        let prm = PressParams::default();
        let (img, info) = render_block(&art, &prm, 1.0).expect("render_block failed");
        assert_eq!((img.w, img.h), (64, 48));
        assert_eq!(info.size_px, (64, 48));
        for key in ["paper", "photo", "type", "screen", "ink", "scan", "total"] {
            assert!(
                info.timings_ms.contains_key(key),
                "missing timing key '{key}'"
            );
        }

        let (prev_img, prev_info) = preview(&art, &prm, 32).expect("preview failed");
        assert_eq!((prev_img.w, prev_img.h), (32, 24));
        assert_eq!(prev_info.size_px, (32, 24));

        let cropped = crop_artwork(&art, [8.0, 8.0, 32.0, 24.0]);
        assert_eq!(cropped.size_px, (32, 24));
    }

    #[test]
    fn test_load_layers_dir_if_present() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dir = manifest_dir
            .join("..")
            .join("benchmarks")
            .join("layers")
            .join("lost_cat_page");
        if dir.join("manifest.json").is_file() {
            let (art, preset, block, seed) = load_layers_dir(&dir).expect("load_layers_dir failed");
            assert_eq!(art.size_px, (2300, 2997));
            assert_eq!(preset, "science-mechanics-1960-backpage");
            assert!(!block);
            assert_eq!(seed, 0);
            assert!(art.line.contains_key("K"));
            assert_eq!(art.photo.len(), 1);
            assert!(art.photo[0].alpha.is_some());
        }
    }
}
