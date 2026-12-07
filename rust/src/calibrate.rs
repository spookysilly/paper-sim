//! Realism scorer and reference statistics loader for comparing rendered prints against scanned exemplars.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::img::{
    binary_dilation_rect, component_bboxes, connected_components, delta_e2000,
    distance_transform_edt, max_filter_gray, median_f32_mut, percentile_mut, percentiles_pair_mut,
    quantile_f64, rgb_to_lab, uniform_filter_gray, GrayImg, RgbImg,
};
use crate::model::{refstats_paths, PressParams};
use crate::np_rng::NumpyPcg64;
use crate::paper::{measure_bands, measure_inclusions};
use crate::profile::{
    analyse_for_score, edge_width_candidates, edge_widths_from_candidates, radial_spectrum,
    subsample_edge_candidates, tiles_to_mask, PaperModel, SOLID, TYPE,
};

pub const LOW_RES_DPI: f64 = 150.0;
pub const SHARE_FULL: f64 = 0.8;
pub const PAPER_BAND_MM: [f32; 7] = [0.0425, 0.085, 0.17, 0.34, 0.68, 1.36, 2.72];

const LOW_RES_SKIP: &[&str] = &[
    "edge_width",
    "type_tone",
    "type_spectrum",
    "lighting",
    "paper_mottle",
    "screen_period",
    "screen_angle",
    "edge_ragged",
    "stroke_texture",
    "edge_spread",
    "picture_tone",
    "paper_bands",
    "type_core",
    "glyph_scatter",
    "stroke_width",
    "type_breaks",
    "paper_specks",
    "impression_levels",
];

const PRINT_DETAIL: &[&str] = &[
    "type_core",
    "glyph_scatter",
    "stroke_width",
    "type_breaks",
    "paper_specks",
    "impression_levels",
];

fn metrics_spec() -> [(&'static str, f64, f64); 22] {
    [
        ("paper_color", 3.0, 2.0),
        ("paper_grain", 1.6_f64.ln(), 1.0),
        ("paper_spectrum", 0.25, 1.0),
        ("noise", 1.5_f64.ln(), 1.0),
        ("black_point", 6.0, 1.5),
        ("type_tone", 0.05, 1.0),
        ("edge_width", 1.3_f64.ln(), 2.0),
        ("type_spectrum", 0.3, 1.0),
        ("screen_period", 0.15, 2.0),
        ("screen_angle", 5.0, 1.0),
        ("tone_range", 0.15, 0.5),
        ("chroma", 10.0, 1.0),
        ("lighting", 0.08, 0.5),
        ("paper_mottle", 1.6_f64.ln(), 1.0),
        ("picture_tone", 0.08, 0.5),
        ("edge_spread", 1.4_f64.ln(), 1.0),
        ("paper_bands", 1.35_f64.ln(), 2.0),
        ("type_core", 0.05, 2.0),
        ("glyph_scatter", 1.5_f64.ln(), 1.0),
        ("stroke_width", 1.2_f64.ln(), 1.0),
        ("paper_specks", 2.0_f64.ln(), 1.0),
        ("impression_levels", 1.5_f64.ln(), 1.5),
    ]
}

// ============================================================================
// Public Report & RefStats JSON Schema
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RealismReport {
    pub score: f64,
    pub score_raw: f64,
    pub weight_share: f64,
    pub partial: bool,
    pub n_refs: usize,
    pub metrics: BTreeMap<String, Option<f64>>,
    pub subscores: BTreeMap<String, f64>,
    pub warnings: Vec<String>,
    pub scored: Vec<String>,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct RefSource {
    file: Option<String>,
    url: Option<String>,
    path: Option<String>,
    sha256: Option<String>,
    scale: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct RefStatsFile {
    source: Option<RefSource>,
    #[allow(dead_code)]
    size_px: Option<Vec<usize>>,
    dpi: Option<f64>,
    color_mode: Option<String>,
    stats: PageStats,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct TypeSpectrumStats {
    freq: Vec<f64>,
    power: Vec<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct ScreenStats {
    resolved: bool,
    period: Option<f64>,
    angles: Option<BTreeMap<String, Option<f64>>>,
    confidence: Option<f64>,
    #[allow(dead_code)]
    strength: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct PaperBandsStats {
    #[allow(dead_code)]
    sigma_mm: Vec<f64>,
    std: Vec<Option<f64>>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct PaperInclusionsStats {
    #[allow(dead_code)]
    area_cm2: Option<f64>,
    #[allow(dead_code)]
    noise: Option<f64>,
    dark_per_cm2: Option<f64>,
    light_per_cm2: Option<f64>,
    #[allow(dead_code)]
    dark_contrast: Option<f64>,
    #[allow(dead_code)]
    dark_size_mm: Option<f64>,
    #[allow(dead_code)]
    long_per_cm2: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct ImpressionLevels {
    line: Option<f64>,
    word: Option<f64>,
    letter: Option<f64>,
    line_jump: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct TypeImpressionStats {
    core: Option<f64>,
    glyph_scatter: Option<f64>,
    stroke_w_mm: Option<f64>,
    #[allow(dead_code)]
    stroke_w_spread: Option<f64>,
    #[allow(dead_code)]
    breaks_per_mm: Option<f64>,
    #[allow(dead_code)]
    thr: Option<f64>,
    #[allow(dead_code)]
    n_glyphs: Option<usize>,
    levels: Option<ImpressionLevels>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct PageStats {
    paper_lab: Option<[f64; 3]>,
    paper_grain: Option<f64>,
    paper_spectrum: Option<Vec<f64>>,
    noise: Option<f64>,
    black_lab: Option<[f64; 3]>,
    type_tone: Option<Vec<f64>>,
    edge_width: Option<f64>,
    #[allow(dead_code)]
    edge_width_q: Option<[f64; 3]>,
    edge_spread: Option<f64>,
    type_spectrum: Option<TypeSpectrumStats>,
    screen: Option<ScreenStats>,
    tone_range: Option<[f64; 2]>,
    chroma: Option<Vec<f64>>,
    lighting: Option<f64>,
    paper_mottle: Option<f64>,
    tile_counts: Option<BTreeMap<String, usize>>,
    picture_frac: Option<f64>,
    picture_tone: Option<Vec<f64>>,
    paper_bands: Option<PaperBandsStats>,
    paper_inclusions: Option<PaperInclusionsStats>,
    type_impression: Option<TypeImpressionStats>,
}

// ============================================================================
// Page Statistics Measurement
// ============================================================================

fn quantiles_25_f32(vals: &mut Vec<f32>) -> Option<Vec<f64>> {
    if vals.len() < 30 {
        return None;
    }
    vals.retain(|v| !v.is_nan());
    if vals.len() < 30 {
        return None;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let mut out = Vec::with_capacity(25);
    for i in 0..25 {
        let q = 0.02 + 0.04 * i as f64;
        let pos = q * (n - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        out.push((vals[lo] as f64) * (1.0 - frac) + (vals[hi] as f64) * frac);
    }
    Some(out)
}

fn quantiles_25_f64(vals: &mut Vec<f64>) -> Option<Vec<f64>> {
    if vals.len() < 30 {
        return None;
    }
    vals.retain(|v| !v.is_nan());
    if vals.len() < 30 {
        return None;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let mut out = Vec::with_capacity(25);
    for i in 0..25 {
        let q = 0.02 + 0.04 * i as f64;
        let pos = q * (n - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        out.push(vals[lo] * (1.0 - frac) + vals[hi] * frac);
    }
    Some(out)
}

/// Sample up to `max_n` masked `f32` values using exact NumPy `rng.permutation(len)[:max_n]`,
/// advancing `rng` identically even when `len <= max_n`.
fn sample_masked_f32_np(
    data: &[f32],
    mask: &[bool],
    cnt: usize,
    max_n: usize,
    rng: &mut NumpyPcg64,
) -> Vec<f32> {
    let mut vals = Vec::with_capacity(cnt);
    for (&v, &m) in data.iter().zip(mask.iter()) {
        if m {
            vals.push(v);
        }
    }
    let n = vals.len();
    if n > max_n {
        for i in (1..n).rev() {
            let j = rng.random_interval(i as u64) as usize;
            vals.swap(i, j);
        }
        vals.truncate(max_n);
    } else {
        for i in (1..n).rev() {
            let _ = rng.random_interval(i as u64);
        }
    }
    vals
}

fn measure_page_stats(img: &RgbImg, dpi: Option<f32>) -> (PageStats, f64) {
    let (prof, owned_work_rgb) = analyse_for_score(img, dpi);
    let pm = &prof.pm;
    let rgb: &RgbImg = owned_work_rgb.as_ref().unwrap_or(img);
    let lrel = &prof.lrel;
    let lab = &prof.lab;
    let nty = prof.nty;
    let ntx = prof.ntx;
    let t = prof.t;
    let h = rgb.h;
    let w = rgb.w;

    // Build tile-level masks and picture_frac concurrently.
    let ((tm, ts_mask), (picm, picture_frac, ny, nx)) = rayon::join(
        || {
            rayon::join(
                || {
                    let type_tile_mask: Vec<bool> = lab.iter().map(|&c| c == TYPE).collect();
                    tiles_to_mask(&type_tile_mask, ntx, nty, t, w, h)
                },
                || {
                    let ts_tile_mask: Vec<bool> =
                        lab.iter().map(|&c| c == TYPE || c == SOLID).collect();
                    tiles_to_mask(&ts_tile_mask, ntx, nty, t, w, h)
                },
            )
        },
        || {
            let ny = h / t;
            let nx = w / t;
            let mut picm = vec![false; ny * nx];
            if ny > 0 && nx > 0 {
                let inv = 1.0f32 / (t * t) as f32;
                picm.par_chunks_exact_mut(nx)
                    .enumerate()
                    .for_each(|(by, row)| {
                        let y0 = by * t;
                        for (bx, slot) in row.iter_mut().enumerate() {
                            let x0 = bx * t;
                            let mut sm = 0.0f32;
                            let mut sl = 0u32;
                            for dy in 0..t {
                                let srow = &pm.d.data[(y0 + dy) * w + x0..(y0 + dy) * w + x0 + t];
                                for &v in srow {
                                    sm += v;
                                    if v < 0.12 {
                                        sl += 1;
                                    }
                                }
                            }
                            let md = sm * inv;
                            let lt = sl as f32 * inv;
                            *slot = md > 0.12 && md < 0.9 && lt < 0.45;
                        }
                    });
                let pic_cnt = picm.iter().filter(|&&b| b).count();
                (picm, pic_cnt as f64 / (ny * nx) as f64, ny, nx)
            } else {
                (picm, 0.0, ny, nx)
            }
        },
    );

    let pmask = tiles_to_mask(&picm, nx, ny, t, w, h);
    let ppmm = (prof.dpi / 25.4 / prof.work as f64) as f32;

    let (bare_clean, (type_zone, (tm_cnt, pmask_cnt))) = rayon::join(
        || {
            pm.bare
                .par_iter()
                .zip(pmask.par_iter())
                .map(|(&b, &p)| b && !p)
                .collect::<Vec<bool>>()
        },
        || {
            rayon::join(
                || {
                    tm.par_iter()
                        .zip(pmask.par_iter())
                        .map(|(&a, &p)| a && !p)
                        .collect::<Vec<bool>>()
                },
                || {
                    rayon::join(
                        || tm.par_iter().filter(|&&b| b).count(),
                        || pmask.par_iter().filter(|&&b| b).count(),
                    )
                },
            )
        },
    );

    // Run independent downstream branches concurrently via nested rayon::join:
    //   Branch A: paper_bands + paper_inclusions
    //   Branch B: paper_cells (192 cells in parallel)
    //   Branch C: type_impression (internally parallelized)
    //   Branch D: Python-ordered RNG chain (type_tone -> edge_widths -> type_spectrum -> chroma -> picture_tone)
    let (((band_stds, paper_inclusions_raw), (lighting, paper_mottle)), (type_imp, rng_out)) =
        rayon::join(
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || {
                                let rel_minus_1 = GrayImg::from_vec(
                                    w,
                                    h,
                                    lrel.data.par_iter().map(|&v| v - 1.0).collect(),
                                );
                                let sigmas_px: Vec<f32> =
                                    PAPER_BAND_MM.iter().map(|&s| s * ppmm).collect();
                                measure_bands(&rel_minus_1, &bare_clean, &sigmas_px, 400)
                            },
                            || measure_inclusions(lrel, &bare_clean, ppmm),
                        )
                    },
                    || paper_cells(pm, rgb, 16, 12),
                )
            },
            || {
                rayon::join(
                    || type_impression(lrel, &type_zone, ppmm),
                    || {
                        // Overlap type_tone sampling (RNG step 1) with edge_widths NMS (no RNG yet).
                        let ((mut tt_vals, mut rng), mut edge_cands) = rayon::join(
                            || {
                                let mut rng = NumpyPcg64::from_seed(0);
                                let vals = if tm_cnt > 2000 {
                                    Some(sample_masked_f32_np(
                                        &lrel.data, &tm, tm_cnt, 200_000, &mut rng,
                                    ))
                                } else {
                                    None
                                };
                                (vals, rng)
                            },
                            || edge_width_candidates(lrel, &ts_mask, Some(prof.paper_relative_ink)),
                        );

                        // RNG step 2: edge_widths subsampling (choice_no_replace)
                        if let Some(cands) = edge_cands.as_mut() {
                            subsample_edge_candidates(cands, 2500, &mut rng);
                        }

                        // RNG step 3: type_spectrum tile selection (permutation)
                        let mut type_coords: Vec<(usize, usize)> = Vec::new();
                        for ty in 0..nty {
                            for tx in 0..ntx {
                                if lab[ty * ntx + tx] == TYPE {
                                    type_coords.push((ty, tx));
                                }
                            }
                        }
                        let sel_type_coords: Option<Vec<(usize, usize)>> = if type_coords.len() >= 8
                        {
                            let order = rng.permutation(type_coords.len());
                            let n_sel = type_coords.len().min(150);
                            Some(
                                order[..n_sel]
                                    .iter()
                                    .map(|&idx| type_coords[idx])
                                    .collect(),
                            )
                        } else {
                            None
                        };

                        // RNG step 4: chroma (colour pages only)
                        let chroma_idx: Option<Vec<u32>> = if prof.color_mode != "bw" {
                            let mut ink_idx: Vec<u32> = pm
                                .d
                                .data
                                .iter()
                                .enumerate()
                                .filter_map(|(i, &v)| if v > 0.2 { Some(i as u32) } else { None })
                                .collect();
                            let n = ink_idx.len();
                            if n > 80_000 {
                                for i in (1..n).rev() {
                                    let j = rng.random_interval(i as u64) as usize;
                                    ink_idx.swap(i, j);
                                }
                                ink_idx.truncate(80_000);
                            } else {
                                for i in (1..n).rev() {
                                    let _ = rng.random_interval(i as u64);
                                }
                            }
                            Some(ink_idx)
                        } else {
                            None
                        };

                        // RNG step 5: picture_tone
                        let mut pt_vals: Option<Vec<f32>> = if pmask_cnt > 5000 {
                            Some(sample_masked_f32_np(
                                &lrel.data, &pmask, pmask_cnt, 200_000, &mut rng,
                            ))
                        } else {
                            None
                        };

                        // Finish all 5 compute steps concurrently!
                        let ((type_tone, edge_res), (type_spectrum, (chroma, picture_tone))) =
                            rayon::join(
                                || {
                                    rayon::join(
                                        || tt_vals.as_mut().and_then(quantiles_25_f32),
                                        || {
                                            let Some(cands) = edge_cands.as_ref() else {
                                                return (None, None, None);
                                            };
                                            let mut ew =
                                                edge_widths_from_candidates(lrel, cands, 6.0);
                                            if ew.len() >= 20 {
                                                let (q10_f, q90_f) =
                                                    percentiles_pair_mut(&mut ew, 10.0, 90.0);
                                                let q50 = median_f32_mut(&mut ew) as f64;
                                                let q10 = q10_f as f64;
                                                let q90 = q90_f as f64;
                                                (
                                                    Some(q50),
                                                    Some([q10, q50, q90]),
                                                    Some((q90 - q10) / q50.max(0.1)),
                                                )
                                            } else {
                                                (None, None, None)
                                            }
                                        },
                                    )
                                },
                                || {
                                    rayon::join(
                                        || {
                                            let coords = sel_type_coords?;
                                            let tiles: Vec<GrayImg> = coords
                                                .iter()
                                                .map(|&(ty, tx)| {
                                                    let y0 = ty * t;
                                                    let x0 = tx * t;
                                                    let mut data = vec![0.0f32; t * t];
                                                    for dy in 0..t {
                                                        data[dy * t..(dy + 1) * t].copy_from_slice(
                                                            &lrel.data[(y0 + dy) * w + x0
                                                                ..(y0 + dy) * w + x0 + t],
                                                        );
                                                    }
                                                    GrayImg::from_vec(t, t, data)
                                                })
                                                .collect();
                                            let (freq, mut power) = radial_spectrum(&tiles, 10);
                                            let band_sum: f64 = freq
                                                .iter()
                                                .zip(power.iter())
                                                .filter_map(|(&f, &p)| {
                                                    if f > 0.04 && p.is_finite() {
                                                        Some(p)
                                                    } else {
                                                        None
                                                    }
                                                })
                                                .sum();
                                            let denom = band_sum + 1e-12;
                                            for p in &mut power {
                                                *p = if p.is_finite() { *p / denom } else { 0.0 };
                                            }
                                            Some(TypeSpectrumStats { freq, power })
                                        },
                                        || {
                                            rayon::join(
                                                || {
                                                    let ink_idx = chroma_idx?;
                                                    let mut chromas: Vec<f64> = ink_idx
                                                        .par_iter()
                                                        .map(|&idx| {
                                                            let p = (idx as usize) * 3;
                                                            let labv = rgb_to_lab([
                                                                rgb.data[p] as f64,
                                                                rgb.data[p + 1] as f64,
                                                                rgb.data[p + 2] as f64,
                                                            ]);
                                                            labv[1].hypot(labv[2])
                                                        })
                                                        .collect();
                                                    quantiles_25_f64(&mut chromas)
                                                },
                                                || pt_vals.as_mut().and_then(quantiles_25_f32),
                                            )
                                        },
                                    )
                                },
                            );

                        (type_tone, edge_res, type_spectrum, chroma, picture_tone)
                    },
                )
            },
        );

    let (type_tone, (edge_width, edge_width_q, edge_spread), type_spectrum, chroma, picture_tone) =
        rng_out;

    let angles_map: BTreeMap<String, Option<f64>> = prof
        .halftone
        .angles
        .iter()
        .map(|(k, &v)| (k.clone(), Some(v)))
        .collect();

    let paper_inclusions = paper_inclusions_raw.map(|inc| PaperInclusionsStats {
        area_cm2: Some(inc.area_cm2),
        noise: Some(inc.noise),
        dark_per_cm2: Some(inc.dark_per_cm2),
        light_per_cm2: Some(inc.light_per_cm2),
        dark_contrast: inc.dark_contrast,
        dark_size_mm: inc.dark_size_mm,
        long_per_cm2: inc.long_per_cm2,
    });

    let st = PageStats {
        paper_lab: Some(rgb_to_lab([
            prof.paper.color_rgb[0] as f64,
            prof.paper.color_rgb[1] as f64,
            prof.paper.color_rgb[2] as f64,
        ])),
        paper_grain: Some(prof.paper.grain_std),
        paper_spectrum: prof.noise.spectrum.as_ref().map(|s| s.power.clone()),
        noise: Some(prof.noise.std),
        black_lab: Some(rgb_to_lab([
            prof.black_point[0] as f64,
            prof.black_point[1] as f64,
            prof.black_point[2] as f64,
        ])),
        type_tone,
        edge_width,
        edge_width_q,
        edge_spread,
        type_spectrum,
        screen: Some(ScreenStats {
            resolved: prof.halftone.resolved,
            period: prof.halftone.period,
            angles: Some(angles_map),
            confidence: Some(prof.halftone.confidence),
            strength: prof.halftone.strength,
        }),
        tone_range: prof.halftone.tone_range,
        chroma,
        lighting,
        paper_mottle,
        tile_counts: Some(prof.tile_counts.clone()),
        picture_frac: Some(picture_frac),
        picture_tone,
        paper_bands: Some(PaperBandsStats {
            sigma_mm: PAPER_BAND_MM.iter().map(|&s| s as f64).collect(),
            std: band_stds,
        }),
        paper_inclusions,
        type_impression: type_imp,
    };

    (st, prof.dpi)
}

/// 16x12 bare-paper grid quadratic fit for lighting falloff and mid-frequency mottle.
fn paper_cells(pm: &PaperModel, rgb: &RgbImg, ny: usize, nx: usize) -> (Option<f64>, Option<f64>) {
    let h = rgb.h;
    let w = rgb.w;
    let ys: Vec<usize> = (0..=ny)
        .map(|i| ((i as f64) * (h as f64) / (ny as f64)) as usize)
        .collect();
    let xs: Vec<usize> = (0..=nx)
        .map(|j| ((j as f64) * (w as f64) / (nx as f64)) as usize)
        .collect();
    let plab = rgb_to_lab([
        pm.paper_rgb[0] as f64,
        pm.paper_rgb[1] as f64,
        pm.paper_rgb[2] as f64,
    ]);

    let cells: Vec<(f64, f64, f64)> = (0..(ny * nx))
        .into_par_iter()
        .filter_map(|cell_idx| {
            let i = cell_idx / nx;
            let j = cell_idx % nx;
            let y0 = ys[i];
            let y1 = ys[i + 1];
            let x0 = xs[j];
            let x1 = xs[j + 1];
            if y1 <= y0 || x1 <= x0 {
                return None;
            }
            let cell_area = (y1 - y0) * (x1 - x0);
            let mut bare_cnt = 0usize;
            for y in y0..y1 {
                let row = y * w;
                for &b in &pm.bare[row + x0..row + x1] {
                    bare_cnt += usize::from(b);
                }
            }
            if (bare_cnt as f64) / (cell_area as f64) <= 0.4 {
                return None;
            }
            let mut br = Vec::with_capacity(bare_cnt);
            let mut bg = Vec::with_capacity(bare_cnt);
            let mut bb = Vec::with_capacity(bare_cnt);
            let mut by = Vec::with_capacity(bare_cnt);
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    let idx = row + x;
                    if pm.bare[idx] {
                        let p = idx * 3;
                        br.push(rgb.data[p]);
                        bg.push(rgb.data[p + 1]);
                        bb.push(rgb.data[p + 2]);
                        by.push(pm.y_lum.data[idx]);
                    }
                }
            }
            let col = [
                median_f32_mut(&mut br) as f64,
                median_f32_mut(&mut bg) as f64,
                median_f32_mut(&mut bb) as f64,
            ];
            let lab = rgb_to_lab(col);
            if (lab[1] - plab[1]).hypot(lab[2] - plab[2]) > 8.0 || (lab[0] - plab[0]).abs() > 20.0
            {
                return None;
            }
            Some((
                median_f32_mut(&mut by) as f64,
                (i as f64 + 0.5) / ny as f64 - 0.5,
                (j as f64 + 0.5) / nx as f64 - 0.5,
            ))
        })
        .collect();

    if cells.len() < 12 {
        return (None, None);
    }

    let vals: Vec<f64> = cells.iter().map(|c| c.0).collect();
    let med = median_f64(&vals);
    if med.abs() < 1e-12 {
        return (None, None);
    }
    let m = cells.len();
    let mut v = Vec::with_capacity(m);
    let mut rows = Vec::with_capacity(m);
    for &(val, cy, cx) in &cells {
        v.push(val / med);
        rows.push([1.0, cx, cy, cx * cx, cy * cy, cx * cy]);
    }

    // Normal equations: (A^T A) coef = A^T v
    let mut ata = [[0.0_f64; 6]; 6];
    let mut atv = [0.0_f64; 6];
    for k in 0..m {
        let r = &rows[k];
        let vk = v[k];
        for i in 0..6 {
            atv[i] += r[i] * vk;
            for j in 0..6 {
                ata[i][j] += r[i] * r[j];
            }
        }
    }
    let coef = solve_6x6(ata, atv);

    let mut fit_min = f64::INFINITY;
    let mut fit_max = f64::NEG_INFINITY;
    let mut res = Vec::with_capacity(m);
    for k in 0..m {
        let r = &rows[k];
        let mut f = 0.0_f64;
        for j in 0..6 {
            f += r[j] * coef[j];
        }
        fit_min = fit_min.min(f);
        fit_max = fit_max.max(f);
        res.push(v[k] - f);
    }

    (Some(fit_max - fit_min), Some(std_f64(&res)))
}

fn solve_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> [f64; 6] {
    for col in 0..6 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if max_val < 1e-14 {
            continue;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let piv = a[col][col];
        let piv_row = a[col];
        let piv_b = b[col];
        for row in (col + 1)..6 {
            let factor = a[row][col] / piv;
            a[row][col] = 0.0;
            for (dst, &src) in a[row][(col + 1)..6]
                .iter_mut()
                .zip(piv_row[(col + 1)..6].iter())
            {
                *dst -= factor * src;
            }
            b[row] -= factor * piv_b;
        }
    }

    let mut x = [0.0_f64; 6];
    for col in (0..6).rev() {
        let mut s = b[col];
        for j in (col + 1)..6 {
            s -= a[col][j] * x[j];
        }
        if a[col][col].abs() >= 1e-14 {
            x[col] = s / a[col][col];
        }
    }
    x
}

/// Measure ink darkness at stroke centres, glyph-to-glyph scatter, stroke width, breaks,
/// and hierarchical line/word/letter/line_jump impression variation.
fn type_impression(lrel: &GrayImg, zone: &[bool], ppmm: f32) -> Option<TypeImpressionStats> {
    let w = lrel.w;
    let h = lrel.h;
    let (z_cnt, y0, y1, x0, x1) = (0..h)
        .into_par_iter()
        .fold(
            || (0usize, h, 0usize, w, 0usize),
            |(mut cnt, mut my0, mut my1, mut mx0, mut mx1), y| {
                let row = &zone[y * w..(y + 1) * w];
                let mut row_any = false;
                for (x, &z) in row.iter().enumerate() {
                    if z {
                        cnt += 1;
                        row_any = true;
                        if x < mx0 {
                            mx0 = x;
                        }
                        if x + 1 > mx1 {
                            mx1 = x + 1;
                        }
                    }
                }
                if row_any {
                    if y < my0 {
                        my0 = y;
                    }
                    if y + 1 > my1 {
                        my1 = y + 1;
                    }
                }
                (cnt, my0, my1, mx0, mx1)
            },
        )
        .reduce(
            || (0usize, h, 0usize, w, 0usize),
            |(c1, ya1, yb1, xa1, xb1), (c2, ya2, yb2, xa2, xb2)| {
                (
                    c1 + c2,
                    ya1.min(ya2),
                    yb1.max(yb2),
                    xa1.min(xa2),
                    xb1.max(xb2),
                )
            },
        );
    if z_cnt < 20_000 || y1 <= y0 || x1 <= x0 {
        return None;
    }

    let cw = x1 - x0;
    let ch = y1 - y0;
    let mut l_crop = vec![0.0f32; cw * ch];
    let mut z_crop = vec![false; cw * ch];
    l_crop
        .par_chunks_exact_mut(cw)
        .zip(z_crop.par_chunks_exact_mut(cw))
        .enumerate()
        .for_each(|(dy, (l_dst, z_dst))| {
            let src_start = (y0 + dy) * w + x0;
            l_dst.copy_from_slice(&lrel.data[src_start..src_start + cw]);
            z_dst.copy_from_slice(&zone[src_start..src_start + cw]);
        });

    let mut z_vals = Vec::with_capacity(z_cnt);
    for (&lv, &zv) in l_crop.iter().zip(z_crop.iter()) {
        if zv {
            z_vals.push(lv);
        }
    }

    let ink_lo = percentile_mut(&mut z_vals, 2.0);
    drop(z_vals);
    let thr = (1.0 + ink_lo) * 0.5;
    let m: Vec<bool> = l_crop
        .par_iter()
        .zip(z_crop.par_iter())
        .map(|(&lv, &zv)| lv < thr && zv)
        .collect();

    let (lab, n_u32) = connected_components(&m, cw, ch, true);
    let n = n_u32 as usize;
    if n < 50 {
        return None;
    }

    // Run independent spatial stages concurrently:
    //  1. bboxes + area + size filter
    //  2. dense uniform_filter
    //  3. distance_transform_edt + 3x3 max_filter -> ridge
    let (((bboxes, area), dense), ridge) = rayon::join(
        || {
            rayon::join(
                || {
                    let bboxes = component_bboxes(&lab, cw, ch, n_u32);
                    let mut area = vec![0usize; n + 1];
                    for &c in &lab {
                        if c > 0 {
                            area[c as usize] += 1;
                        }
                    }
                    (bboxes, area)
                },
                || {
                    let dense_sz = ((1.5 * ppmm) as usize).max(5);
                    let m_f32 = GrayImg::from_vec(
                        cw,
                        ch,
                        m.par_iter().map(|&b| if b { 1.0 } else { 0.0 }).collect(),
                    );
                    uniform_filter_gray(&m_f32, dense_sz)
                },
            )
        },
        || {
            let dt = distance_transform_edt(&m, cw, ch);
            let dt_max = max_filter_gray(&dt, 3);
            m.par_iter()
                .zip(dt.data.par_iter())
                .zip(dt_max.data.par_iter())
                .map(|((&mv, &d), &dm)| mv && d >= dm - 1e-6 && d >= 0.99)
                .collect::<Vec<bool>>()
        },
    );

    let mut big = vec![false; n + 1];
    let max_dim = 4.0 * ppmm;
    for c in 1..=n {
        if let Some((bx0, by0, bx1, by1)) = bboxes[c] {
            let hh = (by1 - by0) as f32;
            let ww = (bx1 - bx0) as f32;
            if hh.max(ww) > max_dim {
                big[c] = true;
            }
        }
    }

    let mut dsum = vec![0.0_f64; n + 1];
    for (&c, &dv) in lab.iter().zip(dense.data.iter()) {
        if c > 0 {
            dsum[c as usize] += dv as f64;
        }
    }
    for c in 1..=n {
        if area[c] > 0 && (dsum[c] / area[c] as f64) > 0.42 {
            big[c] = true;
        }
    }

    let mut keep = vec![false; n + 1];
    for c in 1..=n {
        keep[c] = !big[c];
    }

    // Collect ridge pixels into a flat Vec<(u32, f32)> and group by component with a flat counting array.
    let mut cnt = vec![0usize; n + 1];
    let mut ridge_pairs: Vec<(u32, f32)> = Vec::new();
    for (i, &is_r) in ridge.iter().enumerate() {
        if is_r {
            let c = lab[i] as usize;
            if c > 0 && keep[c] {
                cnt[c] += 1;
                ridge_pairs.push((c as u32, l_crop[i]));
            }
        }
    }
    if ridge_pairs.len() < 500 {
        return None;
    }

    let mut core_all: Vec<f32> = ridge_pairs.iter().map(|&(_, lv)| lv).collect();
    let core = median_f32_mut(&mut core_all) as f64;
    drop(core_all);

    // Flat counting-sort grouping for components with cnt[c] >= 6 (zero per-glyph Vec allocations).
    let mut offsets = vec![0usize; n + 1];
    let mut total_ge6 = 0usize;
    for c in 1..=n {
        offsets[c] = total_ge6;
        if cnt[c] >= 6 {
            total_ge6 += cnt[c];
        }
    }
    let mut cursor = offsets.clone();
    let mut grouped = vec![0.0f32; total_ge6];
    for &(c, lv) in &ridge_pairs {
        let cu = c as usize;
        if cnt[cu] >= 6 {
            grouped[cursor[cu]] = lv;
            cursor[cu] += 1;
        }
    }
    drop(ridge_pairs);

    // Run per-glyph scatter + stroke-width mass concurrently with impression_levels.
    let ((mut scatter, mut wmm, mut wspread, mut breaks, n_glyphs), levels) = rayon::join(
        || {
            // Per-glyph core darkness scatter
            let mut gs = Vec::new();
            for c in 1..=n {
                if cnt[c] >= 6 {
                    let start = offsets[c];
                    let mc = median_f32_mut(&mut grouped[start..start + cnt[c]]) as f64;
                    let g = 1.0 - mc;
                    if g > 0.05 {
                        gs.push(g);
                    }
                }
            }
            let scatter = if gs.len() >= 30 {
                let med_g = median_f64_mut(&mut gs);
                let mut devs: Vec<f64> = gs.iter().map(|&v| (v - med_g).abs()).collect();
                let mad_g = median_f64_mut(&mut devs);
                Some(1.4826 * mad_g / med_g.max(0.05))
            } else {
                None
            };

            // Stroke width: ink mass / ridge length per glyph
            let depth = (1.0 - core as f32).max(0.05);
            let grown = grey_dilation_3x3_u32(&lab, cw, ch);
            let mut mass = vec![0.0_f64; n + 1];
            for ((&zv, &g_lab_u), &lv) in z_crop.iter().zip(grown.iter()).zip(l_crop.iter()) {
                if zv {
                    let g_lab = g_lab_u as usize;
                    if g_lab > 0 && g_lab <= n {
                        let mv = ((1.0 - lv) / depth).clamp(0.0, 1.2) as f64;
                        mass[g_lab] += mv;
                    }
                }
            }

            let mut w_vals = Vec::new();
            for c in 1..=n {
                if cnt[c] >= 6 && keep[c] {
                    w_vals.push(mass[c] / cnt[c] as f64);
                }
            }
            let n_glyphs = w_vals.len();

            let wpx = if !w_vals.is_empty() {
                median_f64(&w_vals)
            } else {
                2.0
            };
            let wmm = if w_vals.len() >= 30 {
                Some(wpx / ppmm as f64)
            } else {
                None
            };
            let wspread = if w_vals.len() >= 30 {
                let q75 = quantile_f64(&w_vals, 0.75);
                let q25 = quantile_f64(&w_vals, 0.25);
                Some((q75 - q25) / wpx.max(1e-3))
            } else {
                None
            };

            let tiny_thresh = 0.5 * wpx * wpx * std::f64::consts::PI;
            let mut tiny_cnt = 0usize;
            let mut ridge_total = 0usize;
            for c in 1..=n {
                if !big[c] {
                    ridge_total += cnt[c];
                    if area[c] >= 2 && (area[c] as f64) < tiny_thresh {
                        tiny_cnt += 1;
                    }
                }
            }
            let length_mm = ridge_total as f64 / ppmm as f64;
            let breaks = Some(tiny_cnt as f64 / length_mm.max(1e-3));

            (scatter, wmm, wspread, breaks, n_glyphs)
        },
        || {
            let (m_keep, ridge_keep) = rayon::join(
                || {
                    m.par_iter()
                        .zip(lab.par_iter())
                        .map(|(&mv, &l)| mv && keep[l as usize])
                        .collect::<Vec<bool>>()
                },
                || {
                    ridge
                        .par_iter()
                        .zip(lab.par_iter())
                        .map(|(&rv, &l)| rv && keep[l as usize])
                        .collect::<Vec<bool>>()
                },
            );
            impression_levels(&l_crop, &m_keep, &ridge_keep, cw, ch, ppmm)
        },
    );

    if n_glyphs < 300 {
        scatter = None;
        wmm = None;
        wspread = None;
        breaks = None;
    }

    Some(TypeImpressionStats {
        core: Some(core),
        glyph_scatter: scatter,
        stroke_w_mm: wmm,
        stroke_w_spread: wspread,
        breaks_per_mm: breaks,
        thr: Some(thr as f64),
        n_glyphs: Some(n_glyphs),
        levels,
    })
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

/// 3x3 grey dilation on `u32` label image with reflect border (matching `ndi.grey_dilation(lab, (3, 3))`).
fn grey_dilation_3x3_u32(src: &[u32], w: usize, h: usize) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let ym1 = reflect_idx(y as isize - 1, h);
            let yp1 = reflect_idx(y as isize + 1, h);
            let r0 = &src[ym1 * w..(ym1 + 1) * w];
            let r1 = &src[y * w..(y + 1) * w];
            let r2 = &src[yp1 * w..(yp1 + 1) * w];
            for x in 0..w {
                let xm1 = reflect_idx(x as isize - 1, w);
                let xp1 = reflect_idx(x as isize + 1, w);
                let m0 = r0[xm1].max(r0[x]).max(r0[xp1]);
                let m1 = r1[xm1].max(r1[x]).max(r1[xp1]);
                let m2 = r2[xm1].max(r2[x]).max(r2[xp1]);
                dst_row[x] = m0.max(m1).max(m2);
            }
        });
    out
}

fn impression_levels(
    l_crop: &[f32],
    m: &[bool],
    ridge: &[bool],
    w: usize,
    h: usize,
    ppmm: f32,
) -> Option<ImpressionLevels> {
    let r_cnt = ridge.par_iter().filter(|&&b| b).count();
    if r_cnt < 2000 {
        return None;
    }

    let k_line = ((1.6 * ppmm) as usize).max(3) | 1;
    let k_word = ((0.35 * ppmm) as usize).max(3) | 1;
    // scipy.ndimage.label default connectivity is 4-connected
    let ((lines, nl), (words, nw)) = rayon::join(
        || {
            let dil_line = binary_dilation_rect(m, w, h, 1, k_line);
            connected_components(&dil_line, w, h, false)
        },
        || {
            let dil_word = binary_dilation_rect(m, w, h, 1, k_word);
            connected_components(&dil_word, w, h, false)
        },
    );

    let win = ((0.45 * ppmm).round() as usize).max(2);
    let nl_len = nl as usize + 1;
    let nw_len = nw as usize + 1;

    // Flat indexed accumulators for dense line & word IDs, plus compact window samples.
    let mut l_cnt = vec![0usize; nl_len];
    let mut l_sum = vec![0.0_f64; nl_len];
    let mut w_cnt = vec![0usize; nw_len];
    let mut w_sum = vec![0.0_f64; nw_len];
    let mut ridge_lw: Vec<(u32, u32)> = Vec::with_capacity(r_cnt);
    let mut win_samples: Vec<(u64, f64, u32)> = Vec::with_capacity(r_cnt);
    let mut v_sum = 0.0_f64;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if ridge[idx] {
                let v = 1.0 - l_crop[idx] as f64;
                let li = lines[idx];
                let wi = words[idx];
                v_sum += v;
                l_cnt[li as usize] += 1;
                l_sum[li as usize] += v;
                w_cnt[wi as usize] += 1;
                w_sum[wi as usize] += v;
                ridge_lw.push((li, wi));
                win_samples.push(((wi as u64) * 100_000 + (x / win) as u64, v, wi));
            }
        }
    }

    let mean = v_sum / ridge_lw.len() as f64;
    if mean < 0.05 {
        return None;
    }

    let mut l_mean = vec![0.0_f64; nl_len];
    for id in 0..nl_len {
        if l_cnt[id] > 0 {
            l_mean[id] = l_sum[id] / l_cnt[id] as f64;
        }
    }
    let mut w_mean = vec![0.0_f64; nw_len];
    for id in 0..nw_len {
        if w_cnt[id] > 0 {
            w_mean[id] = w_sum[id] / w_cnt[id] as f64;
        }
    }

    let mut line_of_word = vec![0.0_f64; nw_len];
    for &(li, wi) in &ridge_lw {
        line_of_word[wi as usize] += l_mean[li as usize];
    }
    for id in 0..nw_len {
        if w_cnt[id] > 0 {
            line_of_word[id] /= w_cnt[id] as f64;
        }
    }

    // Group letter-sized windows by sorting `(ci, v, wi)` — zero HashMap overhead.
    win_samples.sort_unstable_by_key(|&(ci, _, _)| ci);
    let mut let_vals = Vec::new();
    let mut i = 0usize;
    while i < win_samples.len() {
        let key = win_samples[i].0;
        let mut c = 0usize;
        let mut sv = 0.0_f64;
        let mut smw = 0.0_f64;
        while i < win_samples.len() && win_samples[i].0 == key {
            sv += win_samples[i].1;
            smw += w_mean[win_samples[i].2 as usize];
            c += 1;
            i += 1;
        }
        if c >= 4 {
            let_vals.push((sv - smw) / c as f64);
        }
    }

    let line_vals: Vec<f64> = (0..nl_len)
        .filter_map(|id| if l_cnt[id] >= 30 { Some(l_mean[id]) } else { None })
        .collect();
    let s_line = if line_vals.len() >= 10 {
        Some(std_f64(&line_vals) / mean)
    } else {
        None
    };

    let word_vals: Vec<f64> = (0..nw_len)
        .filter_map(|id| {
            if w_cnt[id] >= 12 {
                Some(w_mean[id] - line_of_word[id])
            } else {
                None
            }
        })
        .collect();
    let s_word = if word_vals.len() >= 20 {
        Some(std_f64(&word_vals) / mean)
    } else {
        None
    };

    let s_let = if let_vals.len() >= 50 {
        Some(std_f64(&let_vals) / mean)
    } else {
        None
    };

    // Line-to-line jumps within the same column
    let mut jump = None;
    if nl >= 12 {
        let bboxes = component_bboxes(&lines, w, h, nl);
        let mut info: Vec<(f64, usize, usize, f64, usize)> = Vec::new();
        for lid in 1..nl_len {
            if l_cnt[lid] < 30 {
                continue;
            }
            if let Some(Some((x0, y0, x1, y1))) = bboxes.get(lid) {
                info.push(((*y0 + *y1) as f64 * 0.5, *x0, *x1, l_mean[lid], *y1 - *y0));
            }
        }
        info.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        if info.len() >= 12 {
            let mut heights: Vec<f64> = info.iter().map(|a| a.4 as f64).collect();
            let pitch = (1.3 * median_f64_mut(&mut heights)).max(3.0);
            let mut diffs = Vec::new();
            for idx in 0..info.len() {
                let (y0, a0, b0, m0, _) = info[idx];
                for &(y1, a1, b1, m1, _) in &info[(idx + 1)..] {
                    if y1 - y0 > 2.2 * pitch {
                        break;
                    }
                    let ov = b0.min(b1) as isize - a0.max(a1) as isize;
                    let min_w = (b0 - a0).min(b1 - a1) as f64;
                    if y1 - y0 > 0.5 * pitch && (ov as f64) > 0.5 * min_w {
                        diffs.push(m1 - m0);
                        break;
                    }
                }
            }
            if diffs.len() >= 10 {
                jump = Some(std_f64(&diffs) / 2.0_f64.sqrt() / mean);
            }
        }
    }

    Some(ImpressionLevels {
        line: s_line,
        word: s_word,
        letter: s_let,
        line_jump: jump,
    })
}

// ============================================================================
// Resolution Matching & Metric Comparison
// ============================================================================

fn src_key(r: &RefStatsFile, idx: usize) -> String {
    if let Some(s) = &r.source {
        if let Some(v) = &s.file {
            if !v.is_empty() {
                return v.clone();
            }
        }
        if let Some(v) = &s.url {
            if !v.is_empty() {
                return v.clone();
            }
        }
        if let Some(v) = &s.path {
            if !v.is_empty() {
                return v.clone();
            }
        }
        if let Some(v) = &s.sha256 {
            if !v.is_empty() {
                return v.clone();
            }
        }
    }
    format!("__ref_{idx}")
}

fn match_resolution<'a>(
    refs: &'a [RefStatsFile],
    page_dpi: Option<f64>,
) -> (Vec<&'a RefStatsFile>, Vec<i64>, bool) {
    let mut group_order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<&'a RefStatsFile>> = HashMap::new();
    for (i, r) in refs.iter().enumerate() {
        let k = src_key(r, i);
        if !groups.contains_key(&k) {
            group_order.push(k.clone());
        }
        groups.entry(k).or_default().push(r);
    }

    let mut chosen = Vec::with_capacity(group_order.len());
    if let Some(pd) = page_dpi {
        let mut worst = 0.0_f64;
        for k in &group_order {
            let g = &groups[k];
            let best = g
                .iter()
                .copied()
                .min_by(|a, b| {
                    let da = (a.dpi.unwrap_or(1.0).max(1.0) / pd).ln().abs();
                    let db = (b.dpi.unwrap_or(1.0).max(1.0) / pd).ln().abs();
                    da.total_cmp(&db)
                })
                .unwrap();
            let err = (best.dpi.unwrap_or(1.0).max(1.0) / pd).ln().abs();
            if err > worst {
                worst = err;
            }
            chosen.push(best);
        }
        let ref_dpis = chosen
            .iter()
            .map(|r| r.dpi.unwrap_or(0.0).round() as i64)
            .collect();
        (chosen, ref_dpis, worst > 1.6_f64.ln())
    } else {
        for k in &group_order {
            let g = &groups[k];
            let best = g
                .iter()
                .copied()
                .max_by(|a, b| {
                    let sa = a.source.as_ref().and_then(|s| s.scale).unwrap_or(1.0);
                    let sb = b.source.as_ref().and_then(|s| s.scale).unwrap_or(1.0);
                    sa.total_cmp(&sb)
                })
                .unwrap();
            chosen.push(best);
        }
        let ref_dpis = chosen
            .iter()
            .map(|r| r.dpi.unwrap_or(0.0).round() as i64)
            .collect();
        (chosen, ref_dpis, false)
    }
}

fn metric_errors(a: &PageStats, r: &PageStats, color_ref: bool) -> HashMap<String, f64> {
    let mut e = HashMap::new();

    if let (Some(al), Some(rl)) = (a.paper_lab, r.paper_lab) {
        e.insert("paper_color".to_string(), delta_e2000(al, rl));
    }
    if let (Some(ag), Some(rg)) = (a.paper_grain, r.paper_grain) {
        if ag != 0.0 && rg != 0.0 {
            e.insert(
                "paper_grain".to_string(),
                (ag.max(1e-5) / rg.max(1e-5)).ln().abs(),
            );
        }
    }
    if let (Some(pa), Some(pr)) = (&a.paper_spectrum, &r.paper_spectrum) {
        if !pa.is_empty() && !pr.is_empty() {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for (&va, &vr) in pa.iter().zip(pr.iter()) {
                if va > 0.0 && vr > 0.0 {
                    sum += (va.log10() - vr.log10()).abs();
                    cnt += 1;
                }
            }
            if cnt >= 3 {
                e.insert("paper_spectrum".to_string(), sum / cnt as f64);
            }
        }
    }
    if let (Some(an), Some(rn)) = (a.noise, r.noise) {
        if an != 0.0 && rn != 0.0 {
            e.insert("noise".to_string(), (an.max(1e-5) / rn.max(1e-5)).ln().abs());
        }
    }
    if let (Some(al), Some(rl)) = (a.black_lab, r.black_lab) {
        e.insert("black_point".to_string(), delta_e2000(al, rl));
    }
    if let (Some(at), Some(rt)) = (&a.type_tone, &r.type_tone) {
        if !at.is_empty() && at.len() == rt.len() {
            let diff = at
                .iter()
                .zip(rt.iter())
                .map(|(x, y)| (x - y).abs())
                .sum::<f64>()
                / at.len() as f64;
            e.insert("type_tone".to_string(), diff);
        }
    }

    if let (Some(ta), Some(tr)) = (&a.type_impression, &r.type_impression) {
        if let (Some(ac), Some(rc)) = (ta.core, tr.core) {
            e.insert("type_core".to_string(), (ac - rc).abs());
        }
        if let (Some(ag), Some(rg)) = (ta.glyph_scatter, tr.glyph_scatter) {
            if ag > 0.0 && rg > 0.0 {
                e.insert("glyph_scatter".to_string(), (ag / rg).ln().abs());
            }
        }
        if let (Some(aw), Some(rw)) = (ta.stroke_w_mm, tr.stroke_w_mm) {
            if aw > 0.0 && rw > 0.0 {
                e.insert("stroke_width".to_string(), (aw / rw).ln().abs());
            }
        }
        if let (Some(la), Some(lr)) = (&ta.levels, &tr.levels) {
            let pairs = [
                (la.line, lr.line),
                (la.word, lr.word),
                (la.letter, lr.letter),
                (la.line_jump, lr.line_jump),
            ];
            let mut errs = Vec::new();
            for (va, vr) in pairs {
                if let (Some(x), Some(y)) = (va, vr) {
                    if x > 0.0 && y > 0.0 {
                        errs.push((x / y).ln().abs());
                    }
                }
            }
            if errs.len() >= 2 {
                e.insert(
                    "impression_levels".to_string(),
                    errs.iter().sum::<f64>() / errs.len() as f64,
                );
            }
        }
    }

    if let (Some(ia), Some(ir)) = (&a.paper_inclusions, &r.paper_inclusions) {
        if let (Some(ad), Some(rd)) = (ia.dark_per_cm2, ir.dark_per_cm2) {
            let al = ia.light_per_cm2.unwrap_or(0.0);
            let rl = ir.light_per_cm2.unwrap_or(0.0);
            let err = 0.5
                * (((ad + 0.3) / (rd + 0.3)).ln().abs() + ((al + 0.3) / (rl + 0.3)).ln().abs());
            e.insert("paper_specks".to_string(), err);
        }
    }

    if let (Some(aw), Some(rw)) = (a.edge_width, r.edge_width) {
        if aw > 0.0 && rw > 0.0 {
            e.insert("edge_width".to_string(), (aw / rw).ln().abs());
        }
    }

    if let (Some(ts_a), Some(ts_r)) = (&a.type_spectrum, &r.type_spectrum) {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for ((&pa, &pr), &f) in ts_a
            .power
            .iter()
            .zip(ts_r.power.iter())
            .zip(ts_r.freq.iter())
        {
            if pa > 0.0 && pr > 0.0 && f > 0.04 {
                sum += (pa.log10() - pr.log10()).abs();
                cnt += 1;
            }
        }
        if cnt >= 3 {
            e.insert("type_spectrum".to_string(), sum / cnt as f64);
        }
    }

    let pic_frac = match a.picture_frac {
        Some(pf) => pf,
        None => {
            if let Some(tc) = &a.tile_counts {
                let ht = tc.get("halftone").copied().unwrap_or(0);
                let tn = tc.get("tone").copied().unwrap_or(0);
                let tot: usize = tc.values().sum();
                (ht + tn) as f64 / tot.max(1) as f64
            } else {
                1.0
            }
        }
    };

    if pic_frac >= 0.03 {
        let sa_opt = a.screen.as_ref();
        let sr_opt = r.screen.as_ref();
        let sa_res = sa_opt.map(|s| s.resolved).unwrap_or(false);
        let sr_res = sr_opt.map(|s| s.resolved).unwrap_or(false);
        if sr_res || sa_res {
            if sr_res && sa_res {
                let sa = sa_opt.unwrap();
                let sr = sr_opt.unwrap();
                if let (Some(ap), Some(rp)) = (sa.period, sr.period) {
                    if rp > 0.0 {
                        e.insert("screen_period".to_string(), (ap / rp - 1.0).abs());
                    }
                }
                let ra: Vec<f64> = sr
                    .angles
                    .as_ref()
                    .map(|m| m.values().filter_map(|&v| v).collect())
                    .unwrap_or_default();
                let pa: Vec<f64> = sa
                    .angles
                    .as_ref()
                    .map(|m| m.values().filter_map(|&v| v).collect())
                    .unwrap_or_default();
                if !ra.is_empty() && !pa.is_empty() {
                    let sum: f64 = ra
                        .iter()
                        .map(|&x| {
                            pa.iter()
                                .map(|&y| ((x - y + 45.0).rem_euclid(90.0) - 45.0).abs())
                                .fold(f64::INFINITY, f64::min)
                        })
                        .sum();
                    e.insert("screen_angle".to_string(), sum / ra.len() as f64);
                }
            } else if (sr_res && sr_opt.and_then(|s| s.confidence).unwrap_or(0.0) > 0.5)
                || (sa_res && sa_opt.and_then(|s| s.confidence).unwrap_or(0.0) > 0.5)
            {
                e.insert("screen_period".to_string(), 1.0);
            }
        }
    }

    if let (Some(at), Some(rt)) = (a.tone_range, r.tone_range) {
        e.insert(
            "tone_range".to_string(),
            0.5 * ((at[0] - rt[0]).abs() + (at[1] - rt[1]).abs()),
        );
    }

    if color_ref {
        if let (Some(ac), Some(rc)) = (&a.chroma, &r.chroma) {
            if ac.len() > 12 && rc.len() > 12 {
                let len = ac.len().min(rc.len()) - 12;
                let diff: f64 = ac[12..12 + len]
                    .iter()
                    .zip(rc[12..12 + len].iter())
                    .map(|(x, y)| (x - y).abs())
                    .sum::<f64>()
                    / len as f64;
                e.insert("chroma".to_string(), diff);
            }
        } else if let Some(rc) = &r.chroma {
            if rc.len() > 12 {
                let len = rc.len() - 12;
                let mean = rc[12..].iter().sum::<f64>() / len as f64;
                e.insert("chroma".to_string(), mean);
            }
        }
    }

    if let (Some(ap), Some(rp)) = (&a.picture_tone, &r.picture_tone) {
        if !ap.is_empty() && ap.len() == rp.len() {
            let diff = ap
                .iter()
                .zip(rp.iter())
                .map(|(x, y)| (x - y).abs())
                .sum::<f64>()
                / ap.len() as f64;
            e.insert("picture_tone".to_string(), diff);
        }
    }

    if let (Some(as_), Some(rs_)) = (a.edge_spread, r.edge_spread) {
        if as_ != 0.0 && rs_ != 0.0 {
            e.insert(
                "edge_spread".to_string(),
                (as_.max(1e-3) / rs_.max(1e-3)).ln().abs(),
            );
        }
    }

    if let (Some(pa), Some(pr)) = (&a.paper_bands, &r.paper_bands) {
        let mut diffs = Vec::new();
        for (xo, yo) in pa.std.iter().zip(pr.std.iter()) {
            if let (Some(x), Some(y)) = (*xo, *yo) {
                if x != 0.0 && y != 0.0 {
                    diffs.push((x.max(1e-5) / y.max(1e-5)).ln().abs());
                }
            }
        }
        if diffs.len() >= 3 {
            e.insert(
                "paper_bands".to_string(),
                diffs.iter().sum::<f64>() / diffs.len() as f64,
            );
        }
    }

    if let (Some(am), Some(rm)) = (a.paper_mottle, r.paper_mottle) {
        if am != 0.0 && rm != 0.0 {
            e.insert(
                "paper_mottle".to_string(),
                (am.max(1e-5) / rm.max(1e-5)).ln().abs(),
            );
        }
    }

    if let (Some(al), Some(rl)) = (a.lighting, r.lighting) {
        e.insert("lighting".to_string(), (al - rl).abs());
    }

    e
}

fn is_applicable(k: &str, refs: &[&RefStatsFile], color_ref: bool) -> bool {
    for r in refs {
        let s = &r.stats;
        let present = match k {
            "paper_color" => s.paper_lab.is_some(),
            "paper_grain" => s.paper_grain.is_some(),
            "paper_spectrum" => s.paper_spectrum.is_some(),
            "noise" => s.noise.is_some(),
            "black_point" => s.black_lab.is_some(),
            "type_tone" => s.type_tone.is_some(),
            "edge_width" => s.edge_width.is_some(),
            "type_spectrum" => s.type_spectrum.is_some(),
            "screen_period" | "screen_angle" => s
                .screen
                .as_ref()
                .map(|sc| sc.resolved && sc.confidence.unwrap_or(0.0) > 0.5)
                .unwrap_or(false),
            "tone_range" => s.tone_range.is_some(),
            "chroma" => color_ref && s.chroma.as_ref().map(|v| !v.is_empty()).unwrap_or(false),
            "lighting" => s.lighting.is_some(),
            "paper_mottle" => s.paper_mottle.is_some(),
            "picture_tone" => s.picture_tone.is_some(),
            "edge_spread" => s.edge_spread.is_some(),
            "paper_bands" => s.paper_bands.is_some(),
            "type_core" | "glyph_scatter" | "stroke_width" | "impression_levels" => {
                s.type_impression.is_some()
            }
            "paper_specks" => s.paper_inclusions.is_some(),
            _ => false,
        };
        if present {
            return true;
        }
    }
    false
}

fn format_warning(k: &str, a: &PageStats, r0: &PageStats, subscore: f64) -> String {
    let fmt_lab = |l: [f64; 3]| -> String {
        format!(
            "[{:.1}, {:.1}, {:.1}]",
            (l[0] * 10.0).round() / 10.0,
            (l[1] * 10.0).round() / 10.0,
            (l[2] * 10.0).round() / 10.0
        )
    };
    let msg = match k {
        "paper_color" => match (a.paper_lab, r0.paper_lab) {
            (Some(al), Some(rl)) => format!("paper colour differs ({} vs {} Lab)", fmt_lab(al), fmt_lab(rl)),
            _ => "paper colour differs".to_string(),
        },
        "paper_grain" => match (a.paper_grain, r0.paper_grain) {
            (Some(av), Some(rv)) => format!(
                "paper grain {}: {:.4} vs {:.4}",
                if av > rv { "stronger" } else { "weaker" },
                av,
                rv
            ),
            _ => "paper grain differs".to_string(),
        },
        "paper_spectrum" => "paper texture/noise spectrum differs".to_string(),
        "noise" => match (a.noise, r0.noise) {
            (Some(av), Some(rv)) => format!(
                "scanner noise {}: {:.4} vs {:.4}",
                if av > rv { "stronger" } else { "weaker" },
                av,
                rv
            ),
            _ => "scanner noise differs".to_string(),
        },
        "black_point" => match (a.black_lab, r0.black_lab) {
            (Some(al), Some(rl)) => format!("ink black differs ({} vs {} Lab)", fmt_lab(al), fmt_lab(rl)),
            _ => "ink black differs".to_string(),
        },
        "type_tone" => "type tones differ (ink darkness/paper level inside text)".to_string(),
        "edge_width" => match (a.edge_width, r0.edge_width) {
            (Some(av), Some(rv)) => format!(
                "type edges {}: {:.2} px vs {:.2} px (10-90 %)",
                if av > rv { "too soft" } else { "too sharp" },
                av,
                rv
            ),
            _ => "type edges differ".to_string(),
        },
        "type_spectrum" => "type texture spectrum differs (sharpness/noise)".to_string(),
        "screen_period" => {
            let sa = a
                .screen
                .as_ref()
                .filter(|s| s.resolved)
                .and_then(|s| s.period)
                .map(|p| format!("{p:.2}"))
                .unwrap_or_else(|| "none".to_string());
            let sr = r0
                .screen
                .as_ref()
                .filter(|s| s.resolved)
                .and_then(|s| s.period)
                .map(|p| format!("{p:.2}"))
                .unwrap_or_else(|| "none".to_string());
            format!("halftone screen differs: period {sa} vs {sr} px")
        }
        "screen_angle" => "screen angles differ".to_string(),
        "tone_range" => "photo tone range differs".to_string(),
        "chroma" => "colour saturation of the inks differs".to_string(),
        "lighting" => "page lighting falloff differs".to_string(),
        "paper_mottle" => "cloudy paper unevenness differs".to_string(),
        "type_core" => "ink inside the letters differs (grey vs solid: type.film_density)".to_string(),
        "glyph_scatter" => {
            "letter-to-letter darkness varies differently (type.impression_ink, type.impression_um)"
                .to_string()
        }
        "stroke_width" => "stroke weight differs (the typeface's weight, or type.weight_um)".to_string(),
        "paper_specks" => "specks and flecks in the sheet differ (paper.specks, paper.flecks)".to_string(),
        "impression_levels" => {
            "darkness varies at the wrong level (line / word / letter: type.impression_um and its fields)"
                .to_string()
        }
        other => other.to_string(),
    };
    format!("{k}: {msg} (sub-score {subscore:.2})")
}

fn load_refstats_file(path: &Path) -> Result<RefStatsFile> {
    let txt = std::fs::read_to_string(path)
        .with_context(|| format!("reading refstats JSON {}", path.display()))?;
    serde_json::from_str(&txt).with_context(|| format!("parsing refstats JSON {}", path.display()))
}

/// Score a generated or scanned page image against the reference statistics of `preset`.
pub fn score_image(img: &RgbImg, preset: &PressParams, dpi: Option<f32>) -> Result<RealismReport> {
    let t0 = Instant::now();

    let paths = refstats_paths(preset);
    let mut all_refs = Vec::new();
    for p in &paths {
        if p.is_file() {
            all_refs.push(load_refstats_file(p)?);
        }
    }
    if all_refs.is_empty() {
        bail!(
            "no reference statistics found for preset {:?} (checked {} path(s))",
            preset.name,
            paths.len()
        );
    }

    let (page_stats, est_dpi) = measure_page_stats(img, dpi);
    let page_dpi = dpi
        .map(|d| d as f64)
        .filter(|&d| d.is_finite() && d > 0.0)
        .or((est_dpi > 0.0).then_some(est_dpi));

    let (refs, ref_dpis, res_partial) = match_resolution(&all_refs, page_dpi);
    let color_ref = refs
        .iter()
        .any(|r| r.color_mode.as_deref().unwrap_or("bw") != "bw");

    let mut per: Vec<HashMap<String, f64>> = refs
        .iter()
        .map(|r| metric_errors(&page_stats, &r.stats, color_ref))
        .collect();

    let low = page_dpi.map(|d| d < LOW_RES_DPI).unwrap_or(false);
    if low {
        for p in &mut per {
            for &k in LOW_RES_SKIP {
                p.remove(k);
            }
        }
    }

    let mut metrics = BTreeMap::new();
    let mut subscores = BTreeMap::new();
    let mut warnings = Vec::new();
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    let specs = metrics_spec();
    for &(k, tol, w) in &specs {
        let mut vals: Vec<f64> = per.iter().filter_map(|p| p.get(k).copied()).collect();
        if vals.is_empty() {
            metrics.insert(k.to_string(), None);
            continue;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let e = vals[(vals.len() - 1) / 2]; // lower median over references
        let s = (-0.5 * (e / tol).powi(2)).exp();
        metrics.insert(k.to_string(), Some(e));
        subscores.insert(k.to_string(), s);
        num += w * s.max(1e-6).ln();
        den += w;
        if s < 0.5 {
            warnings.push(format_warning(k, &page_stats, &refs[0].stats, s));
        }
    }

    let score_raw = if den > 0.0 { (num / den).exp() } else { 0.0 };

    let mut applicable_w = 0.0_f64;
    let mut scored_w = 0.0_f64;
    for &(k, _tol, w) in &specs {
        let is_app = is_applicable(k, &refs, color_ref) && !(low && PRINT_DETAIL.contains(&k));
        if is_app {
            applicable_w += w;
            if subscores.contains_key(k) {
                scored_w += w;
            }
        }
    }
    let weight_share = scored_w / applicable_w.max(1e-9);
    let partial = weight_share < SHARE_FULL;
    let score = if weight_share >= SHARE_FULL {
        score_raw
    } else {
        score_raw * weight_share / SHARE_FULL
    };

    if partial {
        warnings.push(format!(
            "partial: {:.0} % of the applicable weight scored (score capped from {:.2})",
            weight_share * 100.0,
            score_raw
        ));
    }
    if low {
        if let Some(pd) = page_dpi {
            warnings.push(format!(
                "partial score: at ~{pd:.0} dpi only paper, noise, ink black and tone are scored ({} left out)",
                LOW_RES_SKIP.join(", ")
            ));
        }
    }
    if res_partial {
        if let Some(pd) = page_dpi {
            warnings.push(format!(
                "page at ~{pd:.0} dpi is far from every reference resolution; scored against the nearest ({ref_dpis:?}) and only on what both can show"
            ));
        }
    }

    let scored: Vec<String> = subscores.keys().cloned().collect();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(RealismReport {
        score,
        score_raw,
        weight_share,
        partial,
        n_refs: refs.len(),
        metrics,
        subscores,
        warnings,
        scored,
        elapsed_ms,
    })
}

fn median_f64_mut(vals: &mut Vec<f64>) -> f64 {
    vals.retain(|x| !x.is_nan());
    if vals.is_empty() {
        return 0.0;
    }
    let n = vals.len();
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

fn median_f64(vals: &[f64]) -> f64 {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| !x.is_nan()).collect();
    median_f64_mut(&mut v)
}

fn std_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / vals.len() as f64;
    var.max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::load_preset;
    use std::path::PathBuf;

    #[test]
    fn test_solve_6x6_exact_quadratic() {
        let true_c = [1.0, 0.2, -0.3, 0.5, -0.4, 0.15];
        let mut ata = [[0.0_f64; 6]; 6];
        let mut atv = [0.0_f64; 6];
        for iy in 0..5 {
            for ix in 0..5 {
                let cx = (ix as f64 - 2.0) * 0.2;
                let cy = (iy as f64 - 2.0) * 0.2;
                let r = [1.0, cx, cy, cx * cx, cy * cy, cx * cy];
                let v: f64 = r.iter().zip(&true_c).map(|(a, b)| a * b).sum();
                for i in 0..6 {
                    atv[i] += r[i] * v;
                    for j in 0..6 {
                        ata[i][j] += r[i] * r[j];
                    }
                }
            }
        }
        let est = solve_6x6(ata, atv);
        for i in 0..6 {
            assert!(
                (est[i] - true_c[i]).abs() < 1e-10,
                "coef[{}] = {}, expected {}",
                i,
                est[i],
                true_c[i]
            );
        }
    }

    #[test]
    fn test_load_all_refstats_json() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("presets")
            .join("refstats");
        let mut count = 0usize;
        fn walk(p: &Path, count: &mut usize) {
            for entry in std::fs::read_dir(p).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, count);
                } else if path.extension().and_then(|s| s.to_str()) == Some("json") {
                    let rf = load_refstats_file(&path)
                        .unwrap_or_else(|e| panic!("failed to parse {}: {e:?}", path.display()));
                    assert!(rf.stats.paper_lab.is_some());
                    *count += 1;
                }
            }
        }
        walk(&dir, &mut count);
        assert!(count >= 50, "expected >= 50 refstats files, found {}", count);
    }

    #[test]
    fn test_score_image_smoke() {
        let preset = load_preset("science-mechanics-1960-backpage").expect("load preset");
        let w = 240;
        let h = 320;
        let mut rgb = RgbImg::filled(w, h, [0.80, 0.79, 0.77]);
        // Draw dark horizontal stripes to simulate text lines
        for y in (30..290).step_by(12) {
            for dy in 0..4 {
                for x in 24..(w - 24) {
                    if (x / 5) % 3 != 0 {
                        rgb.set(x, y + dy, [0.08, 0.08, 0.08]);
                    }
                }
            }
        }
        let rep = score_image(&rgb, &preset, Some(100.0)).expect("score_image");
        assert!(rep.score >= 0.0 && rep.score <= 1.0);
        assert!(rep.n_refs > 0);
        assert!(rep.elapsed_ms >= 0.0);
        assert!(!rep.scored.is_empty());
        let json = serde_json::to_string(&rep).expect("serialize RealismReport");
        assert!(json.contains("\"score\""));
    }
}
