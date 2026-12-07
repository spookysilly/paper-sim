//! Rayon-parallel execution engine for composable print primitive steps.
//!
//! Reuses proven physical simulation primitives from `paper`, `press`, `scan`,
//! and `processes/*` without duplicating core math.

use anyhow::Result;
use rand::Rng;
use rayon::prelude::*;

use crate::img::{
    gaussian_filter_1d, gaussian_filter_gray, linear_to_srgb_img, linear_to_srgb_val,
    luminance_rgb, percentile_mut, rand_normal, resize_cov, rng_for, shift_gray, smooth_noise,
    srgb_to_linear_img, srgb_to_linear_rgb, BorderMode, GrayImg, RgbImg,
};
use crate::model::{PaperParams, RisoDrum, ScanParams, ScreenLayer, XeroxParams};
use crate::press::{compensate_gain, dot_gain_curve, ink_transmittance, screen, ScreenOpts};
use crate::processes::{
    artwork_luminance, cmyk, letterpress, riso, screenprint, thermal, xerox,
};
use crate::scan::scan_stage;
use crate::simulate::synthetic_reverse;

use super::steps::{
    validate_screen_method, DebossSheetFx, DepositMode, DepositStep, DyeBleedFx, InkBleedSpec,
    MeshToothSpec, MisregisterSpec, PipelineStep, RollerMarksFx, ScanFx, ScreenMethod, ScreenStep,
    SeparateStep, SheetFxStep, SpiritFadeFx, SquashHaloSpec, SubstrateStep, ThermalHeadFx,
    TransferStep, WoodgrainSpec, XeroxCopyFx,
};
use super::{Plate, SheetState};

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn default_plate_angle(name: &str, idx: usize) -> f32 {
    match name {
        "Y" => 0.0,
        "C" => 15.0,
        "M" => 75.0,
        "K" => 45.0,
        _ => ((idx * 30 + 15) % 90) as f32,
    }
}

#[inline]
fn step_seed_for(base_seed: i64, step_idx: usize) -> i64 {
    base_seed
        .wrapping_add((step_idx as i64).wrapping_mul(10_007))
        .wrapping_add(17)
}

/// Deterministically estimate per-channel linear paper-white reflectance (95th percentile).
fn estimate_paper_white_lin(img: &RgbImg) -> [f32; 3] {
    let n = img.w * img.h;
    if n == 0 {
        return [0.9, 0.9, 0.9];
    }
    let stride = (n / 16_384).max(1);
    let cap = n.div_ceil(stride);
    let mut r = Vec::with_capacity(cap);
    let mut g = Vec::with_capacity(cap);
    let mut b = Vec::with_capacity(cap);
    let mut idx = 0usize;
    while idx < n {
        let p = idx * 3;
        r.push(img.data[p]);
        g.push(img.data[p + 1]);
        b.push(img.data[p + 2]);
        idx += stride;
    }
    [
        percentile_mut(&mut r, 95.0).clamp(0.20, 1.0),
        percentile_mut(&mut g, 95.0).clamp(0.20, 1.0),
        percentile_mut(&mut b, 95.0).clamp(0.20, 1.0),
    ]
}

/// Deterministically estimate 95th percentile of a `GrayImg`.
fn estimate_p95_gray(img: &GrayImg) -> f32 {
    let n = img.data.len();
    if n == 0 {
        return 1.0;
    }
    let stride = (n / 16_384).max(1);
    let mut vals: Vec<f32> = img.data.iter().step_by(stride).copied().collect();
    percentile_mut(&mut vals, 95.0)
}

/// Promote any pending `scanned_srgb` image back into `sheet_lin` before reading or mutating `sheet_lin`.
fn sync_scanned_to_linear(state: &mut SheetState) {
    if let Some(scanned) = state.scanned_srgb.take() {
        state.sheet_lin = srgb_to_linear_img(&scanned);
    }
}

/// Resolve the active bare-substrate linear reflectance, falling back to p95 estimation.
#[inline]
fn effective_substrate_lin(state: &SheetState) -> [f32; 3] {
    let pw = state
        .substrate_lin
        .unwrap_or_else(|| estimate_paper_white_lin(&state.sheet_lin));
    [pw[0].max(0.05), pw[1].max(0.05), pw[2].max(0.05)]
}

/// Execute a single `PipelineStep` mutating `state` in place.
pub fn execute_step(state: &mut SheetState, step: &PipelineStep, step_idx: usize) -> Result<()> {
    let sseed = step_seed_for(state.seed, step_idx);
    match step {
        PipelineStep::Substrate(s) => exec_substrate(state, s, sseed),
        PipelineStep::Separate(s) => {
            exec_separate(state, s, sseed);
            Ok(())
        }
        PipelineStep::Screen(s) => exec_screen(state, s, sseed),
        PipelineStep::Transfer(s) => {
            exec_transfer(state, s, sseed);
            Ok(())
        }
        PipelineStep::Deposit(s) => {
            exec_deposit(state, s, sseed);
            Ok(())
        }
        PipelineStep::SheetFx(s) => {
            exec_sheet_fx(state, s, sseed);
            Ok(())
        }
        PipelineStep::Flatten(_) => {
            exec_flatten(state);
            Ok(())
        }
    }
}

// ============================================================================
// 1. Substrate
// ============================================================================

fn exec_substrate(state: &mut SheetState, step: &SubstrateStep, seed: i64) -> Result<()> {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    if w == 0 || h == 0 {
        return Ok(());
    }

    let paper_params = PaperParams {
        color: step.color,
        yellowing: step.yellowing,
        edge_yellowing: step.edge_yellowing,
        grain: step.grain,
        fibres: step.fibres,
        mottle: step.mottle,
        creases: step.creases.max(0),
        specks: step.specks,
        flecks: step.flecks,
        hairs: step.hairs,
        toning: step.toning,
        show_through: step.show_through,
        edge_wear: step.edge_wear,
        texture_bank: None,
        stock_spread: 0.0,
        age_variation: 0.0,
        ..Default::default()
    };

    let rev = if step.show_through > 0.0 && !state.block {
        let lum = artwork_luminance(&state.artwork_rgb);
        let dark = GrayImg {
            w,
            h,
            data: lum
                .data
                .par_iter()
                .map(|&l| (1.0 - l).clamp(0.0, 1.0))
                .collect(),
        };
        Some(synthetic_reverse(&dark, seed))
    } else {
        None
    };

    let (mut paper_lin, mut relief, _tex) = crate::paper::render_paper(
        h,
        w,
        state.ppmm,
        &paper_params,
        seed,
        rev.as_ref(),
        state.block,
        false,
    )?;

    // Optional physical horizontal center-fold crease line
    if step.fold > 0.0 && !state.block {
        apply_center_fold(&mut paper_lin, &mut relief, step.fold, state.ppmm, seed);
    }

    // Record true bare-paper linear reflectance so downstream sheet_fx (like thermal_head)
    // distinguish bare kraft/colored paper from opaque light inks printed over it.
    let n_pix = (w * h).max(1);
    let step_s = (n_pix / 4096).max(1);
    let mut sum_rgb = [0.0f64; 3];
    let mut cnt = 0usize;
    let mut i = 0;
    while i < n_pix {
        let p3 = i * 3;
        sum_rgb[0] += paper_lin.data[p3] as f64;
        sum_rgb[1] += paper_lin.data[p3 + 1] as f64;
        sum_rgb[2] += paper_lin.data[p3 + 2] as f64;
        cnt += 1;
        i += step_s;
    }
    let inv_cnt = 1.0 / (cnt.max(1) as f64);
    state.substrate_lin = Some([
        (sum_rgb[0] * inv_cnt) as f32,
        (sum_rgb[1] * inv_cnt) as f32,
        (sum_rgb[2] * inv_cnt) as f32,
    ]);

    state.sheet_lin = paper_lin;
    state.sheet_relief = Some(relief);
    state.relief_mask = None;
    state.scanned_srgb = None;
    state.notes.push(format!(
        "substrate: rgb=[{:.2},{:.2},{:.2}] grain={:.3} fold={:.2}",
        step.color[0], step.color[1], step.color[2], step.grain, step.fold
    ));
    Ok(())
}

/// Add a crisp physical horizontal center-fold crease into `relief` and subtle spine wear on `paper_lin`.
fn apply_center_fold(
    paper_lin: &mut RgbImg,
    relief: &mut GrayImg,
    fold: f32,
    ppmm: f32,
    seed: i64,
) {
    let (w, h) = (paper_lin.w, paper_lin.h);
    if w == 0 || h == 0 || fold <= 0.0 {
        return;
    }
    let f = fold.clamp(0.0, 1.5);
    let mut rng = rng_for(seed, "substrate_fold");
    let inv_ppmm = 1.0 / ppmm.max(1e-6);

    // Subtle organic horizontal wobble along the fold spine
    let mut raw_x = vec![0.0f32; w];
    for v in &mut raw_x {
        *v = rand_normal(&mut rng);
    }
    let wobble_x = gaussian_filter_1d(&raw_x, (10.0 * ppmm).max(3.0), BorderMode::Reflect);
    let wear_noise = smooth_noise(h, w, (0.35 * ppmm).max(0.8), (1.0, 1.0), &mut rng);

    let y_mid = (h as f32) * 0.5;
    let wobble_amp = (0.35 * ppmm).clamp(0.5, 4.0);

    relief
        .data
        .par_chunks_exact_mut(w)
        .zip(paper_lin.data.par_chunks_exact_mut(w * 3))
        .enumerate()
        .for_each(|(y, (rel_row, img_row))| {
            let yf = y as f32;
            let wn_row = wear_noise.row(y);
            for x in 0..w {
                let y_spine = y_mid + wobble_x[x].clamp(-2.0, 2.0) * wobble_amp;
                let signed_mm = (yf - y_spine) * inv_ppmm;
                let dist_mm = signed_mm.abs();

                // Broad fold relief for scan_stage raking light
                let r_arg = -dist_mm * (1.0 / 2.2);
                if r_arg >= -12.0 {
                    rel_row[x] += 0.65 * f * r_arg.exp();
                }

                // Direct physical crease shading & pale fiber crack along fold spine
                if dist_mm < 2.2 {
                    let wn = 0.65 + 0.35 * wn_row[x].clamp(-1.0, 1.0);
                    let crack_d = dist_mm / 0.14;
                    let crack = (-(crack_d * crack_d)).exp();
                    // Asymmetric micro-shadow immediately below the fold ridge, pale fiber highlight on ridge
                    let shadow_d = ((signed_mm - 0.28) / 0.45).abs();
                    let shadow = (-(shadow_d * shadow_d)).exp();
                    let mul = (1.0 + 0.08 * f * crack * wn - 0.11 * f * shadow * wn)
                        .clamp(0.65, 1.18);
                    let p3 = x * 3;
                    img_row[p3] = (img_row[p3] * mul).clamp(0.0, 1.2);
                    img_row[p3 + 1] = (img_row[p3 + 1] * mul).clamp(0.0, 1.2);
                    img_row[p3 + 2] = (img_row[p3 + 2] * mul).clamp(0.0, 1.2);
                }
            }
        });
}

// ============================================================================
// 2. Separate
// ============================================================================

fn exec_separate(state: &mut SheetState, step: &SeparateStep, seed: i64) {
    let src = &state.artwork_rgb;
    let (w, h) = (src.w, src.h);
    let n = w * h;
    state.plates.clear();

    if n == 0 {
        return;
    }

    match step {
        SeparateStep::Cmyk {
            ucr,
            gcr,
            black_start,
            keyline_k,
            ben_day,
            ink_colors,
            ink_density,
        } => {
            let eff_ucr = ucr.max(*gcr).clamp(0.0, 1.0);
            let eff_black_start = black_start
                .unwrap_or_else(|| (0.28 * (1.0 - 0.65 * gcr.clamp(0.0, 1.0))).clamp(0.05, 0.9));

            let col_c = ink_colors.get("C").copied().unwrap_or([0.0, 0.58, 0.84]);
            let col_m = ink_colors.get("M").copied().unwrap_or([0.84, 0.13, 0.45]);
            let col_y = ink_colors.get("Y").copied().unwrap_or([0.98, 0.86, 0.10]);
            let col_k = ink_colors.get("K").copied().unwrap_or([0.12, 0.11, 0.11]);

            let den_c = ink_density.get("C").copied().unwrap_or(1.0);
            let den_m = ink_density.get("M").copied().unwrap_or(1.0);
            let den_y = ink_density.get("Y").copied().unwrap_or(1.0);
            let den_k = ink_density.get("K").copied().unwrap_or(1.0);

            let lut = cmyk::cmyk_separation_lut(
                (col_c, den_c),
                (col_m, den_m),
                (col_y, den_y),
                (col_k, den_k),
                eff_ucr,
                eff_black_start,
            );

            let mut c_data = vec![0.0f32; n];
            let mut m_data = vec![0.0f32; n];
            let mut y_data = vec![0.0f32; n];
            let mut k_data = vec![0.0f32; n];
            let mut kl_data = if *keyline_k {
                vec![0.0f32; n]
            } else {
                Vec::new()
            };

            if *keyline_k {
                let mut lum = vec![0.0f32; n];
                let mut chroma = vec![0.0f32; n];
                lum.par_iter_mut()
                    .zip(chroma.par_iter_mut())
                    .zip(src.data.par_chunks_exact(3))
                    .for_each(|((l, ch), px)| {
                        let r = px[0].clamp(0.0, 1.0);
                        let g = px[1].clamp(0.0, 1.0);
                        let b = px[2].clamp(0.0, 1.0);
                        *l = luminance_rgb([r, g, b]);
                        *ch = r.max(g).max(b) - r.min(g).min(b);
                    });

                let route_w = cmyk::compute_keyline_weights(&lum, &chroma, w, h, state.ppmm);

                c_data
                    .par_iter_mut()
                    .zip(m_data.par_iter_mut())
                    .zip(y_data.par_iter_mut())
                    .zip(k_data.par_iter_mut())
                    .zip(kl_data.par_iter_mut())
                    .zip(src.data.par_chunks_exact(3))
                    .enumerate()
                    .for_each(|(i, (((((cd, md), yd), kd), kld), px))| {
                        let rgb = [
                            px[0].clamp(0.0, 1.0),
                            px[1].clamp(0.0, 1.0),
                            px[2].clamp(0.0, 1.0),
                        ];
                        let route = route_w[i];
                        if route >= 0.9999 {
                            *kld = ((1.0 - lum[i]) / 0.96).clamp(0.0, 1.0);
                        } else {
                            let sep = cmyk::sample_cmyk_lut(&lut, rgb);
                            if route <= 1e-5 {
                                *cd = sep[0];
                                *md = sep[1];
                                *yd = sep[2];
                                *kd = sep[3];
                            } else {
                                let k_cov = ((1.0 - lum[i]) / 0.96).clamp(0.0, 1.0);
                                let keep = 1.0 - route;
                                *kld = k_cov * route;
                                *cd = sep[0] * keep;
                                *md = sep[1] * keep;
                                *yd = sep[2] * keep;
                                *kd = sep[3] * keep;
                            }
                        }
                    });
            } else {
                c_data
                    .par_iter_mut()
                    .zip(m_data.par_iter_mut())
                    .zip(y_data.par_iter_mut())
                    .zip(k_data.par_iter_mut())
                    .zip(src.data.par_chunks_exact(3))
                    .for_each(|((((cd, md), yd), kd), px)| {
                        let rgb = [
                            px[0].clamp(0.0, 1.0),
                            px[1].clamp(0.0, 1.0),
                            px[2].clamp(0.0, 1.0),
                        ];
                        let sep = cmyk::sample_cmyk_lut(&lut, rgb);
                        *cd = sep[0];
                        *md = sep[1];
                        *yd = sep[2];
                        *kd = sep[3];
                    });
            }

            let mut cmky = [
                GrayImg { w, h, data: c_data },
                GrayImg { w, h, data: m_data },
                GrayImg { w, h, data: y_data },
                GrayImg { w, h, data: k_data },
            ];
            if *ben_day > 1e-5 {
                cmyk::apply_ben_day_quantization_strength(src, &mut cmky, *ben_day);
            }

            let [c_img, m_img, y_img, k_img] = cmky;

            // Emit plates in standard physical Y -> M -> C -> K printing order
            state.plates.push(Plate {
                name: "Y".to_string(),
                color: col_y,
                coverage: y_img,
                opacity: 1.0,
                density: den_y,
                density_mod: None,
                unscreened: false,
            });
            state.plates.push(Plate {
                name: "M".to_string(),
                color: col_m,
                coverage: m_img,
                opacity: 1.0,
                density: den_m,
                density_mod: None,
                unscreened: false,
            });
            state.plates.push(Plate {
                name: "C".to_string(),
                color: col_c,
                coverage: c_img,
                opacity: 1.0,
                density: den_c,
                density_mod: None,
                unscreened: false,
            });
            state.plates.push(Plate {
                name: "K".to_string(),
                color: col_k,
                coverage: k_img,
                opacity: 1.0,
                density: den_k,
                density_mod: None,
                unscreened: false,
            });

            if *keyline_k {
                let raw_kl = GrayImg {
                    w,
                    h,
                    data: kl_data,
                };
                let kl = cmyk::treat_keyline(&raw_kl, 10.0, state.ppmm, seed);
                state.plates.push(Plate {
                    name: "K_keyline".to_string(),
                    color: col_k,
                    coverage: kl,
                    opacity: 1.0,
                    density: den_k,
                    density_mod: None,
                    unscreened: true,
                });
            }

            state.notes.push(format!(
                "separate: cmyk (ucr={eff_ucr:.2}, keyline={keyline_k}, ben_day={ben_day:.2})"
            ));
        }
        SeparateStep::SpotDrums { drums } => {
            if drums.is_empty() {
                state.notes.push("separate: spot_drums (0 drums)".to_string());
                return;
            }
            let riso_drums: Vec<RisoDrum> = drums
                .iter()
                .map(|d| RisoDrum {
                    name: d.name.clone(),
                    color: d.color,
                    density: d.density.max(0.05),
                    ..Default::default()
                })
                .collect();
            let covs = riso::separate_drums(src, &riso_drums);
            for (d, cov) in drums.iter().zip(covs.into_iter()) {
                state.plates.push(Plate {
                    name: d.name.clone(),
                    color: d.color,
                    coverage: cov,
                    opacity: 1.0,
                    density: d.density.max(0.05),
                    density_mod: None,
                    unscreened: false,
                });
            }
            state
                .notes
                .push(format!("separate: spot_drums ({} drums)", drums.len()));
        }
        SeparateStep::Posterize {
            layers,
            paper_threshold,
            underbase_trap,
        } => {
            if layers.is_empty() {
                state.notes.push("separate: posterize (0 layers)".to_string());
                return;
            }
            let screen_layers: Vec<ScreenLayer> = layers
                .iter()
                .map(|l| ScreenLayer {
                    name: l.name.clone(),
                    color: l.color,
                    opacity: l.opacity.clamp(0.0, 1.0),
                    misregistration_um: [0.0, 0.0],
                })
                .collect();
            let mut masks =
                screenprint::separate_spot_layers(src, &screen_layers, *paper_threshold);
            if *underbase_trap {
                screenprint::apply_underbase_trapping(&mut masks, &screen_layers, state.ppmm);
            }
            for (l, cov) in layers.iter().zip(masks.into_iter()) {
                state.plates.push(Plate {
                    name: l.name.clone(),
                    color: l.color,
                    coverage: cov,
                    opacity: l.opacity.clamp(0.0, 1.0),
                    density: 1.0,
                    density_mod: None,
                    unscreened: false,
                });
            }
            state.notes.push(format!(
                "separate: posterize ({} layers, trap={underbase_trap})",
                layers.len()
            ));
        }
        SeparateStep::Luminance {
            name,
            color,
            density,
            contrast,
            gamma,
            accent_color,
            accent_name,
        } => {
            let g_exp = gamma.clamp(0.25, 4.0);
            let c_exp = contrast.clamp(0.25, 4.0);
            let apply_tone = |mut img: GrayImg| -> GrayImg {
                if (g_exp - 1.0).abs() > 1e-4 || (c_exp - 1.0).abs() > 1e-4 {
                    img.data.par_iter_mut().for_each(|v| {
                        let lum = (1.0 - v.clamp(0.0, 1.0)).powf(g_exp);
                        let shaped = thermal::contrast_shape(lum, c_exp);
                        *v = (1.0 - shaped).clamp(0.0, 1.0);
                    });
                }
                img
            };

            if let Some(acc) = *accent_color {
                let (prim_raw, acc_raw) = letterpress::separate_plates(src, Some(acc));
                state.plates.push(Plate {
                    name: name.clone(),
                    color: *color,
                    coverage: apply_tone(prim_raw),
                    opacity: 1.0,
                    density: density.max(0.05),
                    density_mod: None,
                    unscreened: false,
                });
                let aname = accent_name
                    .clone()
                    .unwrap_or_else(|| "accent".to_string());
                state.plates.push(Plate {
                    name: aname,
                    color: acc,
                    coverage: apply_tone(acc_raw),
                    opacity: 1.0,
                    density: density.max(0.05),
                    density_mod: None,
                    unscreened: false,
                });
                state
                    .notes
                    .push(format!("separate: luminance ({name} + accent)"));
            } else {
                let lum = artwork_luminance(src);
                let data: Vec<f32> = lum
                    .data
                    .par_iter()
                    .map(|&l| {
                        let lg = l.clamp(0.0, 1.0).powf(g_exp);
                        let shaped = thermal::contrast_shape(lg, c_exp);
                        (1.0 - shaped).clamp(0.0, 1.0)
                    })
                    .collect();
                state.plates.push(Plate {
                    name: name.clone(),
                    color: *color,
                    coverage: GrayImg { w, h, data },
                    opacity: 1.0,
                    density: density.max(0.05),
                    density_mod: None,
                    unscreened: false,
                });
                state.notes.push(format!("separate: luminance ({name})"));
            }
        }
    }
}

// ============================================================================
// 3. Screen
// ============================================================================

fn plate_targeted_for_screen(plate: &Plate, filter: &Option<Vec<String>>) -> bool {
    match filter {
        Some(names) => names.iter().any(|n| n == &plate.name),
        None => !plate.unscreened,
    }
}

fn upsample_dithered_dots(
    dots: &[f32],
    gw: usize,
    gh: usize,
    w: usize,
    h: usize,
    dot_px: f32,
) -> GrayImg {
    if w == 0 || h == 0 || gw == 0 || gh == 0 {
        return GrayImg::zeros(w, h);
    }
    let scale_x = gw as f32 / w as f32;
    let scale_y = gh as f32 / h as f32;
    let multi_px = dot_px > 1.15;

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let gy_f = (y as f32 + 0.5) * scale_y;
            let gy = (gy_f.floor() as usize).min(gh - 1);
            let fy = (gy_f - gy as f32).clamp(0.0, 1.0);
            let dy = (fy - 0.5).abs() * 2.0;
            let ny = if fy < 0.5 {
                gy.saturating_sub(1)
            } else {
                (gy + 1).min(gh - 1)
            };
            let has_ny = ny != gy;

            let drow = &dots[gy * gw..(gy + 1) * gw];
            let ndrow = &dots[ny * gw..(ny + 1) * gw];

            for (x, slot) in dst_row.iter_mut().enumerate() {
                let gx_f = (x as f32 + 0.5) * scale_x;
                let gx = (gx_f.floor() as usize).min(gw - 1);
                let fx = (gx_f - gx as f32).clamp(0.0, 1.0);
                let dx = (fx - 0.5).abs() * 2.0;
                let nx = if fx < 0.5 {
                    gx.saturating_sub(1)
                } else {
                    (gx + 1).min(gw - 1)
                };
                let has_nx = nx != gx;

                let d_cur = drow[gx];
                let d_hx = if has_nx { drow[nx] } else { 0.0 };
                let d_vy = if has_ny { ndrow[gx] } else { 0.0 };
                let d_diag = if has_nx && has_ny { ndrow[nx] } else { 0.0 };

                if d_cur > 0.02 {
                    if multi_px {
                        let r4 = (dx * dx * dx * dx + dy * dy * dy * dy).sqrt().sqrt();
                        let isolated =
                            (1.0 - ((r4 - 0.72) / 0.42).clamp(0.0, 1.0)) * 0.16 + 0.84;
                        let bridge =
                            (0.55 * d_hx * dx + 0.55 * d_vy * dy + 0.25 * d_diag * dx * dy)
                                .clamp(0.0, 1.0);
                        *slot = (isolated + (1.0 - isolated) * bridge).clamp(0.0, 1.0);
                    } else {
                        *slot = 1.0;
                    }
                } else if multi_px {
                    let bleed =
                        d_hx * (dx * dx) * 0.16 + d_vy * (dy * dy) * 0.16 + d_diag * (dx * dy) * 0.08;
                    *slot = bleed.clamp(0.0, 0.40);
                } else {
                    *slot = 0.0;
                }
            }
        });

    GrayImg { w, h, data: out }
}

fn exec_screen(state: &mut SheetState, step: &ScreenStep, seed: i64) -> Result<()> {
    validate_screen_method(&step.method)?;
    let mut touched = 0usize;
    let dpi = state.dpi;
    let ppmm = state.ppmm;

    for (idx, plate) in state.plates.iter_mut().enumerate() {
        if !plate_targeted_for_screen(plate, &step.plates) {
            continue;
        }
        touched += 1;
        let (w, h) = (plate.coverage.w, plate.coverage.h);
        if w == 0 || h == 0 {
            continue;
        }

        match &step.method {
            ScreenMethod::AmHalftone {
                lpi,
                dot_shape,
                angle,
                angles,
                dot_gain,
                gain_compensation,
                dot_roughness_um,
                min_dot,
                shadow_plug,
            } => {
                let mut cov = plate.coverage.clone();
                if dot_gain.abs() > 1e-5 {
                    if *gain_compensation > 1e-5 && (*gain_compensation - 1.0).abs() > 1e-5 {
                        let comp = compensate_gain(&cov, *dot_gain, *gain_compensation);
                        cov = dot_gain_curve(&comp, *dot_gain);
                    } else if *gain_compensation <= 1e-5 {
                        cov = dot_gain_curve(&cov, *dot_gain);
                    }
                }
                let angle_deg = angles
                    .get(&plate.name)
                    .copied()
                    .or(*angle)
                    .unwrap_or_else(|| default_plate_angle(&plate.name, idx));
                let period_px = dpi / lpi.max(1.0);
                let opts = ScreenOpts {
                    period_px,
                    angle_deg,
                    shape: dot_shape,
                    screening: "am",
                    seed,
                    ink: &plate.name,
                    roughness_px: *dot_roughness_um / 1000.0 * ppmm,
                    min_dot: *min_dot,
                    plug: *shadow_plug,
                    ..Default::default()
                };
                plate.coverage = screen(&cov, &opts);
            }
            ScreenMethod::StochasticGrain { grain, lpi } => {
                let tmp_drum = RisoDrum {
                    name: plate.name.clone(),
                    color: plate.color,
                    angle: default_plate_angle(&plate.name, idx),
                    lpi: lpi.max(1.0),
                    density: plate.density,
                    misregistration_um: [0.0, 0.0],
                    grain: grain.clamp(0.0, 1.0),
                };
                let ink_grain = (grain.clamp(0.0, 1.0) * 0.65).clamp(0.0, 1.0);
                plate.coverage =
                    riso::screen_riso_grain(&plate.coverage, &tmp_drum, idx, dpi, ink_grain, seed);
            }
            ScreenMethod::Dither {
                algorithm,
                dot_px,
                contrast,
            } => {
                let c_exp = contrast.clamp(0.35, 4.0);
                // dither_1bit expects luminance (1.0 - coverage) and returns burned ink (1.0 = ink)
                let lum_shaped = GrayImg {
                    w,
                    h,
                    data: plate
                        .coverage
                        .data
                        .par_iter()
                        .map(|&cov| thermal::contrast_shape(1.0 - cov.clamp(0.0, 1.0), c_exp))
                        .collect(),
                };
                let dot = dot_px.clamp(1.0, 8.0);
                let gw = ((w as f32 / dot).round() as usize).max(1);
                let gh = ((h as f32 / dot).round() as usize).max(1);
                let grid = resize_cov(&lum_shaped, gw, gh);
                let dots = thermal::dither_1bit(&grid, algorithm);
                plate.coverage = upsample_dithered_dots(&dots, gw, gh, w, h, dot);
            }
            ScreenMethod::ThresholdCrush {
                contrast,
                gamma,
                threshold,
                midtone_breakup,
            } => {
                let g_exp = gamma.clamp(0.4, 2.5);
                let thr = threshold.clamp(0.15, 0.85);
                let k = (contrast * 1.45).max(1.0);
                let s = k * 2.15;
                let s0 = 1.0 / (1.0 + (s * thr).exp());
                let s1 = 1.0 / (1.0 + (-s * (1.0 - thr)).exp());
                let inv_span = 1.0 / (s1 - s0).max(1e-5);
                let breakup = midtone_breakup.max(0.0);

                let mut rng = rng_for(seed, &format!("screen_crush_{idx}_{}", plate.name));
                let fg = smooth_noise(h, w, 0.55, (1.0, 1.0), &mut rng);
                let mg = smooth_noise(h, w, 1.8, (1.0, 1.0), &mut rng);

                plate
                    .coverage
                    .data
                    .par_iter_mut()
                    .zip(fg.data.par_iter())
                    .zip(mg.data.par_iter())
                    .for_each(|((t, &f), &m)| {
                        let tg = t.clamp(0.0, 1.0).powf(g_exp);
                        let grain = 0.65 * f + 0.35 * m;
                        let mid_band = (4.0 * tg * (1.0 - tg)).max(0.0).sqrt();
                        let perturbed = (tg + breakup * 0.35 * grain * mid_band).clamp(0.0, 1.0);
                        *t = xerox::s_curve_contrast(perturbed, thr, s, s0, inv_span);
                    });
            }
            ScreenMethod::Flat {
                threshold,
                softness,
            } => {
                if let Some(thr) = *threshold {
                    let soft = softness.max(0.0);
                    plate.coverage.data.par_iter_mut().for_each(|v| {
                        let c = v.clamp(0.0, 1.0);
                        *v = if soft <= 1e-6 {
                            if c >= thr {
                                1.0
                            } else {
                                0.0
                            }
                        } else {
                            smoothstep(thr - soft, thr + soft, c)
                        };
                    });
                }
            }
        }
    }

    let method_name = match &step.method {
        ScreenMethod::AmHalftone { .. } => "am_halftone",
        ScreenMethod::StochasticGrain { .. } => "stochastic_grain",
        ScreenMethod::Dither { .. } => "dither",
        ScreenMethod::ThresholdCrush { .. } => "threshold_crush",
        ScreenMethod::Flat { .. } => "flat",
    };
    state
        .notes
        .push(format!("screen: {method_name} ({touched} plate(s))"));
    Ok(())
}

// ============================================================================
// 4. Transfer
// ============================================================================

fn plate_targeted_for_transfer(plate: &Plate, filter: &Option<Vec<String>>) -> bool {
    match filter {
        Some(names) => names.iter().any(|n| n == &plate.name),
        None => true,
    }
}

fn multiply_density_mod(plate: &mut Plate, mult: &[f32]) {
    let (w, h) = (plate.coverage.w, plate.coverage.h);
    match plate.density_mod {
        Some(ref mut dm) => {
            dm.data
                .par_iter_mut()
                .zip(mult.par_iter())
                .for_each(|(d, &m)| {
                    *d = (*d * m).clamp(0.10, 3.0);
                });
        }
        None => {
            let data: Vec<f32> = mult.par_iter().map(|&m| m.clamp(0.10, 3.0)).collect();
            plate.density_mod = Some(GrayImg { w, h, data });
        }
    }
}

fn apply_transfer_mesh_tooth(
    plate: &mut Plate,
    spec: &MeshToothSpec,
    plate_idx: usize,
    dpi: f32,
    ppmm: f32,
    seed: i64,
) {
    let (w, h) = (plate.coverage.w, plate.coverage.h);
    if w == 0 || h == 0 || !plate.coverage.any_nonzero() {
        return;
    }
    plate.coverage = screenprint::apply_mesh_edge_tooth(
        &plate.coverage,
        spec.lpi,
        spec.roughness,
        dpi,
        plate_idx,
        seed,
    );
    let streak_amt = spec.squeegee_streaks.clamp(0.0, 1.0);
    if streak_amt > 1e-4 {
        let streak = screenprint::squeegee_streak_field(
            h,
            w,
            spec.squeegee_angle_deg,
            ppmm,
            plate_idx,
            seed,
        );
        let mut trng = rng_for(seed, &format!("transfer_tooth_{plate_idx}"));
        let tooth = smooth_noise(h, w, (0.12 * ppmm).max(0.55), (1.0, 1.0), &mut trng);

        let mut d_mult = vec![1.0f32; w * h];
        plate
            .coverage
            .data
            .par_iter_mut()
            .zip(d_mult.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (cov, dm))| {
                let m = *cov;
                if m <= 1e-4 {
                    return;
                }
                let st = streak.data[idx];
                let tt = tooth.data[idx];
                let pinhole = if st < -0.55 && tt < -0.75 {
                    ((-0.55 - st) * (-0.75 - tt) * streak_amt * 0.22).clamp(0.0, 0.32)
                } else {
                    0.0
                };
                let sq_cov = (1.0 - pinhole + streak_amt * 0.03 * st).clamp(0.68, 1.0);
                *cov = (m * sq_cov).clamp(0.0, 1.0);
                *dm = (1.0 + streak_amt * 0.14 * st).clamp(0.72, 1.28);
            });
        multiply_density_mod(plate, &d_mult);
    }
}

fn apply_transfer_ink_bleed(
    plate: &mut Plate,
    spec: &InkBleedSpec,
    plate_idx: usize,
    ppmm: f32,
    seed: i64,
) {
    let (w, h) = (plate.coverage.w, plate.coverage.h);
    if w == 0 || h == 0 || !plate.coverage.any_nonzero() {
        return;
    }
    let bleed_px = (spec.bleed_um.clamp(0.0, 2000.0) / 1000.0 * ppmm).max(0.0);
    let wick_amt = spec.fiber_wick.max(0.0);
    let rough_px = (spec.edge_roughness_um.clamp(0.0, 500.0) / 1000.0 * ppmm).max(0.0);
    if bleed_px <= 1e-4 && wick_amt <= 1e-4 && rough_px <= 1e-4 {
        return;
    }

    let mut rng = rng_for(seed, &format!("transfer_bleed_{plate_idx}_{}", plate.name));

    let sig1 = (bleed_px * 0.55).max(0.45);
    let sig2 = (bleed_px * 1.65).max(1.1);
    let core = letterpress::fast_blur_gray(&plate.coverage, sig1);
    let halo = letterpress::fast_blur_gray(&plate.coverage, sig2);

    let (wick_coarse, wick_fine) = if wick_amt > 1e-4 {
        (
            Some(smooth_noise(
                h,
                w,
                (0.35 * ppmm).max(1.1),
                (0.55, 1.92),
                &mut rng,
            )),
            Some(smooth_noise(
                h,
                w,
                (0.12 * ppmm).max(0.65),
                (0.55, 1.92),
                &mut rng,
            )),
        )
    } else {
        (None, None)
    };

    let edge_n = if rough_px > 1e-4 {
        Some(smooth_noise(
            h,
            w,
            (0.07 * ppmm).max(0.55),
            (1.0, 1.0),
            &mut rng,
        ))
    } else {
        None
    };
    let rough_amp = (rough_px * 0.35).clamp(0.0, 0.25);

    let data: Vec<f32> = (0..(w * h))
        .into_par_iter()
        .map(|idx| {
            let c_core = core.data[idx];
            let c_halo = halo.data[idx];
            if c_core <= 1e-5 && c_halo <= 1e-5 {
                return 0.0;
            }
            let wick_n = match (&wick_coarse, &wick_fine) {
                (Some(wc), Some(wf)) => {
                    (0.60 * wc.data[idx] + 0.40 * wf.data[idx]).clamp(-1.8, 1.8)
                }
                _ => 0.0,
            };
            let edge_zone = (c_halo - 0.85 * c_core).max(0.0);
            let wick_weight = (edge_zone + 0.06 * c_core).min(c_halo);
            let mut cov = (0.72 * c_core
                + 0.34 * c_halo
                + 0.34 * wick_weight * wick_amt * 0.65 * wick_n)
                .clamp(0.0, 1.0);
            if let Some(ref en) = edge_n {
                let edge_band = (4.0 * cov * (1.0 - cov)).clamp(0.0, 1.0);
                cov = (cov + en.data[idx] * rough_amp * edge_band).clamp(0.0, 1.0);
            }
            cov
        })
        .collect();

    plate.coverage = GrayImg { w, h, data };
}

fn apply_transfer_squash_halo(
    plate: &mut Plate,
    spec: &SquashHaloSpec,
    plate_idx: usize,
    ppmm: f32,
    seed: i64,
) {
    let (w, h) = (plate.coverage.w, plate.coverage.h);
    let sq = spec.strength.clamp(0.0, 1.5);
    if w == 0 || h == 0 || sq <= 1e-4 || !plate.coverage.any_nonzero() {
        return;
    }

    let mut rng = rng_for(seed, &format!("transfer_squash_{plate_idx}_{}", plate.name));
    let edge_noise = smooth_noise(h, w, (0.08 * ppmm).max(0.8), (1.0, 1.0), &mut rng);

    let spread_sig = (0.015 * ppmm * sq).clamp(0.0, 1.2);
    let cov_ink: GrayImg = if spread_sig > 0.10 {
        let sp = gaussian_filter_gray(&plate.coverage, spread_sig, spread_sig, BorderMode::Reflect);
        let gain = 0.82 + 0.18 * sq.min(1.0);
        let data = plate
            .coverage
            .data
            .par_iter()
            .zip(sp.data.par_iter())
            .zip(edge_noise.data.par_iter())
            .map(|((&c, &s), &en)| {
                let base = c.max(s * gain);
                let edge_band = (4.0 * base * (1.0 - base)).max(0.0);
                (base + 0.045 * sq * en * edge_band).clamp(0.0, 1.0)
            })
            .collect();
        GrayImg { w, h, data }
    } else {
        plate.coverage.clone()
    };

    let rim_sig = (spec.rim_width_um.clamp(5.0, 500.0) / 1000.0 * ppmm).max(0.8);
    let inner = gaussian_filter_gray(&cov_ink, rim_sig, rim_sig, BorderMode::Reflect);

    let d_mult: Vec<f32> = cov_ink
        .data
        .par_iter()
        .zip(inner.data.par_iter())
        .map(|(&c, &inn)| {
            if c <= 1e-5 {
                return 1.0;
            }
            let rim = (c - 0.65 * inn).clamp(0.0, 1.0);
            let solid_interior = ((inn - 0.50) / 0.50).clamp(0.0, 1.0) * c;
            (1.0 - 0.18 * sq * solid_interior + 0.55 * sq * rim).clamp(0.40, 2.50)
        })
        .collect();

    plate.coverage = cov_ink;
    multiply_density_mod(plate, &d_mult);
}

fn apply_transfer_woodgrain(
    plate: &mut Plate,
    spec: &WoodgrainSpec,
    wood_mask: &GrayImg,
) {
    let (w, h) = (plate.coverage.w, plate.coverage.h);
    let wg = spec.strength.clamp(0.0, 1.5);
    if w == 0 || h == 0 || wg <= 1e-4 || !plate.coverage.any_nonzero() {
        return;
    }

    let solid_sig = (spec.min_area_px.max(1.0).sqrt() * 0.45).clamp(1.2, 16.0);
    let solid_mask = letterpress::fast_blur_gray(&plate.coverage, solid_sig);

    let mut d_mult = vec![1.0f32; w * h];
    plate
        .coverage
        .data
        .par_iter_mut()
        .zip(d_mult.par_iter_mut())
        .enumerate()
        .for_each(|(i, (cov, dm))| {
            let c = *cov;
            if c <= 1e-5 {
                return;
            }
            let w_solid = ((solid_mask.data[i] - 0.45) / 0.40).clamp(0.0, 1.0);
            if w_solid > 0.0 {
                let pore = wood_mask.data[i] * w_solid * wg;
                *cov = (c * (1.0 - 0.40 * pore)).clamp(0.0, 1.0);
                *dm = (1.0 - 0.28 * pore).clamp(0.25, 1.0);
            }
        });
    multiply_density_mod(plate, &d_mult);
}

fn apply_transfer_misregister(
    plate: &mut Plate,
    spec: &MisregisterSpec,
    ppmm: f32,
    seed: i64,
) {
    let [mx, my] = spec
        .offsets_um
        .get(&plate.name)
        .copied()
        .or_else(|| {
            if plate.name == "K_keyline" {
                spec.offsets_um.get("K").copied()
            } else {
                None
            }
        })
        .or(spec.offset_um)
        .unwrap_or([0.0, 0.0]);

    let (jx, jy) = if spec.jitter_um > 0.0 {
        let key_name = if plate.name == "K_keyline" {
            "K"
        } else {
            plate.name.as_str()
        };
        let mut jrng = rng_for(seed, &format!("transfer_jitter_{key_name}"));
        (
            jrng.gen_range(-1.0_f32..=1.0_f32) * spec.jitter_um,
            jrng.gen_range(-1.0_f32..=1.0_f32) * spec.jitter_um,
        )
    } else {
        (0.0, 0.0)
    };

    let dx = (mx + jx) / 1000.0 * ppmm;
    let dy = (my + jy) / 1000.0 * ppmm;
    if dx.abs() >= 1e-3 || dy.abs() >= 1e-3 {
        plate.coverage = shift_gray(&plate.coverage, dx, dy, BorderMode::Constant(0.0));
        if let Some(ref dm) = plate.density_mod {
            plate.density_mod = Some(shift_gray(dm, dx, dy, BorderMode::Constant(1.0)));
        }
    }
}

fn exec_transfer(state: &mut SheetState, step: &TransferStep, seed: i64) {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    let dpi = state.dpi;
    let ppmm = state.ppmm;

    let wood_mask = step.woodgrain.as_ref().and_then(|wg| {
        if wg.strength > 1e-4 && w > 0 && h > 0 {
            let mut rng = rng_for(seed, "transfer_woodgrain");
            Some(letterpress::build_woodgrain_mask(
                h,
                w,
                ppmm,
                wg.angle_deg,
                &mut rng,
            ))
        } else {
            None
        }
    });

    let mut touched = 0usize;
    for (idx, plate) in state.plates.iter_mut().enumerate() {
        if !plate_targeted_for_transfer(plate, &step.plates) {
            continue;
        }
        touched += 1;

        if let Some(ref mt) = step.mesh_tooth {
            apply_transfer_mesh_tooth(plate, mt, idx, dpi, ppmm, seed);
        }
        if let Some(ref ib) = step.ink_bleed {
            apply_transfer_ink_bleed(plate, ib, idx, ppmm, seed);
        }
        if let Some(ref sh) = step.squash_halo {
            apply_transfer_squash_halo(plate, sh, idx, ppmm, seed);
        }
        if let (Some(ref wg), Some(ref wm)) = (&step.woodgrain, &wood_mask) {
            apply_transfer_woodgrain(plate, wg, wm);
        }
        if let Some(ref mr) = step.misregister {
            apply_transfer_misregister(plate, mr, ppmm, seed);
        }
    }

    let mut applied = Vec::new();
    if step.mesh_tooth.is_some() {
        applied.push("mesh_tooth");
    }
    if step.ink_bleed.is_some() {
        applied.push("ink_bleed");
    }
    if step.squash_halo.is_some() {
        applied.push("squash_halo");
    }
    if step.woodgrain.is_some() {
        applied.push("woodgrain");
    }
    if step.misregister.is_some() {
        applied.push("misregister");
    }
    state.notes.push(format!(
        "transfer: [{}] ({touched} plate(s))",
        applied.join(", ")
    ));
}

// ============================================================================
// 5. Deposit
// ============================================================================

fn exec_deposit(state: &mut SheetState, step: &DepositStep, seed: i64) {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    let n_plates = state.plates.len();
    if w == 0 || h == 0 || n_plates == 0 {
        if step.clear_plates {
            state.plates.clear();
        }
        return;
    }

    sync_scanned_to_linear(state);
    let ppmm = state.ppmm;

    match &step.mode {
        DepositMode::Translucent {
            overprint_multiply,
            ink_grain,
            trapping,
        } => {
            const EXP_LUT_N: usize = 1024;
            const EXP_LUT_MAX: f32 = 3.0;
            const EXP_LUT_SCALE: f32 = (EXP_LUT_N as f32) / EXP_LUT_MAX;

            let om = overprint_multiply.clamp(0.0, 1.0);
            let grain_amt = ink_grain.clamp(0.0, 1.0);
            let use_trap = *trapping > 1e-5;
            let trap_eff = trapping.clamp(0.05, 1.0);
            let mut wet_ink = if use_trap {
                vec![0.0f32; w * h]
            } else {
                Vec::new()
            };
            let mut rng = rng_for(seed, "deposit_translucent");

            for plate in &state.plates {
                if !plate.coverage.any_nonzero() {
                    continue;
                }
                let t_base = ink_transmittance(plate.color);
                let ln_t = [t_base[0].ln(), t_base[1].ln(), t_base[2].ln()];
                let mut exp_lut = [[0.0f32; 3]; EXP_LUT_N + 1];
                for (i, slot) in exp_lut.iter_mut().enumerate() {
                    let d_val = (i as f64) * (EXP_LUT_MAX as f64 / EXP_LUT_N as f64);
                    slot[0] = (ln_t[0] as f64 * d_val).exp() as f32;
                    slot[1] = (ln_t[1] as f64 * d_val).exp() as f32;
                    slot[2] = (ln_t[2] as f64 * d_val).exp() as f32;
                }

                let m_grain = if grain_amt > 1e-4 {
                    Some(smooth_noise(
                        h,
                        w,
                        (0.09 * ppmm).max(0.55),
                        (1.0, 1.0),
                        &mut rng,
                    ))
                } else {
                    None
                };

                let base_dens = plate.density.max(0.05);
                let opacity = plate.opacity.clamp(0.0, 1.0);
                let dm = plate.density_mod.as_ref();

                if use_trap {
                    state
                        .sheet_lin
                        .data
                        .par_chunks_exact_mut(3)
                        .zip(wet_ink.par_iter_mut())
                        .enumerate()
                        .for_each(|(idx, (px, wet_slot))| {
                            let raw_cov = plate.coverage.data[idx].clamp(0.0, 1.0) * opacity;
                            if raw_cov <= 1e-5 {
                                return;
                            }
                            let prev_wet = (*wet_slot).clamp(0.0, 1.0);
                            let cv = (raw_cov * (1.0 - (1.0 - trap_eff) * prev_wet)).clamp(0.0, 1.0);
                            *wet_slot = (*wet_slot + cv * 0.85).min(1.5);

                            let mut dens = base_dens;
                            if let Some(dm_img) = dm {
                                dens *= dm_img.data[idx];
                            }
                            if let Some(ref mg) = m_grain {
                                dens *= (1.0 + grain_amt * 0.55 * mg.data[idx]).clamp(0.45, 1.65);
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
                            }
                        });
                } else {
                    state
                        .sheet_lin
                        .data
                        .par_chunks_exact_mut(3)
                        .enumerate()
                        .for_each(|(idx, px)| {
                            let cv = plate.coverage.data[idx].clamp(0.0, 1.0) * opacity;
                            if cv <= 1e-5 {
                                return;
                            }
                            let mut dens = base_dens;
                            if let Some(dm_img) = dm {
                                dens *= dm_img.data[idx];
                            }
                            if let Some(ref mg) = m_grain {
                                dens *= (1.0 + grain_amt * 0.55 * mg.data[idx]).clamp(0.45, 1.65);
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
                            }
                        });
                }
            }

            state
                .notes
                .push(format!("deposit: translucent ({n_plates} plate(s))"));
        }
        DepositMode::Opaque {
            ink_thickness,
            light_angle_deg,
            paper_tooth,
        } => {
            let thickness = ink_thickness.clamp(0.0, 1.0);
            let tooth_amt = paper_tooth.clamp(0.0, 1.0);
            let rad = light_angle_deg.to_radians();
            let lx = rad.cos();
            let ly = -rad.sin();

            for (j, plate) in state.plates.iter().enumerate() {
                if !plate.coverage.any_nonzero() {
                    continue;
                }
                let mut trng = rng_for(seed, &format!("deposit_opaque_tooth_{j}"));
                let tooth = if tooth_amt > 1e-4 {
                    Some(smooth_noise(
                        h,
                        w,
                        (0.12 * ppmm).max(0.55),
                        (1.0, 1.0),
                        &mut trng,
                    ))
                } else {
                    None
                };

                let ink_lin = srgb_to_linear_rgb(plate.color);
                let opacity = plate.opacity.clamp(0.0, 1.0);
                let mask = &plate.coverage;
                let dm = plate.density_mod.as_ref();

                state
                    .sheet_lin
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
                                let tt = tooth.as_ref().map(|t| t.data[idx]).unwrap_or(0.0);
                                let dm_v = dm.map(|d| d.data[idx]).unwrap_or(1.0);
                                let ink_mod = (1.0 + tooth_amt * 0.28 * tt)
                                    .clamp(0.84, 1.16)
                                    / dm_v.clamp(0.75, 1.35);
                                let pinhole = if tooth_amt > 0.0 && tt < -1.15 {
                                    ((-1.15 - tt) * tooth_amt * 0.45).clamp(0.0, 0.35)
                                } else {
                                    0.0
                                };
                                let alpha_eff = (m * opacity * (1.0 - pinhole)).clamp(0.0, 1.0);
                                let inv_a = 1.0 - alpha_eff;

                                for ch in 0..3 {
                                    let ink_c = (ink_lin[ch] * ink_mod).clamp(0.0, 1.0);
                                    out_row[p + ch] = (out_row[p + ch] * inv_a + ink_c * alpha_eff)
                                        .clamp(0.0, 1.0);
                                }
                            }

                            if thickness > 0.0 && bevel.abs() > 0.04 {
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

            state
                .notes
                .push(format!("deposit: opaque ({n_plates} plate(s))"));
        }
        DepositMode::DebossRelief {
            depth,
            width_um,
            light_angle_deg,
            plate_pressure_var,
        } => {
            let mut rng = rng_for(seed, "deposit_deboss");
            let pressure_mult: Vec<f32> = if *plate_pressure_var > 1e-4 {
                let p_noise = smooth_noise(h, w, (35.0 * ppmm).max(8.0), (1.0, 1.0), &mut rng);
                let pv = *plate_pressure_var;
                p_noise
                    .data
                    .par_iter()
                    .map(|&v| (1.0 + pv * 0.35 * v).clamp(0.55, 1.35))
                    .collect()
            } else {
                vec![1.0f32; w * h]
            };

            let mut press_data = vec![0.0f32; w * h];

            for plate in &state.plates {
                if !plate.coverage.any_nonzero() {
                    continue;
                }
                let t_rgb = ink_transmittance(plate.color);
                let ln_t = [t_rgb[0].ln(), t_rgb[1].ln(), t_rgb[2].ln()];
                let base_dens = plate.density.max(0.05);
                let opacity = plate.opacity.clamp(0.0, 1.0);
                let dm = plate.density_mod.as_ref();

                state
                    .sheet_lin
                    .data
                    .par_chunks_exact_mut(3)
                    .zip(press_data.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (px, pm_slot))| {
                        let c = plate.coverage.data[i].clamp(0.0, 1.0) * opacity;
                        if c <= 1e-5 {
                            return;
                        }
                        let pm = pressure_mult[i];
                        let press_v = (c * pm).clamp(0.0, 1.25);
                        if press_v > *pm_slot {
                            *pm_slot = press_v;
                        }
                        let mut dens = base_dens * pm;
                        if let Some(dm_img) = dm {
                            dens *= dm_img.data[i];
                        }
                        dens = dens.clamp(0.10, 2.8);
                        let tm0 = (ln_t[0] * dens).exp();
                        let tm1 = (ln_t[1] * dens).exp();
                        let tm2 = (ln_t[2] * dens).exp();
                        px[0] = (px[0] * (1.0 - c * (1.0 - tm0))).clamp(0.0, 1.0);
                        px[1] = (px[1] * (1.0 - c * (1.0 - tm1))).clamp(0.0, 1.0);
                        px[2] = (px[2] * (1.0 - c * (1.0 - tm2))).clamp(0.0, 1.0);
                    });
            }

            let press_mask = GrayImg {
                w,
                h,
                data: press_data,
            };

            // Accumulate into state.relief_mask
            match state.relief_mask {
                Some(ref mut existing) => {
                    existing
                        .data
                        .par_iter_mut()
                        .zip(press_mask.data.par_iter())
                        .for_each(|(dst, &v)| {
                            if v > *dst {
                                *dst = v;
                            }
                        });
                }
                None => {
                    state.relief_mask = Some(press_mask.clone());
                }
            }

            letterpress::apply_deboss_relief(
                &mut state.sheet_lin,
                &press_mask,
                *depth,
                *width_um,
                *light_angle_deg,
                ppmm,
            );

            state.notes.push(format!(
                "deposit: deboss_relief (depth={depth:.2}, {n_plates} plate(s))"
            ));
        }
    }

    if step.clear_plates {
        state.plates.clear();
    }
}

// ============================================================================
// 6. SheetFx
// ============================================================================

fn exec_sheet_fx(state: &mut SheetState, step: &SheetFxStep, seed: i64) {
    if let Some(ref fx) = step.dye_bleed {
        exec_fx_dye_bleed(state, fx, seed);
    }
    if let Some(ref fx) = step.spirit_fade {
        exec_fx_spirit_fade(state, fx, seed);
    }
    if let Some(ref fx) = step.roller_marks {
        exec_fx_roller_marks(state, fx, seed);
    }
    if let Some(ref fx) = step.thermal_head {
        exec_fx_thermal_head(state, fx, seed);
    }
    if let Some(ref fx) = step.deboss_sheet {
        exec_fx_deboss_sheet(state, fx);
    }
    if let Some(ref fx) = step.xerox_copy {
        exec_fx_xerox_copy(state, fx, seed);
    }
    if let Some(ref fx) = step.scan {
        exec_fx_scan(state, fx, seed);
    }
}

fn exec_fx_roller_marks(state: &mut SheetState, fx: &RollerMarksFx, seed: i64) {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    if w == 0 || h == 0 || (fx.strength <= 0.0 && fx.smudge <= 0.0) {
        return;
    }
    sync_scanned_to_linear(state);

    let pw = effective_substrate_lin(state);
    let n = w * h;
    let mut total_ink = vec![0.0f32; n];
    let mut tint_rgb = vec![[0.2f32; 3]; n];

    total_ink
        .par_iter_mut()
        .zip(tint_rgb.par_iter_mut())
        .zip(state.sheet_lin.data.par_chunks_exact(3))
        .for_each(|((tot, tint), px)| {
            let rr = (px[0] / pw[0]).clamp(0.0, 1.0);
            let rg = (px[1] / pw[1]).clamp(0.0, 1.0);
            let rb = (px[2] / pw[2]).clamp(0.0, 1.0);
            let dark = (1.0 - luminance_rgb([rr, rg, rb])).clamp(0.0, 1.0);
            *tot = (dark * 1.35).clamp(0.0, 1.5);
            *tint = [
                rr.clamp(0.02, 0.98),
                rg.clamp(0.02, 0.98),
                rb.clamp(0.02, 0.98),
            ];
        });

    if fx.smudge > 0.0 {
        riso::apply_soy_smudge(
            &mut state.sheet_lin,
            &total_ink,
            &tint_rgb,
            fx.smudge,
            state.ppmm,
            seed,
        );
    }
    if fx.strength > 0.0 {
        riso::apply_roller_marks(
            &mut state.sheet_lin,
            &total_ink,
            &tint_rgb,
            fx.strength,
            state.ppmm,
            seed,
        );
    }
    state.notes.push(format!(
        "sheet_fx: roller_marks (strength={:.2}, smudge={:.2})",
        fx.strength, fx.smudge
    ));
}

fn exec_fx_spirit_fade(state: &mut SheetState, fx: &SpiritFadeFx, seed: i64) {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    let spirit_fade = fx.fade.max(0.0);
    let edge_washout = if !state.block {
        fx.edge_washout.max(0.0)
    } else {
        0.0
    };
    if w == 0 || h == 0 || (spirit_fade <= 1e-4 && edge_washout <= 1e-4) {
        return;
    }
    sync_scanned_to_linear(state);

    let pw = effective_substrate_lin(state);
    let mut rng = rng_for(seed, "fx_spirit_fade");

    let fade_2d = smooth_noise(h, w, (30.0 * state.ppmm).max(8.0), (1.0, 1.0), &mut rng);
    let band_x: Vec<f32> = {
        let mut raw_x = vec![0.0f32; w];
        for v in &mut raw_x {
            *v = rand_normal(&mut rng);
        }
        let sm = gaussian_filter_1d(&raw_x, (6.0 * state.ppmm).max(3.0), BorderMode::Reflect);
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

    let decay_px = (12.0 * state.ppmm).min(0.25 * w.min(h) as f32).max(2.0);
    let inv_decay = 1.0 / decay_px;
    let inv_h = 1.0 / (h.max(1) as f32);

    state
        .sheet_lin
        .data
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let row_off = y * w;
            let y_frac = y as f32 * inv_h;
            let dy_edge = y.min(h - 1 - y) as f32;
            for (x, &bx) in band_x.iter().enumerate() {
                let idx = row_off + x;
                let p = x * 3;
                let rr = (row[p] / pw[0]).clamp(1e-4, 1.2);
                let rg = (row[p + 1] / pw[1]).clamp(1e-4, 1.2);
                let rb = (row[p + 2] / pw[2]).clamp(1e-4, 1.2);
                let min_rel = rr.min(rg).min(rb);
                if min_rel >= 0.995 {
                    continue;
                }

                let f2 = fade_2d.data[idx];
                let fade_field =
                    (0.50 + 0.30 * f2 + 0.14 * bx + 0.12 * (y_frac - 0.5)).clamp(0.0, 1.25);
                let spirit_mult =
                    (1.0 - spirit_fade * (0.45 + 0.55 * fade_field)).clamp(0.25, 1.15);

                let wash_mult = if edge_washout > 1e-4 {
                    let dx_edge = x.min(w - 1 - x) as f32;
                    let dist = dx_edge.min(dy_edge);
                    let edge_f = (-dist * inv_decay).exp();
                    let mod_edge = (edge_f * (1.0 + 0.25 * f2)).clamp(0.0, 1.0);
                    (1.0 - edge_washout * 0.65 * mod_edge).clamp(0.25, 1.0)
                } else {
                    1.0
                };

                let transfer = (spirit_mult * wash_mult).clamp(0.18, 1.15);
                let rels = [rr, rg, rb];
                for ch in 0..3 {
                    if rels[ch] < 1.0 {
                        row[p + ch] = (pw[ch] * rels[ch].powf(transfer)).clamp(0.0, 1.0);
                    }
                }
            }
        });

    state.notes.push(format!(
        "sheet_fx: spirit_fade (fade={:.2}, edge_washout={:.2})",
        fx.fade, fx.edge_washout
    ));
}

fn exec_fx_thermal_head(state: &mut SheetState, fx: &ThermalHeadFx, seed: i64) {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    if w == 0 || h == 0 {
        return;
    }
    let hb = fx.heat_banding.clamp(0.0, 1.5);
    let ns = fx.nozzle_streaks.clamp(0.0, 2.0);
    let fade = fx.fade.clamp(0.0, 0.85);
    if hb <= 1e-4 && ns <= 1e-4 && fade <= 1e-4 {
        return;
    }
    sync_scanned_to_linear(state);

    let pw_safe = effective_substrate_lin(state);
    let dot = fx.dot_px.clamp(1.0, 8.0);
    let gw = ((w as f32 / dot).round() as usize).max(1);
    let gh = ((h as f32 / dot).round() as usize).max(1);
    let mut rng = rng_for(seed, "fx_thermal_head");

    // Compute per-row average ink load on the thermal head pitch for hysteresis
    let scale_y = gh as f32 / h as f32;
    let scale_x = gw as f32 / w as f32;

    let row_heat: Vec<f32> = if hb > 1e-4 {
        let mut row_loads = vec![0.0f32; gh];
        let mut row_counts = vec![0usize; gh];
        for y in 0..h {
            let gy = (((y as f32 + 0.5) * scale_y).floor() as usize).min(gh - 1);
            let row = &state.sheet_lin.data[y * w * 3..(y + 1) * w * 3];
            let mut sum_ink = 0.0f32;
            for x in 0..w {
                let p = x * 3;
                let diff = ((row[p] - pw_safe[0]).abs()
                    + (row[p + 1] - pw_safe[1]).abs()
                    + (row[p + 2] - pw_safe[2]).abs())
                    * (1.0 / 3.0);
                sum_ink += smoothstep(0.05, 0.25, diff);
            }
            row_loads[gy] += sum_ink / (w as f32);
            row_counts[gy] += 1;
        }
        for gy in 0..gh {
            if row_counts[gy] > 0 {
                row_loads[gy] /= row_counts[gy] as f32;
            }
        }

        let mut raw_y = vec![0.0f32; gh];
        for v in &mut raw_y {
            *v = rand_normal(&mut rng);
        }
        let sm_y = gaussian_filter_1d(&raw_y, 2.5, BorderMode::Reflect);
        let mean = sm_y.iter().map(|&v| v as f64).sum::<f64>() / (gh as f64);
        let var = sm_y
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (gh as f64);
        let inv_std = 1.0 / (var.max(1e-8).sqrt() as f32);
        let phase: f32 = rng.gen_range(0.0..std::f32::consts::TAU);

        let mut heat = vec![1.0f32; gh];
        let mut prev_load = 0.0f32;
        for gy in 0..gh {
            let n_val = ((sm_y[gy] - mean as f32) * inv_std).clamp(-2.0, 2.0);
            let ripple = 0.25 * (gy as f32 * 0.92 + phase).sin();
            let hyst = 0.18 * (prev_load - 0.35);
            let line_var = n_val + ripple + hyst;
            heat[gy] = (1.0 + hb * 0.35 * line_var).clamp(0.55, 1.35);
            prev_load = 0.65 * prev_load + 0.35 * row_loads[gy];
        }
        heat
    } else {
        vec![1.0f32; gh]
    };

    let mut col_mult = vec![1.0f32; gw];
    let mut col_ghost = vec![0.0f32; gw];
    if ns > 1e-4 && gw > 4 {
        let count_f = ns * (gw as f32 / 90.0).max(1.5);
        let n_streaks = (count_f.round() as usize).clamp(1, (gw / 8).max(1));
        for _ in 0..n_streaks {
            let cx = rng.gen_range(0..gw);
            if rng.gen::<f32>() < 0.70 {
                // Dead / weak thermal heating element -> white vertical dropout streak through dark ink
                col_mult[cx] = rng.gen_range(0.15..=0.50);
                if cx + 1 < gw && rng.gen::<f32>() < 0.35 {
                    col_mult[cx + 1] = col_mult[cx + 1].min(rng.gen_range(0.72..=0.88));
                }
            } else {
                // Hot / stuck element -> over-burned column + faint ghost line
                col_mult[cx] = rng.gen_range(1.08..=1.22);
                col_ghost[cx] = (rng.gen_range(0.04..=0.10) * ns).clamp(0.0, 0.14);
            }
        }
    }

    let faded_taupe_lin = srgb_to_linear_rgb([0.25, 0.24, 0.22]);
    let eff_fade_dens = (1.0 - 0.25 * fade).clamp(0.45, 1.0);

    state
        .sheet_lin
        .data
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            let gy = (((y as f32 + 0.5) * scale_y).floor() as usize).min(gh - 1);
            let rh = row_heat[gy];
            for x in 0..w {
                let gx = (((x as f32 + 0.5) * scale_x).floor() as usize).min(gw - 1);
                let cm = col_mult[gx];
                let cg = col_ghost[gx];
                let p = x * 3;
                let cur = [out_row[p], out_row[p + 1], out_row[p + 2]];
                let diff = ((cur[0] - pw_safe[0]).abs()
                    + (cur[1] - pw_safe[1]).abs()
                    + (cur[2] - pw_safe[2]).abs())
                    * (1.0 / 3.0);
                // Only printed ink regions receive strong thermal heat banding & dead-nozzle dropouts;
                // bare unprinted substrate (including brown kraft stock) stays clean!
                let ink_mask = smoothstep(0.045, 0.14, diff);

                if ink_mask > 1e-4 {
                    let heat_dens = (rh * cm * eff_fade_dens).clamp(0.08, 1.55);
                    let rr = (cur[0] / pw_safe[0]).clamp(1e-3, 4.0);
                    let rg = (cur[1] / pw_safe[1]).clamp(1e-3, 4.0);
                    let rb = (cur[2] / pw_safe[2]).clamp(1e-3, 4.0);
                    let dark = (1.0 - luminance_rgb([rr.min(1.0), rg.min(1.0), rb.min(1.0)]))
                        .clamp(0.0, 1.0);
                    let rels = [rr, rg, rb];
                    for ch in 0..3 {
                        let mut target = if rels[ch] <= 1.0 {
                            (pw_safe[ch] * rels[ch].powf(heat_dens)).clamp(0.0, 1.0)
                        } else {
                            // Opaque ink lighter than substrate (e.g. cream on kraft): modulate
                            // contrast relative to substrate so cool bands & dead nozzles expose stock.
                            let delta = cur[ch] - pw_safe[ch];
                            (pw_safe[ch] + delta * heat_dens.clamp(0.15, 1.25)).clamp(0.0, 1.0)
                        };
                        if fade > 1e-4 {
                            let lift = fade * 0.40 * dark;
                            target =
                                (target * (1.0 - lift) + faded_taupe_lin[ch] * lift).clamp(0.0, 1.0);
                        }
                        out_row[p + ch] = (cur[ch] * (1.0 - ink_mask) + target * ink_mask).clamp(0.0, 1.0);
                    }
                }
                if cg > 1e-4 {
                    let gm = 1.0 - cg * 0.55;
                    out_row[p] = (out_row[p] * gm).clamp(0.0, 1.0);
                    out_row[p + 1] = (out_row[p + 1] * gm).clamp(0.0, 1.0);
                    out_row[p + 2] = (out_row[p + 2] * gm).clamp(0.0, 1.0);
                }
            }
        });

    state.notes.push(format!(
        "sheet_fx: thermal_head (banding={:.2}, streaks={:.2}, fade={:.2})",
        fx.heat_banding, fx.nozzle_streaks, fx.fade
    ));
}

fn exec_fx_deboss_sheet(state: &mut SheetState, fx: &DebossSheetFx) {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    if w == 0 || h == 0 || fx.depth <= 1e-4 {
        return;
    }
    sync_scanned_to_linear(state);

    let mask: GrayImg = if let Some(ref rel) = state.relief_mask {
        rel.clone()
    } else {
        let pw = effective_substrate_lin(state);
        let data: Vec<f32> = state
            .sheet_lin
            .data
            .par_chunks_exact(3)
            .map(|px| {
                let diff = ((px[0] - pw[0]).abs()
                    + (px[1] - pw[1]).abs()
                    + (px[2] - pw[2]).abs())
                    * (1.0 / 3.0);
                smoothstep(0.06, 0.28, diff)
            })
            .collect();
        GrayImg { w, h, data }
    };

    letterpress::apply_deboss_relief(
        &mut state.sheet_lin,
        &mask,
        fx.depth,
        fx.width_um,
        fx.light_angle_deg,
        state.ppmm,
    );

    state.notes.push(format!(
        "sheet_fx: deboss_sheet (depth={:.2}, angle={:.0}deg)",
        fx.depth, fx.light_angle_deg
    ));
}

fn exec_fx_dye_bleed(state: &mut SheetState, fx: &DyeBleedFx, seed: i64) {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    let bleed_px = (fx.bleed_um.clamp(0.0, 2000.0) / 1000.0 * state.ppmm).max(0.0);
    let wick_amt = fx.fiber_wick.max(0.0);
    if w == 0 || h == 0 || (bleed_px <= 1e-4 && wick_amt <= 1e-4) {
        return;
    }
    sync_scanned_to_linear(state);

    let pw = effective_substrate_lin(state);
    let n = w * h;

    // 1. Extract per-channel ink absorption relative to sheet paper white
    let mut abs_r = vec![0.0f32; n];
    let mut abs_g = vec![0.0f32; n];
    let mut abs_b = vec![0.0f32; n];
    abs_r
        .par_iter_mut()
        .zip(abs_g.par_iter_mut())
        .zip(abs_b.par_iter_mut())
        .zip(state.sheet_lin.data.par_chunks_exact(3))
        .for_each(|(((ar, ag), ab), px)| {
            *ar = (1.0 - (px[0] / pw[0]).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            *ag = (1.0 - (px[1] / pw[1]).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            *ab = (1.0 - (px[2] / pw[2]).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        });

    let abs_imgs = [
        GrayImg { w, h, data: abs_r },
        GrayImg { w, h, data: abs_g },
        GrayImg { w, h, data: abs_b },
    ];

    // 2. Shared anisotropic paper-fiber wicking field (stretched horizontally along paper grain)
    let mut rng = rng_for(seed, "fx_dye_bleed");
    let (wick_coarse, wick_fine) = if wick_amt > 1e-4 {
        (
            Some(smooth_noise(
                h,
                w,
                (0.35 * state.ppmm).max(1.1),
                (0.55, 1.92),
                &mut rng,
            )),
            Some(smooth_noise(
                h,
                w,
                (0.12 * state.ppmm).max(0.65),
                (0.55, 1.92),
                &mut rng,
            )),
        )
    } else {
        (None, None)
    };

    let sig1 = (bleed_px * 0.55).max(0.5);
    let sig2 = (bleed_px * 1.65).max(1.2);

    let bleed_channel = |ch: &GrayImg| -> GrayImg {
        let core = letterpress::fast_blur_gray(ch, sig1);
        let halo = letterpress::fast_blur_gray(ch, sig2);
        let data: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let c_core = core.data[idx];
                let c_halo = halo.data[idx];
                if c_core <= 1e-5 && c_halo <= 1e-5 {
                    return 0.0;
                }
                let wick_n = match (&wick_coarse, &wick_fine) {
                    (Some(wc), Some(wf)) => {
                        (0.60 * wc.data[idx] + 0.40 * wf.data[idx]).clamp(-1.8, 1.8)
                    }
                    _ => 0.0,
                };
                let edge_zone = (c_halo - 0.85 * c_core).max(0.0);
                let wick_weight = (edge_zone + 0.06 * c_core).min(c_halo);
                (0.72 * c_core + 0.34 * c_halo + 0.34 * wick_weight * wick_amt * 0.65 * wick_n)
                    .clamp(0.0, 1.0)
            })
            .collect();
        GrayImg { w, h, data }
    };

    let bled_r = bleed_channel(&abs_imgs[0]);
    let bled_g = bleed_channel(&abs_imgs[1]);
    let bled_b = bleed_channel(&abs_imgs[2]);

    // 3. Re-multiply bled absorption onto local paper estimate (keeps bare paper texture intact)
    state
        .sheet_lin
        .data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, px)| {
            let max_orig = abs_imgs[0].data[i]
                .max(abs_imgs[1].data[i])
                .max(abs_imgs[2].data[i]);
            let bare_w = 1.0 - smoothstep(0.02, 0.20, max_orig);
            let p0 = pw[0] * (1.0 - bare_w) + px[0] * bare_w;
            let p1 = pw[1] * (1.0 - bare_w) + px[1] * bare_w;
            let p2 = pw[2] * (1.0 - bare_w) + px[2] * bare_w;
            px[0] = (p0 * (1.0 - bled_r.data[i])).clamp(0.0, 1.0);
            px[1] = (p1 * (1.0 - bled_g.data[i])).clamp(0.0, 1.0);
            px[2] = (p2 * (1.0 - bled_b.data[i])).clamp(0.0, 1.0);
        });

    state.notes.push(format!(
        "sheet_fx: dye_bleed (bleed={:.0}um, wick={:.2})",
        fx.bleed_um, fx.fiber_wick
    ));
}

fn exec_fx_xerox_copy(state: &mut SheetState, fx: &XeroxCopyFx, seed: i64) {
    let (w, h) = (state.sheet_lin.w, state.sheet_lin.h);
    if w == 0 || h == 0 || fx.generations == 0 {
        return;
    }
    sync_scanned_to_linear(state);

    // 1. Auto-normalize sheet luminance against 95th percentile reflectance so cream/kraft paper
    //    copies as crisp white copy paper instead of muddy grey.
    let n = w * h;
    let srgb_lum = GrayImg {
        w,
        h,
        data: state
            .sheet_lin
            .data
            .par_chunks_exact(3)
            .map(|px| {
                let sr = linear_to_srgb_val(px[0]);
                let sg = linear_to_srgb_val(px[1]);
                let sb = linear_to_srgb_val(px[2]);
                luminance_rgb([sr, sg, sb]).clamp(0.0, 1.0)
            })
            .collect(),
    };
    let p95_lum = estimate_p95_gray(&srgb_lum).clamp(0.25, 1.0);

    let toner_init = GrayImg {
        w,
        h,
        data: srgb_lum
            .data
            .par_iter()
            .map(|&l| (1.0 - (l / p95_lum).clamp(0.0, 1.0)).clamp(0.0, 1.0))
            .collect(),
    };

    // Optional original chromatic ghost normalized against per-channel paper white
    let color_ghost = fx.color_ghost.clamp(0.0, 1.0);
    let ghost_channels: Option<[GrayImg; 3]> = if color_ghost > 1e-4 {
        let pw = estimate_paper_white_lin(&state.sheet_lin);
        let mut gr = vec![0.0f32; n];
        let mut gg = vec![0.0f32; n];
        let mut gb = vec![0.0f32; n];
        gr.par_iter_mut()
            .zip(gg.par_iter_mut())
            .zip(gb.par_iter_mut())
            .zip(state.sheet_lin.data.par_chunks_exact(3))
            .for_each(|(((r, g), b), px)| {
                *r = (px[0] / pw[0]).clamp(0.03, 1.0);
                *g = (px[1] / pw[1]).clamp(0.03, 1.0);
                *b = (px[2] / pw[2]).clamp(0.03, 1.0);
            });
        Some([
            GrayImg { w, h, data: gr },
            GrayImg { w, h, data: gg },
            GrayImg { w, h, data: gb },
        ])
    } else {
        None
    };

    // 2. Run multi-generation Xerox degradation (reusing exact processes::xerox physics!)
    let xp = XeroxParams {
        enabled: true,
        generations: fx.generations.clamp(1, 6),
        contrast: fx.contrast,
        gamma: fx.gamma,
        threshold: fx.threshold,
        midtone_breakup: fx.midtone_breakup,
        speckle: fx.speckle,
        streaks: fx.streaks,
        border_shadow: fx.border_shadow,
        skew_per_gen_deg: fx.skew_per_gen_deg,
        toner_color: fx.toner_color,
        toner_mottle: fx.toner_mottle,
    };
    let (toner, net_angle, net_dx, net_dy) =
        xerox::run_xerox_generations(toner_init, &xp, state.ppmm, seed, state.block);

    // Align optional chromatic ghost to the net multi-gen feed transform
    let ghost_warped = ghost_channels.map(|[gr, gg, gb]| {
        if net_angle.abs() > 1e-5 || net_dx.abs() > 1e-3 || net_dy.abs() > 1e-3 {
            [
                xerox::affine_skew_shift(&gr, net_angle, net_dx, net_dy, 1.0),
                xerox::affine_skew_shift(&gg, net_angle, net_dx, net_dy, 1.0),
                xerox::affine_skew_shift(&gb, net_angle, net_dx, net_dy, 1.0),
            ]
        } else {
            [gr, gg, gb]
        }
    });

    // 3. Generate fresh copy-bond stock in linear RGB with subtle bond paper grain
    let copy_srgb = fx.paper_color.unwrap_or([0.955, 0.952, 0.942]);
    let copy_lin = srgb_to_linear_rgb(copy_srgb);
    let mut prng = rng_for(seed, "fx_xerox_copy_stock");
    let grain_hi = smooth_noise(h, w, (0.14 * state.ppmm).max(0.65), (1.0, 1.0), &mut prng);
    let grain_lo = smooth_noise(h, w, (9.0 * state.ppmm).max(4.0), (1.0, 1.0), &mut prng);

    let toner_lin = srgb_to_linear_rgb(fx.toner_color);
    let mut out = vec![0.0f32; n * 3];

    out.par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, px)| {
            let g_mod =
                (1.0 + 0.012 * grain_hi.data[i] + 0.010 * grain_lo.data[i]).clamp(0.92, 1.06);
            let paper = [
                (copy_lin[0] * g_mod).clamp(0.0, 1.0),
                (copy_lin[1] * g_mod).clamp(0.0, 1.0),
                (copy_lin[2] * g_mod).clamp(0.0, 1.0),
            ];
            let t = toner.data[i].clamp(0.0, 1.0);
            if t <= 1e-5 {
                px[0] = paper[0];
                px[1] = paper[1];
                px[2] = paper[2];
                return;
            }
            let omt = 1.0 - t;
            if let Some(ref gh) = ghost_warped {
                let gr = [gh[0].data[i], gh[1].data[i], gh[2].data[i]];
                for ch in 0..3 {
                    let ghost_col = (gr[ch] * 0.65).clamp(0.02, 0.92);
                    let eff_toner = toner_lin[ch] * (1.0 - color_ghost) + ghost_col * color_ghost;
                    let p = paper[ch];
                    px[ch] = (p * omt + (eff_toner * (0.85 + 0.15 * p)) * t).clamp(0.0, 1.0);
                }
            } else {
                for ch in 0..3 {
                    let p = paper[ch];
                    px[ch] = (p * omt + (toner_lin[ch] * (0.85 + 0.15 * p)) * t).clamp(0.0, 1.0);
                }
            }
        });

    state.sheet_lin = RgbImg { w, h, data: out };
    state.substrate_lin = Some(copy_lin);
    state.sheet_relief = None;
    state.relief_mask = None;
    state.notes.push(format!(
        "sheet_fx: xerox_copy ({} gen(s), color_ghost={:.2})",
        xp.generations, color_ghost
    ));
}

fn exec_fx_scan(state: &mut SheetState, fx: &ScanFx, seed: i64) {
    sync_scanned_to_linear(state);
    let scan_params = ScanParams {
        blur_um: fx.blur_um,
        noise: fx.noise,
        noise_px: fx.noise_px,
        chroma_noise: fx.chroma_noise,
        skew_deg: fx.skew_deg,
        lighting_falloff: fx.lighting_falloff,
        lighting_angle_deg: fx.lighting_angle_deg,
        edge_shade: fx.edge_shade,
        jpeg_quality: fx.jpeg_quality,
        grey: fx.grey,
        black_level: 0.005,
        white_level: 0.99,
        white_balance: [1.0, 1.0, 1.0],
        ..Default::default()
    };

    let scanned = scan_stage(
        state.sheet_lin.clone(),
        state.sheet_relief.as_ref(),
        &scan_params,
        state.ppmm,
        seed,
        state.block,
        true,
        None,
        state.scale,
    );
    state.scanned_srgb = Some(scanned);
    if fx.grey {
        state.substrate_lin = state.substrate_lin.map(|c| {
            let l = luminance_rgb(c);
            [l, l, l]
        });
    }
    state.notes.push(format!(
        "sheet_fx: scan (blur={:.0}um, noise={:.4}, grey={})",
        fx.blur_um, fx.noise, fx.grey
    ));
}

// ============================================================================
// 7. Flatten
// ============================================================================

fn exec_flatten(state: &mut SheetState) {
    let srgb = match state.scanned_srgb {
        Some(ref img) => {
            state.sheet_lin = srgb_to_linear_img(img);
            img.clone()
        }
        None => linear_to_srgb_img(&state.sheet_lin),
    };
    state.artwork_rgb = srgb;
    state.plates.clear();
    state.relief_mask = None;
    state.notes.push("flatten".to_string());
}
