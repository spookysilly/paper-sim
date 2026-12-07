//! Export any existing `PressParams` preset (all 9 custom process presets and
//! vintage publication presets) into an equivalent declarative `Recipe`.

use std::collections::HashMap;

use crate::model::PressParams;

use super::steps::{
    DepositMode, DepositStep, InkBleedSpec, MeshToothSpec, MisregisterSpec, PipelineStep,
    PosterizeLayerSpec, Recipe, RollerMarksFx, ScanFx, ScreenMethod, ScreenStep, SeparateStep,
    SheetFxStep, SpiritFadeFx, SpotDrumSpec, SquashHaloSpec, SubstrateStep, ThermalHeadFx,
    TransferStep, WoodgrainSpec, XeroxCopyFx,
};

fn substrate_from_params(params: &PressParams) -> SubstrateStep {
    let pa = &params.paper;
    SubstrateStep {
        color: pa.color,
        yellowing: pa.yellowing,
        edge_yellowing: pa.edge_yellowing,
        grain: pa.grain,
        fibres: pa.fibres,
        mottle: pa.mottle,
        creases: pa.creases,
        fold: 0.0,
        specks: pa.specks,
        flecks: pa.flecks,
        hairs: pa.hairs,
        toning: pa.toning,
        show_through: pa.show_through,
        edge_wear: pa.edge_wear,
    }
}

fn scan_from_params(params: &PressParams) -> ScanFx {
    let sc = &params.scan;
    ScanFx {
        blur_um: sc.blur_um,
        noise: sc.noise,
        noise_px: sc.noise_px,
        chroma_noise: sc.chroma_noise,
        skew_deg: sc.skew_deg,
        lighting_falloff: sc.lighting_falloff,
        lighting_angle_deg: sc.lighting_angle_deg,
        edge_shade: sc.edge_shade,
        jpeg_quality: sc.jpeg_quality,
        grey: sc.grey,
    }
}

fn nonzero_offsets(map: &HashMap<String, [f32; 2]>, keys: &[&str]) -> HashMap<String, [f32; 2]> {
    let mut out = HashMap::new();
    for &k in keys {
        if let Some(&off) = map.get(k) {
            if off[0].abs() > 1e-3 || off[1].abs() > 1e-3 {
                out.insert(k.to_string(), off);
            }
        }
    }
    out
}

/// Translate any `PressParams` (process preset or vintage publication preset)
/// into a clean, equivalent declarative `Recipe`.
pub fn export_preset_to_recipe(params: &PressParams) -> Recipe {
    let name = if params.name.trim().is_empty() {
        "exported-preset".to_string()
    } else {
        params.name.clone()
    };

    let description = params
        .meta
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let type_preset = params
        .meta
        .get("type_preset")
        .and_then(|v| v.as_str())
        .map(String::from)
        .or_else(|| {
            if params.active_process_name().is_none() && !params.name.is_empty() {
                Some(params.name.clone())
            } else {
                None
            }
        });

    let mut steps = Vec::new();
    steps.push(PipelineStep::Substrate(substrate_from_params(params)));

    let pr = &params.press;

    match params.active_process_name() {
        Some("cmyk") => {
            let cp = &params.cmyk;
            let mut ink_colors = HashMap::new();
            let mut ink_density = HashMap::new();
            let mut angles = HashMap::new();
            for k in ["C", "M", "Y", "K"] {
                if let Some(&c) = pr.ink_colors.get(k) {
                    ink_colors.insert(k.to_string(), c);
                }
                if let Some(&d) = pr.ink_density.get(k) {
                    ink_density.insert(k.to_string(), d);
                }
                if let Some(&a) = pr.angles.get(k) {
                    angles.insert(k.to_string(), a);
                }
            }

            steps.push(PipelineStep::Separate(SeparateStep::Cmyk {
                ucr: cp.ucr,
                gcr: 0.0,
                black_start: Some(cp.black_start),
                keyline_k: cp.keep_black_line,
                ben_day: if cp.ben_day { 1.0 } else { 0.0 },
                ink_colors,
                ink_density,
            }));

            steps.push(PipelineStep::Screen(ScreenStep {
                plates: None,
                method: ScreenMethod::AmHalftone {
                    lpi: pr.lpi,
                    dot_shape: pr.dot_shape.clone(),
                    angle: None,
                    angles,
                    dot_gain: pr.dot_gain,
                    gain_compensation: pr.gain_compensation,
                    dot_roughness_um: pr.dot_roughness_um,
                    min_dot: pr.min_dot,
                    shadow_plug: pr.shadow_plug,
                },
            }));

            let offsets = nonzero_offsets(&pr.misregistration_um, &["C", "M", "Y", "K"]);
            if !offsets.is_empty() || cp.plate_jitter_um > 1e-4 {
                steps.push(PipelineStep::Transfer(TransferStep {
                    misregister: Some(MisregisterSpec {
                        offset_um: None,
                        offsets_um: offsets,
                        jitter_um: cp.plate_jitter_um,
                    }),
                    ..Default::default()
                }));
            }

            steps.push(PipelineStep::Deposit(DepositStep {
                clear_plates: true,
                mode: DepositMode::Translucent {
                    overprint_multiply: 0.98,
                    ink_grain: pr.ink_grain,
                    trapping: cp.trapping,
                },
            }));
        }
        Some("riso") => {
            let rp = &params.riso;
            let drums: Vec<SpotDrumSpec> = rp
                .drums
                .iter()
                .map(|d| SpotDrumSpec {
                    name: d.name.clone(),
                    color: d.color,
                    density: d.density,
                })
                .collect();

            steps.push(PipelineStep::Separate(SeparateStep::SpotDrums { drums }));

            if rp.screening == "am" {
                let first_lpi = rp.drums.first().map(|d| d.lpi).unwrap_or(72.0);
                let uniform_lpi = rp.drums.iter().all(|d| (d.lpi - first_lpi).abs() < 1e-2);
                if uniform_lpi {
                    let mut angles = HashMap::new();
                    for d in &rp.drums {
                        angles.insert(d.name.clone(), d.angle);
                    }
                    steps.push(PipelineStep::Screen(ScreenStep {
                        plates: None,
                        method: ScreenMethod::AmHalftone {
                            lpi: first_lpi,
                            dot_shape: "round".to_string(),
                            angle: None,
                            angles,
                            dot_gain: 0.10,
                            gain_compensation: 0.6,
                            dot_roughness_um: 8.0,
                            min_dot: 0.02,
                            shadow_plug: 0.03,
                        },
                    }));
                } else {
                    for d in &rp.drums {
                        steps.push(PipelineStep::Screen(ScreenStep {
                            plates: Some(vec![d.name.clone()]),
                            method: ScreenMethod::AmHalftone {
                                lpi: d.lpi,
                                dot_shape: "round".to_string(),
                                angle: Some(d.angle),
                                angles: HashMap::new(),
                                dot_gain: 0.10,
                                gain_compensation: 0.6,
                                dot_roughness_um: 8.0,
                                min_dot: 0.02,
                                shadow_plug: 0.03,
                            },
                        }));
                    }
                }
            } else {
                // Check if all drums share similar grain/lpi; if not, emit per-plate screen steps
                let first_lpi = rp.drums.first().map(|d| d.lpi).unwrap_or(78.0);
                let first_grain = rp.drums.first().map(|d| d.grain).unwrap_or(0.34);
                let uniform = rp.drums.iter().all(|d| {
                    (d.lpi - first_lpi).abs() < 1e-2 && (d.grain - first_grain).abs() < 1e-3
                });
                if uniform {
                    steps.push(PipelineStep::Screen(ScreenStep {
                        plates: None,
                        method: ScreenMethod::StochasticGrain {
                            grain: first_grain,
                            lpi: first_lpi,
                        },
                    }));
                } else {
                    for d in &rp.drums {
                        steps.push(PipelineStep::Screen(ScreenStep {
                            plates: Some(vec![d.name.clone()]),
                            method: ScreenMethod::StochasticGrain {
                                grain: d.grain,
                                lpi: d.lpi,
                            },
                        }));
                    }
                }
            }

            let mut offsets = HashMap::new();
            for d in &rp.drums {
                if d.misregistration_um[0].abs() > 1e-3 || d.misregistration_um[1].abs() > 1e-3 {
                    offsets.insert(d.name.clone(), d.misregistration_um);
                }
            }
            if !offsets.is_empty() {
                steps.push(PipelineStep::Transfer(TransferStep {
                    misregister: Some(MisregisterSpec {
                        offset_um: None,
                        offsets_um: offsets,
                        jitter_um: 0.0,
                    }),
                    ..Default::default()
                }));
            }

            steps.push(PipelineStep::Deposit(DepositStep {
                clear_plates: true,
                mode: DepositMode::Translucent {
                    overprint_multiply: rp.overprint_multiply,
                    ink_grain: rp.ink_grain,
                    trapping: 0.0,
                },
            }));

            if rp.roller_marks > 1e-4 || rp.smudge > 1e-4 {
                steps.push(PipelineStep::SheetFx(SheetFxStep {
                    roller_marks: Some(RollerMarksFx {
                        strength: rp.roller_marks,
                        smudge: rp.smudge,
                    }),
                    ..Default::default()
                }));
            }
        }
        Some("xerox") => {
            let xp = &params.xerox;
            steps.push(PipelineStep::Separate(SeparateStep::Luminance {
                name: "original".to_string(),
                color: [0.05, 0.05, 0.05],
                density: 1.0,
                contrast: 1.0,
                gamma: 1.0,
                accent_color: None,
                accent_name: None,
            }));
            steps.push(PipelineStep::Deposit(DepositStep {
                clear_plates: true,
                mode: DepositMode::Translucent {
                    overprint_multiply: 1.0,
                    ink_grain: 0.0,
                    trapping: 0.0,
                },
            }));
            steps.push(PipelineStep::SheetFx(SheetFxStep {
                xerox_copy: Some(XeroxCopyFx {
                    generations: xp.generations,
                    contrast: xp.contrast,
                    gamma: xp.gamma,
                    threshold: xp.threshold,
                    midtone_breakup: xp.midtone_breakup,
                    toner_mottle: xp.toner_mottle,
                    speckle: xp.speckle,
                    streaks: xp.streaks,
                    border_shadow: xp.border_shadow,
                    skew_per_gen_deg: xp.skew_per_gen_deg,
                    toner_color: xp.toner_color,
                    color_ghost: 0.0,
                    paper_color: Some(params.paper.color),
                }),
                ..Default::default()
            }));
        }
        Some("letterpress") => {
            let lp = &params.letterpress;
            steps.push(PipelineStep::Separate(SeparateStep::Luminance {
                name: "black".to_string(),
                color: lp.ink_color,
                density: 1.0,
                contrast: 1.0,
                gamma: 1.0,
                accent_color: lp.accent_color,
                accent_name: lp.accent_color.map(|_| "accent".to_string()),
            }));

            let mut tr = TransferStep::default();
            if lp.squash_halo > 1e-4 {
                tr.squash_halo = Some(SquashHaloSpec {
                    strength: lp.squash_halo,
                    rim_width_um: 45.0,
                });
            }
            if lp.woodgrain > 1e-4 {
                tr.woodgrain = Some(WoodgrainSpec {
                    strength: lp.woodgrain,
                    min_area_px: 12.0,
                    angle_deg: lp.woodgrain_angle_deg,
                });
            }
            if lp.accent_color.is_some() {
                let mut offsets = HashMap::new();
                offsets.insert("accent".to_string(), [40.0, -30.0]);
                tr.misregister = Some(MisregisterSpec {
                    offset_um: None,
                    offsets_um: offsets,
                    jitter_um: 0.0,
                });
            }
            if tr.squash_halo.is_some() || tr.woodgrain.is_some() || tr.misregister.is_some() {
                steps.push(PipelineStep::Transfer(tr));
            }

            steps.push(PipelineStep::Deposit(DepositStep {
                clear_plates: true,
                mode: DepositMode::DebossRelief {
                    depth: lp.deboss,
                    width_um: lp.deboss_width_um,
                    light_angle_deg: lp.light_angle_deg,
                    plate_pressure_var: lp.plate_pressure_var,
                },
            }));
        }
        Some("screenprint") => {
            let sp = &params.screenprint;
            let layers: Vec<PosterizeLayerSpec> = sp
                .layers
                .iter()
                .map(|l| PosterizeLayerSpec {
                    name: l.name.clone(),
                    color: l.color,
                    opacity: l.opacity,
                })
                .collect();

            steps.push(PipelineStep::Separate(SeparateStep::Posterize {
                layers,
                paper_threshold: sp.paper_threshold,
                underbase_trap: true,
            }));

            let mut offsets = HashMap::new();
            for l in &sp.layers {
                if l.misregistration_um[0].abs() > 1e-3 || l.misregistration_um[1].abs() > 1e-3 {
                    offsets.insert(l.name.clone(), l.misregistration_um);
                }
            }
            let misregister = if offsets.is_empty() {
                None
            } else {
                Some(MisregisterSpec {
                    offset_um: None,
                    offsets_um: offsets,
                    jitter_um: 0.0,
                })
            };

            steps.push(PipelineStep::Transfer(TransferStep {
                plates: None,
                misregister,
                mesh_tooth: Some(MeshToothSpec {
                    lpi: sp.mesh_lpi,
                    roughness: sp.mesh_roughness,
                    squeegee_streaks: sp.squeegee_streak,
                    squeegee_angle_deg: sp.squeegee_angle_deg,
                }),
                ..Default::default()
            }));

            steps.push(PipelineStep::Deposit(DepositStep {
                clear_plates: true,
                mode: DepositMode::Opaque {
                    ink_thickness: sp.ink_thickness,
                    light_angle_deg: 135.0,
                    paper_tooth: 0.08,
                },
            }));
        }
        Some("mimeograph") => {
            let mp = &params.mimeograph;
            steps.push(PipelineStep::Separate(SeparateStep::Luminance {
                name: "dye".to_string(),
                color: mp.dye_color,
                density: mp.density,
                contrast: 1.0,
                gamma: 1.0,
                accent_color: None,
                accent_name: None,
            }));
            steps.push(PipelineStep::Transfer(TransferStep {
                ink_bleed: Some(InkBleedSpec {
                    bleed_um: mp.bleed_um,
                    fiber_wick: mp.fiber_wick,
                    edge_roughness_um: 6.0,
                }),
                ..Default::default()
            }));
            steps.push(PipelineStep::Deposit(DepositStep {
                clear_plates: true,
                mode: DepositMode::Translucent {
                    overprint_multiply: 0.96,
                    ink_grain: 0.04,
                    trapping: 0.0,
                },
            }));
            if mp.spirit_fade > 1e-4 || mp.edge_washout > 1e-4 {
                steps.push(PipelineStep::SheetFx(SheetFxStep {
                    spirit_fade: Some(SpiritFadeFx {
                        fade: mp.spirit_fade,
                        edge_washout: mp.edge_washout,
                    }),
                    ..Default::default()
                }));
            }
        }
        Some("thermal") => {
            let tp = &params.thermal;
            steps.push(PipelineStep::Separate(SeparateStep::Luminance {
                name: "thermal".to_string(),
                color: tp.ink_color,
                density: 1.0,
                contrast: 1.0,
                gamma: 1.0,
                accent_color: None,
                accent_name: None,
            }));
            steps.push(PipelineStep::Screen(ScreenStep {
                plates: None,
                method: ScreenMethod::Dither {
                    algorithm: tp.dither.clone(),
                    dot_px: tp.dot_px,
                    contrast: tp.contrast,
                },
            }));
            steps.push(PipelineStep::Deposit(DepositStep {
                clear_plates: true,
                mode: DepositMode::Translucent {
                    overprint_multiply: 1.0,
                    ink_grain: 0.03,
                    trapping: 0.0,
                },
            }));
            if tp.heat_banding > 1e-4 || tp.nozzle_streaks > 1e-4 || tp.fade > 1e-4 {
                steps.push(PipelineStep::SheetFx(SheetFxStep {
                    thermal_head: Some(ThermalHeadFx {
                        heat_banding: tp.heat_banding,
                        nozzle_streaks: tp.nozzle_streaks,
                        fade: tp.fade,
                        dot_px: tp.dot_px,
                    }),
                    ..Default::default()
                }));
            }
        }
        _ => {
            // Vintage publication preset ("bw", "spot", or "process")
            match pr.process.as_str() {
                "process" => {
                    let mut ink_colors = HashMap::new();
                    let mut ink_density = HashMap::new();
                    let mut angles = HashMap::new();
                    for k in ["C", "M", "Y", "K"] {
                        if let Some(&c) = pr.ink_colors.get(k) {
                            ink_colors.insert(k.to_string(), c);
                        }
                        if let Some(&d) = pr.ink_density.get(k) {
                            ink_density.insert(k.to_string(), d);
                        }
                        if let Some(&a) = pr.angles.get(k) {
                            angles.insert(k.to_string(), a);
                        }
                    }
                    steps.push(PipelineStep::Separate(SeparateStep::Cmyk {
                        ucr: 0.45,
                        gcr: 0.0,
                        black_start: Some(0.25),
                        keyline_k: true,
                        ben_day: 0.0,
                        ink_colors,
                        ink_density,
                    }));
                    steps.push(PipelineStep::Screen(ScreenStep {
                        plates: None,
                        method: ScreenMethod::AmHalftone {
                            lpi: pr.lpi,
                            dot_shape: pr.dot_shape.clone(),
                            angle: None,
                            angles,
                            dot_gain: pr.dot_gain,
                            gain_compensation: pr.gain_compensation,
                            dot_roughness_um: pr.dot_roughness_um,
                            min_dot: pr.min_dot,
                            shadow_plug: pr.shadow_plug,
                        },
                    }));
                    let offsets = nonzero_offsets(&pr.misregistration_um, &["C", "M", "Y", "K"]);
                    if !offsets.is_empty() {
                        steps.push(PipelineStep::Transfer(TransferStep {
                            misregister: Some(MisregisterSpec {
                                offset_um: None,
                                offsets_um: offsets,
                                jitter_um: 0.0,
                            }),
                            ..Default::default()
                        }));
                    }
                }
                "spot" => {
                    let k_col = pr
                        .ink_colors
                        .get("K")
                        .copied()
                        .unwrap_or([0.12, 0.11, 0.11]);
                    let s_col = pr
                        .ink_colors
                        .get("S")
                        .copied()
                        .unwrap_or([0.80, 0.18, 0.15]);
                    let k_den = pr.ink_density.get("K").copied().unwrap_or(1.0);
                    let mut angles = HashMap::new();
                    angles.insert("K".to_string(), pr.angles.get("K").copied().unwrap_or(45.0));
                    angles.insert("S".to_string(), pr.angles.get("S").copied().unwrap_or(15.0));

                    steps.push(PipelineStep::Separate(SeparateStep::Luminance {
                        name: "K".to_string(),
                        color: k_col,
                        density: k_den,
                        contrast: params.photo.contrast,
                        gamma: params.photo.gamma,
                        accent_color: Some(s_col),
                        accent_name: Some("S".to_string()),
                    }));
                    steps.push(PipelineStep::Screen(ScreenStep {
                        plates: None,
                        method: ScreenMethod::AmHalftone {
                            lpi: pr.lpi,
                            dot_shape: pr.dot_shape.clone(),
                            angle: None,
                            angles,
                            dot_gain: pr.dot_gain,
                            gain_compensation: pr.gain_compensation,
                            dot_roughness_um: pr.dot_roughness_um,
                            min_dot: pr.min_dot,
                            shadow_plug: pr.shadow_plug,
                        },
                    }));
                    let offsets = nonzero_offsets(&pr.misregistration_um, &["K", "S"]);
                    if !offsets.is_empty() {
                        steps.push(PipelineStep::Transfer(TransferStep {
                            misregister: Some(MisregisterSpec {
                                offset_um: None,
                                offsets_um: offsets,
                                jitter_um: 0.0,
                            }),
                            ..Default::default()
                        }));
                    }
                }
                _ => {
                    // Monochrome BW publication
                    let k_col = pr
                        .ink_colors
                        .get("K")
                        .copied()
                        .unwrap_or([0.12, 0.11, 0.11]);
                    let k_den = pr.ink_density.get("K").copied().unwrap_or(1.0);
                    let k_ang = pr.angles.get("K").copied().unwrap_or(45.0);
                    steps.push(PipelineStep::Separate(SeparateStep::Luminance {
                        name: "K".to_string(),
                        color: k_col,
                        density: k_den,
                        contrast: params.photo.contrast,
                        gamma: params.photo.gamma,
                        accent_color: None,
                        accent_name: None,
                    }));
                    steps.push(PipelineStep::Screen(ScreenStep {
                        plates: None,
                        method: ScreenMethod::AmHalftone {
                            lpi: pr.lpi,
                            dot_shape: pr.dot_shape.clone(),
                            angle: Some(k_ang),
                            angles: HashMap::new(),
                            dot_gain: pr.dot_gain,
                            gain_compensation: pr.gain_compensation,
                            dot_roughness_um: pr.dot_roughness_um,
                            min_dot: pr.min_dot,
                            shadow_plug: pr.shadow_plug,
                        },
                    }));
                }
            }

            if params.r#type.squash_halo > 0.15 {
                steps.push(PipelineStep::Transfer(TransferStep {
                    squash_halo: Some(SquashHaloSpec {
                        strength: params.r#type.squash_halo,
                        rim_width_um: 40.0,
                    }),
                    ..Default::default()
                }));
            }

            steps.push(PipelineStep::Deposit(DepositStep {
                clear_plates: true,
                mode: DepositMode::Translucent {
                    overprint_multiply: 0.98,
                    ink_grain: pr.ink_grain,
                    trapping: 0.0,
                },
            }));
        }
    }

    steps.push(PipelineStep::SheetFx(SheetFxStep {
        scan: Some(scan_from_params(params)),
        ..Default::default()
    }));

    Recipe {
        name,
        description,
        type_preset,
        dpi: params.page.dpi,
        seed: params.page.seed,
        steps,
    }
}
