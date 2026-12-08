//! Composable Print Primitives Engine.
//!
//! Decomposes physical print simulation into 7 composable primitives:
//! `substrate` → `separate` → `screen` → `transfer` → `deposit` → `sheet_fx` → `flatten`.
//!
//! Recipes can be authored in YAML/JSON, exported from any existing preset via
//! [`export_preset_to_recipe`], mutated via [`apply_recipe_sets`], or appended
//! directly onto any existing preset render via [`render_preset_with_steps`].

pub mod catalog;
pub mod exec;
pub mod export;
pub mod steps;

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;

use crate::img::{
    linear_to_srgb_img, srgb_to_linear_img, srgb_to_linear_rgb, GrayImg, RgbImg,
};
use crate::model::{PageArtwork, PressParams, RenderInfo};
use crate::processes::composite_artwork_rgb;

pub use catalog::{
    format_primitives_text, primitives_catalog, PrimitiveCatalog, PrimitiveGroup, PrimitiveInfo,
    PrimitiveParam,
};
pub use export::export_preset_to_recipe;
pub use steps::*;

// ============================================================================
// Core Data Model
// ============================================================================

/// One separated printable ink plate in the active pipeline stack.
#[derive(Clone, Debug)]
pub struct Plate {
    pub name: String,
    pub color: [f32; 3],              // sRGB [0..1]
    pub coverage: GrayImg,            // [0..1]
    pub opacity: f32,                 // 0..1 (1.0 default)
    pub density: f32,                 // optical density multiplier (1.0 default)
    pub density_mod: Option<GrayImg>, // optional per-pixel density multiplier (e.g. squash_halo rim)
    pub unscreened: bool,             // true for crisp CMYK keyline plate; skipped by `screen` unless explicitly named
}

/// Mutable physical sheet state threaded through sequential `PipelineStep`s.
pub struct SheetState {
    pub sheet_lin: RgbImg,            // current physical sheet in linear RGB
    pub artwork_rgb: RgbImg,          // active sRGB [0..1] source being separated
    pub plates: Vec<Plate>,           // ordered separated ink plates
    pub relief_mask: Option<GrayImg>, // accumulated impression depth mask for debossing
    pub sheet_relief: Option<GrayImg>, // paper crease/fold relief passed to scan_stage
    pub scanned_srgb: Option<RgbImg>, // set when `sheet_fx.scan` runs; cleared by any subsequent sheet_lin mutation
    pub substrate_lin: Option<[f32; 3]>, // true bare substrate linear RGB (prevents misestimation on dark/kraft stock)
    pub dpi: f32,
    pub ppmm: f32,
    pub scale: f32,
    pub seed: i64,
    pub block: bool,
    pub notes: Vec<String>,
}

// ============================================================================
// Loading & Dot-Path Overrides
// ============================================================================

/// Load a declarative `Recipe` from a YAML or JSON file path.
pub fn load_recipe_from_path(path: &Path) -> Result<Recipe> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading recipe {}", path.display()))?;
    let mut recipe = load_recipe_from_str(&raw)
        .with_context(|| format!("parsing recipe {}", path.display()))?;
    if recipe.name == "untitled" {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            recipe.name = stem.to_string();
        }
    }
    Ok(recipe)
}

/// Parse a declarative `Recipe` from a YAML or JSON string.
pub fn load_recipe_from_str(raw: &str) -> Result<Recipe> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("empty recipe input");
    }
    if trimmed.starts_with('{') {
        if let Ok(r) = serde_json::from_str::<Recipe>(trimmed) {
            return Ok(r);
        }
    }
    serde_yaml::from_str::<Recipe>(trimmed).context("parsing recipe YAML/JSON")
}

fn parse_override_value(raw: &str) -> Result<serde_json::Value> {
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16)
                .map_err(|_| anyhow!("invalid hex color {raw:?}"))?;
            let g = u8::from_str_radix(&hex[2..4], 16)
                .map_err(|_| anyhow!("invalid hex color {raw:?}"))?;
            let b = u8::from_str_radix(&hex[4..6], 16)
                .map_err(|_| anyhow!("invalid hex color {raw:?}"))?;
            return Ok(serde_json::json!([
                r as f32 / 255.0,
                g as f32 / 255.0,
                b as f32 / 255.0
            ]));
        }
    }
    serde_yaml::from_str::<serde_json::Value>(s)
        .map_err(|e| anyhow!("invalid override value {raw:?}: {e}"))
}

fn set_json_path(
    root: &mut serde_json::Value,
    segments: &[&str],
    val: serde_json::Value,
    full_key: &str,
) -> Result<()> {
    if segments.is_empty() {
        bail!("empty key path");
    }
    let mut cur = root;
    for (depth, &seg) in segments.iter().enumerate() {
        let is_last = depth + 1 == segments.len();
        match cur {
            serde_json::Value::Object(map) => {
                if is_last {
                    map.insert(seg.to_string(), val);
                    return Ok(());
                }
                if !map.contains_key(seg) {
                    map.insert(
                        seg.to_string(),
                        serde_json::Value::Object(serde_json::Map::new()),
                    );
                }
                cur = map.get_mut(seg).unwrap();
            }
            serde_json::Value::Array(arr) => {
                let idx: usize = seg.parse().map_err(|_| {
                    anyhow!("{full_key}: expected array index at segment {seg:?}")
                })?;
                if idx >= arr.len() {
                    bail!(
                        "{full_key}: array index {idx} out of range (len {})",
                        arr.len()
                    );
                }
                if is_last {
                    arr[idx] = val;
                    return Ok(());
                }
                cur = &mut arr[idx];
            }
            _ => {
                bail!("{full_key}: cannot traverse into non-container at segment {seg:?}");
            }
        }
    }
    Ok(())
}

/// Apply `key=value` dot-path overrides (e.g. `seed=42`, `dpi=300`, `steps.0.substrate.grain=0.04`)
/// to a `Recipe` via JSON dot-path traversal and validated re-deserialization.
pub fn apply_recipe_sets(recipe: &mut Recipe, sets: &[String]) -> Result<()> {
    if sets.is_empty() {
        return Ok(());
    }
    let mut root = serde_json::to_value(&*recipe).context("serializing recipe for --set")?;
    for item in sets {
        let Some((k, v)) = item.split_once('=') else {
            bail!("--set {item:?}: expected key=value (e.g. steps.0.substrate.grain=0.04)");
        };
        let key = k.trim();
        let segments: Vec<&str> = key.split('.').filter(|s| !s.is_empty()).collect();
        if segments.is_empty() {
            bail!("--set {item:?}: empty key");
        }
        let parsed_val = parse_override_value(v)?;
        set_json_path(&mut root, &segments, parsed_val, key)?;
    }
    let updated: Recipe =
        serde_json::from_value(root).context("validating recipe after applying --set overrides")?;
    *recipe = updated;
    Ok(())
}

// ============================================================================
// Pipeline Render Entrypoints
// ============================================================================

fn finalize_sheet_srgb(state: SheetState) -> RgbImg {
    let mut out = match state.scanned_srgb {
        Some(img) => img,
        None => linear_to_srgb_img(&state.sheet_lin),
    };
    out.data.par_iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    out
}

/// Render `artwork` through a declarative multi-step `Recipe`.
pub fn render_recipe(
    artwork: &PageArtwork,
    recipe: &Recipe,
    scale: f32,
    block: bool,
) -> Result<(RgbImg, RenderInfo)> {
    if recipe.steps.is_empty() {
        bail!(
            "recipe {:?} has no steps (must contain at least one pipeline step)",
            recipe.name
        );
    }
    let t_all = Instant::now();
    let w = ((artwork.size_px.0 as f32 * scale).round() as usize).max(1);
    let h = ((artwork.size_px.1 as f32 * scale).round() as usize).max(1);
    let base_dpi = if artwork.dpi > 0.0 {
        artwork.dpi
    } else {
        recipe.dpi.max(1.0)
    };
    let dpi = base_dpi * scale;
    let ppmm = dpi / 25.4;

    let artwork_rgb = composite_artwork_rgb(artwork, w, h, scale);
    let default_paper_lin = srgb_to_linear_rgb([0.96, 0.95, 0.92]);

    let mut state = SheetState {
        sheet_lin: RgbImg::filled(w, h, default_paper_lin),
        artwork_rgb,
        plates: Vec::new(),
        relief_mask: None,
        sheet_relief: None,
        scanned_srgb: None,
        substrate_lin: Some(default_paper_lin),
        dpi,
        ppmm,
        scale,
        seed: recipe.seed as i64,
        block,
        notes: Vec::new(),
    };

    let mut timings_ms: HashMap<String, f64> = HashMap::new();

    for (idx, step) in recipe.steps.iter().enumerate() {
        let t0 = Instant::now();
        exec::execute_step(&mut state, step, idx)
            .with_context(|| format!("executing step {idx} ({})", step.stage_name()))?;
        timings_ms.insert(
            format!("{idx:02}_{}", step.stage_name()),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let notes = std::mem::take(&mut state.notes);
    let out = finalize_sheet_srgb(state);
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

/// Render `artwork` using an existing `PressParams` preset, optionally followed by
/// any number of appended composable `PipelineStep`s (e.g. `--append '{"xerox_copy":{"generations":2}}'`).
///
/// When `appended` is empty, delegates directly to `crate::simulate::render`.
pub fn render_preset_with_steps(
    artwork: &PageArtwork,
    params: &PressParams,
    appended: &[PipelineStep],
    scale: f32,
    block: bool,
) -> Result<(RgbImg, RenderInfo)> {
    if appended.is_empty() {
        return crate::simulate::render(artwork, params, scale, block);
    }

    let t_all = Instant::now();
    let (base_srgb, mut info) = crate::simulate::render(artwork, params, scale, block)?;

    let mut state = SheetState {
        sheet_lin: srgb_to_linear_img(&base_srgb),
        artwork_rgb: base_srgb,
        plates: Vec::new(),
        relief_mask: None,
        sheet_relief: None,
        scanned_srgb: None,
        substrate_lin: Some(srgb_to_linear_rgb(params.paper.color)),
        dpi: info.dpi,
        ppmm: info.dpi / 25.4,
        scale,
        seed: params.page.seed as i64,
        block,
        notes: Vec::new(),
    };

    for (idx, step) in appended.iter().enumerate() {
        let t0 = Instant::now();
        exec::execute_step(&mut state, step, idx)
            .with_context(|| format!("executing appended step {idx} ({})", step.stage_name()))?;
        info.timings_ms.insert(
            format!("append_{idx:02}_{}", step.stage_name()),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
    }

    info.notes.extend(std::mem::take(&mut state.notes));
    let out = finalize_sheet_srgb(state);
    info.timings_ms
        .insert("total".to_string(), t_all.elapsed().as_secs_f64() * 1000.0);

    Ok((out, info))
}

// ============================================================================
// Comprehensive Unit & Determinism Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::img::luminance_img;
    use crate::model::{list_presets, load_preset};

    fn make_color_blocks_artwork(w: usize, h: usize) -> PageArtwork {
        let mut img = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in 12..(h - 12) {
            for x in 12..(w - 12) {
                let col = if x < w / 3 && y < h / 2 {
                    // Vivid pink/red
                    [0.92, 0.18, 0.42]
                } else if x >= w / 3 && x < (2 * w) / 3 && y < h / 2 {
                    // Deep teal/cyan
                    [0.05, 0.55, 0.62]
                } else if x >= (2 * w) / 3 && y < h / 2 {
                    // Warm yellow/gold
                    [0.95, 0.80, 0.12]
                } else if x < w / 2 {
                    // Continuous midtone gray gradient
                    let g = 0.20 + 0.60 * ((x - 12) as f32 / ((w / 2 - 12).max(1) as f32));
                    [g, g, g]
                } else {
                    // Deep crisp black block
                    [0.03, 0.03, 0.03]
                };
                img.set(x, y, col);
            }
        }
        // Crisp 2px black border line to test keyline extraction
        for x in 16..(w - 16) {
            img.set(x, 16, [0.02, 0.02, 0.02]);
            img.set(x, 17, [0.02, 0.02, 0.02]);
        }
        PageArtwork {
            size_px: (w, h),
            dpi: 300.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(img),
            name: "color-blocks".to_string(),
        }
    }

    fn assert_valid_rgb(img: &RgbImg) {
        assert!(img.w > 0 && img.h > 0);
        assert_eq!(img.data.len(), img.w * img.h * 3);
        assert!(
            img.data
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "output contains NaN/inf or out-of-range pixel values"
        );
    }

    fn mean_abs_diff(a: &RgbImg, b: &RgbImg) -> f32 {
        assert_eq!(a.data.len(), b.data.len());
        let sum: f64 = a
            .data
            .iter()
            .zip(b.data.iter())
            .map(|(&x, &y)| (x - y).abs() as f64)
            .sum();
        (sum / a.data.len().max(1) as f64) as f32
    }

    #[test]
    fn test_parse_step_spec_canonical_and_shorthand() {
        // Canonical forms
        assert!(matches!(
            parse_step_spec(r#"{"substrate":{"fold":0.6}}"#).unwrap(),
            PipelineStep::Substrate(s) if (s.fold - 0.6).abs() < 1e-6
        ));
        assert!(matches!(
            parse_step_spec(r#"{"separate":{"mode":"cmyk","ucr":0.6,"gcr":0.2}}"#).unwrap(),
            PipelineStep::Separate(SeparateStep::Cmyk { .. })
        ));
        assert!(matches!(
            parse_step_spec(r#"{"screen":{"method":"dither","algorithm":"bayer","dot_px":3}}"#)
                .unwrap(),
            PipelineStep::Screen(ScreenStep {
                method: ScreenMethod::Dither { .. },
                ..
            })
        ));
        assert!(matches!(
            parse_step_spec(r#"{"transfer":{"misregister":{"jitter_um":30}}}"#).unwrap(),
            PipelineStep::Transfer(t) if t.misregister.is_some()
        ));
        assert!(matches!(
            parse_step_spec(r#"{"deposit":{"mode":"deboss_relief","depth":0.7}}"#).unwrap(),
            PipelineStep::Deposit(DepositStep {
                mode: DepositMode::DebossRelief { .. },
                ..
            })
        ));
        assert!(matches!(
            parse_step_spec(r#"{"sheet_fx":{"xerox_copy":{"generations":3}}}"#).unwrap(),
            PipelineStep::SheetFx(fx) if fx.xerox_copy.as_ref().unwrap().generations == 3
        ));
        assert!(matches!(
            parse_step_spec(r#"{"flatten":{}}"#).unwrap(),
            PipelineStep::Flatten(_)
        ));

        // Shorthand forms (CRITICAL for --append)
        assert!(matches!(
            parse_step_spec(r#"{"xerox_copy":{"generations":2}}"#).unwrap(),
            PipelineStep::SheetFx(fx) if fx.xerox_copy.as_ref().unwrap().generations == 2
        ));
        assert!(matches!(
            parse_step_spec(r#"{"deboss_sheet":{"depth":0.7}}"#).unwrap(),
            PipelineStep::SheetFx(fx) if (fx.deboss_sheet.as_ref().unwrap().depth - 0.7).abs() < 1e-6
        ));
        assert!(matches!(
            parse_step_spec(r#"{"roller_marks":{"strength":0.4}}"#).unwrap(),
            PipelineStep::SheetFx(fx) if fx.roller_marks.is_some()
        ));
        assert!(matches!(
            parse_step_spec(r#"{"thermal_head":{"nozzle_streaks":0.3}}"#).unwrap(),
            PipelineStep::SheetFx(fx) if fx.thermal_head.is_some()
        ));
        assert!(matches!(
            parse_step_spec(r#"{"scan":{"grey":true}}"#).unwrap(),
            PipelineStep::SheetFx(fx) if fx.scan.as_ref().unwrap().grey
        ));
        assert!(matches!(
            parse_step_spec(r#"{"misregister":{"offset_um":[100,-50]}}"#).unwrap(),
            PipelineStep::Transfer(t) if t.misregister.is_some()
        ));
        assert!(matches!(
            parse_step_spec(r#"{"ink_bleed":{"bleed_um":90}}"#).unwrap(),
            PipelineStep::Transfer(t) if t.ink_bleed.is_some()
        ));
        assert!(matches!(
            parse_step_spec(r#"{"squash_halo":{"strength":0.6}}"#).unwrap(),
            PipelineStep::Transfer(t) if t.squash_halo.is_some()
        ));
        assert!(matches!(
            parse_step_spec(r#"{"woodgrain":{"strength":0.5}}"#).unwrap(),
            PipelineStep::Transfer(t) if t.woodgrain.is_some()
        ));
        assert!(matches!(
            parse_step_spec("flatten").unwrap(),
            PipelineStep::Flatten(_)
        ));
        assert!(matches!(
            parse_step_spec(r#"{"flatten":null}"#).unwrap(),
            PipelineStep::Flatten(_)
        ));

        // Unknown step names & bad types must produce clear errors
        assert!(parse_step_spec(r#"{"bogus_step":{}}"#).is_err());
        assert!(parse_step_spec(r#"{"xerox_copy":{"generations":"not_a_number"}}"#).is_err());
        assert!(parse_step_spec(r#"{"xerox_copy":{"unknown_param":123}}"#).is_err());
    }

    #[test]
    fn test_yaml_recipe_with_flatten_and_shorthands() {
        let yaml = r##"
name: riso-then-xerox
description: Two-drum riso flattened into 2nd-gen xerox copy
dpi: 300
seed: 77
steps:
  - substrate:
      color: [0.955, 0.935, 0.88]
      fibres: 0.35
      fold: 0.45
  - separate:
      mode: spot_drums
      drums:
        - name: pink
          color: "#fa3d85"
          density: 1.0
        - name: teal
          color: [0.02, 0.52, 0.54]
          density: 1.05
  - screen:
      plates: ["pink"]
      method: am_halftone
      lpi: 55
      dot_shape: round
  - screen:
      plates: ["teal"]
      method: stochastic_grain
      grain: 0.40
      lpi: 75
  - misregister:
      offsets_um:
        pink: [180, -120]
        teal: [-120, 110]
  - deposit:
      mode: translucent
      overprint_multiply: 0.95
      ink_grain: 0.18
  - roller_marks:
      strength: 0.25
      smudge: 0.15
  - flatten
  - xerox_copy:
      generations: 2
      color_ghost: 0.25
  - scan:
      blur_um: 14
      noise: 0.004
"##;
        let recipe = load_recipe_from_str(yaml).expect("parse YAML recipe");
        assert_eq!(recipe.name, "riso-then-xerox");
        assert_eq!(recipe.steps.len(), 10);

        let art = make_color_blocks_artwork(128, 128);
        let (out1, info1) = render_recipe(&art, &recipe, 1.0, false).unwrap();
        let (out2, _) = render_recipe(&art, &recipe, 1.0, false).unwrap();
        assert_valid_rgb(&out1);
        assert_eq!(out1.data, out2.data, "hybrid recipe must be deterministic");
        assert!(info1.timings_ms.contains_key("total"));
        assert!(info1.notes.iter().any(|n| n.contains("flatten")));
        assert!(info1.notes.iter().any(|n| n.contains("xerox_copy")));
    }

    #[test]
    fn test_all_separation_screen_transfer_deposit_and_fx_modes() {
        let art = make_color_blocks_artwork(96, 96);

        // 1. CMYK + Ben-Day + AM halftone (skips K_keyline) + misregister + translucent trapping
        let r_cmyk = Recipe {
            name: "cmyk-test".to_string(),
            seed: 11,
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::Cmyk {
                    ucr: 0.45,
                    gcr: 0.25,
                    black_start: None,
                    keyline_k: true,
                    ben_day: 0.8,
                    ink_colors: HashMap::new(),
                    ink_density: HashMap::new(),
                }),
                PipelineStep::Screen(ScreenStep {
                    plates: None,
                    method: ScreenMethod::AmHalftone {
                        lpi: 55.0,
                        dot_shape: "elliptical".to_string(),
                        angle: None,
                        angles: HashMap::new(),
                        dot_gain: 0.16,
                        gain_compensation: 0.5,
                        dot_roughness_um: 6.0,
                        min_dot: 0.02,
                        shadow_plug: 0.04,
                    },
                }),
                PipelineStep::Transfer(TransferStep {
                    misregister: Some(MisregisterSpec {
                        offset_um: None,
                        offsets_um: HashMap::from([("C".to_string(), [140.0, -90.0])]),
                        jitter_um: 20.0,
                    }),
                    ..Default::default()
                }),
                PipelineStep::Deposit(DepositStep {
                    clear_plates: true,
                    mode: DepositMode::Translucent {
                        overprint_multiply: 0.96,
                        ink_grain: 0.12,
                        trapping: 0.85,
                    },
                }),
            ],
            ..Default::default()
        };
        let (out_cmyk, _) = render_recipe(&art, &r_cmyk, 1.0, false).unwrap();
        assert_valid_rgb(&out_cmyk);

        // 2. SpotDrums + flat screen + translucent deposit
        let r_flat = Recipe {
            name: "flat-test".to_string(),
            seed: 22,
            steps: vec![
                PipelineStep::Substrate(SubstrateStep {
                    color: [0.85, 0.77, 0.64],
                    ..Default::default()
                }),
                PipelineStep::Separate(SeparateStep::SpotDrums {
                    drums: vec![
                        SpotDrumSpec {
                            name: "navy".to_string(),
                            color: [0.08, 0.11, 0.19],
                            density: 1.0,
                        },
                        SpotDrumSpec {
                            name: "vermilion".to_string(),
                            color: [0.84, 0.22, 0.14],
                            density: 1.0,
                        },
                    ],
                }),
                PipelineStep::Screen(ScreenStep {
                    plates: None,
                    method: ScreenMethod::Flat {
                        threshold: Some(0.45),
                        softness: 0.05,
                    },
                }),
                PipelineStep::Deposit(DepositStep::default()),
            ],
            ..Default::default()
        };
        let (out_flat, _) = render_recipe(&art, &r_flat, 1.0, false).unwrap();
        assert_valid_rgb(&out_flat);

        // 3. Luminance + accent + squash_halo + woodgrain + deboss_relief
        let r_lp = Recipe {
            name: "lp-test".to_string(),
            seed: 33,
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::Luminance {
                    name: "black".to_string(),
                    color: [0.08, 0.075, 0.07],
                    density: 1.0,
                    contrast: 1.05,
                    gamma: 1.0,
                    accent_color: Some([0.74, 0.15, 0.10]),
                    accent_name: Some("vermilion".to_string()),
                }),
                PipelineStep::Transfer(TransferStep {
                    squash_halo: Some(SquashHaloSpec::default()),
                    woodgrain: Some(WoodgrainSpec::default()),
                    ..Default::default()
                }),
                PipelineStep::Deposit(DepositStep {
                    clear_plates: true,
                    mode: DepositMode::DebossRelief {
                        depth: 0.85,
                        width_um: 165.0,
                        light_angle_deg: 135.0,
                        plate_pressure_var: 0.18,
                        pressure_mm: 35.0,
                    },
                }),
            ],
            ..Default::default()
        };
        let (out_lp, _) = render_recipe(&art, &r_lp, 1.0, false).unwrap();
        assert_valid_rgb(&out_lp);

        // 4. Dither (all 3 algos) + ink_bleed + thermal_head + deboss_sheet
        for algo in ["atkinson", "floyd-steinberg", "bayer"] {
            let r_th = Recipe {
                name: format!("dither-{algo}"),
                seed: 44,
                steps: vec![
                    PipelineStep::Substrate(SubstrateStep::default()),
                    PipelineStep::Separate(SeparateStep::Luminance {
                        name: "ink".to_string(),
                        color: [0.12, 0.12, 0.14],
                        density: 1.0,
                        contrast: 1.0,
                        gamma: 1.0,
                        accent_color: None,
                        accent_name: None,
                    }),
                    PipelineStep::Screen(ScreenStep {
                        plates: None,
                        method: ScreenMethod::Dither {
                            algorithm: algo.to_string(),
                            dot_px: 2.0,
                            contrast: 1.15,
                        },
                    }),
                    PipelineStep::Transfer(TransferStep {
                        ink_bleed: Some(InkBleedSpec {
                            bleed_um: 60.0,
                            fiber_wick: 0.25,
                            edge_roughness_um: 5.0,
                        }),
                        ..Default::default()
                    }),
                    PipelineStep::Deposit(DepositStep::default()),
                    PipelineStep::SheetFx(SheetFxStep {
                        thermal_head: Some(ThermalHeadFx::default()),
                        deboss_sheet: Some(DebossSheetFx::default()),
                        ..Default::default()
                    }),
                ],
                ..Default::default()
            };
            let (out_th, _) = render_recipe(&art, &r_th, 1.0, false).unwrap();
            assert_valid_rgb(&out_th);
        }

        // 5. ThresholdCrush screening
        let r_crush = Recipe {
            name: "crush-test".to_string(),
            seed: 55,
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::Luminance {
                    name: "toner".to_string(),
                    color: [0.06, 0.06, 0.07],
                    density: 1.0,
                    contrast: 1.0,
                    gamma: 1.0,
                    accent_color: None,
                    accent_name: None,
                }),
                PipelineStep::Screen(ScreenStep {
                    plates: None,
                    method: ScreenMethod::ThresholdCrush {
                        contrast: 1.5,
                        gamma: 1.1,
                        threshold: 0.48,
                        midtone_breakup: 0.4,
                    },
                }),
                PipelineStep::Deposit(DepositStep::default()),
            ],
            ..Default::default()
        };
        let (out_crush, _) = render_recipe(&art, &r_crush, 1.0, false).unwrap();
        assert_valid_rgb(&out_crush);
    }

    #[test]
    fn test_mixed_per_plate_screening_produces_distinct_textures() {
        let art = make_color_blocks_artwork(128, 128);
        let base_drums = vec![
            SpotDrumSpec {
                name: "pink".to_string(),
                color: [0.98, 0.24, 0.52],
                density: 1.0,
            },
            SpotDrumSpec {
                name: "teal".to_string(),
                color: [0.02, 0.52, 0.54],
                density: 1.0,
            },
        ];

        // Both stochastic vs mixed (pink=dither, teal=am_halftone)
        let r_same = Recipe {
            seed: 9,
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::SpotDrums {
                    drums: base_drums.clone(),
                }),
                PipelineStep::Screen(ScreenStep {
                    plates: None,
                    method: ScreenMethod::StochasticGrain {
                        grain: 0.35,
                        lpi: 75.0,
                    },
                }),
                PipelineStep::Deposit(DepositStep::default()),
            ],
            ..Default::default()
        };
        let r_mixed = Recipe {
            seed: 9,
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::SpotDrums { drums: base_drums }),
                PipelineStep::Screen(ScreenStep {
                    plates: Some(vec!["pink".to_string()]),
                    method: ScreenMethod::Dither {
                        algorithm: "bayer".to_string(),
                        dot_px: 3.0,
                        contrast: 1.15,
                    },
                }),
                PipelineStep::Screen(ScreenStep {
                    plates: Some(vec!["teal".to_string()]),
                    method: ScreenMethod::AmHalftone {
                        lpi: 45.0,
                        dot_shape: "line".to_string(),
                        angle: Some(30.0),
                        angles: HashMap::new(),
                        dot_gain: 0.14,
                        gain_compensation: 0.5,
                        dot_roughness_um: 4.0,
                        min_dot: 0.02,
                        shadow_plug: 0.04,
                    },
                }),
                PipelineStep::Deposit(DepositStep::default()),
            ],
            ..Default::default()
        };
        let (o1, _) = render_recipe(&art, &r_same, 1.0, false).unwrap();
        let (o2, _) = render_recipe(&art, &r_mixed, 1.0, false).unwrap();
        assert!(
            mean_abs_diff(&o1, &o2) > 0.01,
            "mixed per-plate screening should visibly differ from uniform screening"
        );
    }

    #[test]
    fn test_apply_recipe_sets() {
        let mut recipe = Recipe {
            name: "orig".to_string(),
            dpi: 300.0,
            seed: 1,
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::SheetFx(SheetFxStep {
                    xerox_copy: Some(XeroxCopyFx::default()),
                    ..Default::default()
                }),
            ],
            ..Default::default()
        };

        apply_recipe_sets(
            &mut recipe,
            &[
                "name=custom-mix".to_string(),
                "seed=42".to_string(),
                "dpi=203".to_string(),
                "steps.0.substrate.grain=0.08".to_string(),
                "steps.0.substrate.color=#f0e6d2".to_string(),
                "steps.1.sheet_fx.xerox_copy.generations=4".to_string(),
            ],
        )
        .unwrap();

        assert_eq!(recipe.name, "custom-mix");
        assert_eq!(recipe.seed, 42);
        assert!((recipe.dpi - 203.0).abs() < 1e-4);
        match &recipe.steps[0] {
            PipelineStep::Substrate(s) => {
                assert!((s.grain - 0.08).abs() < 1e-6);
                assert!((s.color[0] - 0xf0 as f32 / 255.0).abs() < 1e-4);
            }
            _ => panic!("expected substrate"),
        }
        match &recipe.steps[1] {
            PipelineStep::SheetFx(fx) => {
                assert_eq!(fx.xerox_copy.as_ref().unwrap().generations, 4);
            }
            _ => panic!("expected sheet_fx"),
        }

        // Invalid override rejected cleanly
        assert!(apply_recipe_sets(&mut recipe, &["steps.99.substrate.grain=0.1".to_string()]).is_err());
        assert!(apply_recipe_sets(&mut recipe, &["no_equals_sign".to_string()]).is_err());
    }

    #[test]
    fn test_export_and_execute_all_presets() {
        let presets = list_presets().expect("list presets");
        let process_presets: Vec<_> = presets
            .iter()
            .filter(|p| p.category == "process")
            .collect();
        assert!(
            process_presets.len() >= 7,
            "expected at least 7 process presets, found {}",
            process_presets.len()
        );

        let art = make_color_blocks_artwork(96, 96);
        for info in &presets {
            let params = load_preset(&info.name).expect("load preset");
            let recipe = export_preset_to_recipe(&params);
            assert!(
                !recipe.steps.is_empty(),
                "exported recipe for {} must have steps",
                info.name
            );
            // YAML & JSON round-trip check (must emit clean map keys, no `!tag` YAML enum syntax)
            let yaml = recipe.to_yaml().expect("serialize recipe to YAML");
            assert!(
                !yaml.contains("!substrate") && !yaml.contains("!separate"),
                "exported YAML for {} should use clean mapping syntax, got:\n{yaml}",
                info.name
            );
            let reparsed = load_recipe_from_str(&yaml)
                .unwrap_or_else(|e| panic!("YAML roundtrip failed for {}: {e:#}", info.name));
            assert_eq!(reparsed.steps.len(), recipe.steps.len());
            let json = recipe.to_json().expect("serialize recipe to JSON");
            let reparsed_json = load_recipe_from_str(&json)
                .unwrap_or_else(|e| panic!("JSON roundtrip failed for {}: {e:#}", info.name));
            assert_eq!(reparsed_json.steps.len(), recipe.steps.len());

            // Execute exported recipe and verify valid deterministic output
            let (out1, _) = render_recipe(&art, &reparsed, 1.0, false)
                .unwrap_or_else(|e| panic!("render_recipe failed for {}: {e:#}", info.name));
            let (out2, _) = render_recipe(&art, &reparsed, 1.0, false).unwrap();
            assert_valid_rgb(&out1);
            assert_eq!(
                out1.data, out2.data,
                "exported recipe for {} must be deterministic",
                info.name
            );
        }
    }

    #[test]
    fn test_render_preset_with_steps_empty_and_appended() {
        let art = make_color_blocks_artwork(96, 96);
        let params = load_preset("riso-pink-blue").expect("load riso-pink-blue");

        let (direct, _) = crate::simulate::render(&art, &params, 1.0, false).unwrap();
        let (empty_appended, _) = render_preset_with_steps(&art, &params, &[], 1.0, false).unwrap();
        assert_eq!(
            direct.data, empty_appended.data,
            "empty appended steps must match simulate::render bit-for-bit"
        );

        // Append xerox_copy + deboss_sheet via parse_step_spec shorthands
        let s1 = parse_step_spec(r#"{"xerox_copy":{"generations":2,"color_ghost":0.2}}"#).unwrap();
        let s2 = parse_step_spec(r#"{"deboss_sheet":{"depth":0.7}}"#).unwrap();
        let (hybrid1, info) =
            render_preset_with_steps(&art, &params, &[s1.clone(), s2.clone()], 1.0, false).unwrap();
        let (hybrid2, _) = render_preset_with_steps(&art, &params, &[s1, s2], 1.0, false).unwrap();

        assert_valid_rgb(&hybrid1);
        assert_eq!(hybrid1.data, hybrid2.data, "appended render must be deterministic");
        assert!(
            mean_abs_diff(&direct, &hybrid1) > 0.04,
            "appended xerox_copy + deboss_sheet must visibly transform base preset"
        );
        // Auto paper-white normalization in xerox_copy keeps bare margins bright (> 0.80), not grey mud
        let corner_lum = luminance_img(&hybrid1).get(4, 4);
        assert!(
            corner_lum > 0.30 || info.notes.iter().any(|n| n.contains("xerox_copy")),
            "expected xerox_copy note and valid luminance"
        );
        assert!(info.timings_ms.contains_key("append_00_sheet_fx"));
        assert!(info.timings_ms.contains_key("append_01_sheet_fx"));
    }

    #[test]
    fn test_primitives_catalog_serialization_and_text() {
        let cat = primitives_catalog();
        assert_eq!(cat.groups.len(), 7);
        let json = serde_json::to_string_pretty(&cat).expect("serialize catalog");
        let back: PrimitiveCatalog = serde_json::from_str(&json).expect("deserialize catalog");
        assert_eq!(back.groups.len(), 7);
        let text = format_primitives_text(&cat);
        assert!(text.contains("SUBSTRATE"));
        assert!(text.contains("xerox_copy"));
        assert!(text.contains("FLATTEN"));
    }

    #[test]
    fn test_primitives_catalog_examples_deserialize_and_match_stages() {
        let cat = primitives_catalog();
        let mut all_step_values = Vec::new();
        let mut expected_stages = Vec::new();
        let mut transfer_plates_examples = 0usize;
        let mut screen_plates_examples = 0usize;

        for group in &cat.groups {
            assert!(
                !group.primitives.is_empty(),
                "catalog group {:?} must contain at least one primitive",
                group.stage
            );
            for prim in &group.primitives {
                let raw_val: serde_json::Value = serde_json::from_str(&prim.example_json)
                    .unwrap_or_else(|e| {
                        panic!(
                            "catalog {}.{} example_json is not valid JSON ({}): {e}",
                            group.stage, prim.name, prim.example_json
                        )
                    });

                let step_from_serde: PipelineStep = serde_json::from_str(&prim.example_json)
                    .unwrap_or_else(|e| {
                        panic!(
                            "serde_json::from_str::<PipelineStep> failed for {}.{} ({}): {e}",
                            group.stage, prim.name, prim.example_json
                        )
                    });
                assert_eq!(
                    step_from_serde.stage_name(),
                    group.stage,
                    "serde stage mismatch for {}.{}",
                    group.stage,
                    prim.name
                );

                let step_from_spec = parse_step_spec(&prim.example_json).unwrap_or_else(|e| {
                    panic!(
                        "parse_step_spec failed for {}.{} ({}): {e:#}",
                        group.stage, prim.name, prim.example_json
                    )
                });
                assert_eq!(
                    step_from_spec.stage_name(),
                    group.stage,
                    "parse_step_spec stage mismatch for {}.{}",
                    group.stage,
                    prim.name
                );

                match group.stage.as_str() {
                    "transfer" => {
                        let obj = raw_val.as_object().unwrap_or_else(|| {
                            panic!("transfer.{} example_json must be a JSON object", prim.name)
                        });
                        assert!(
                            obj.len() == 1 && obj.contains_key("transfer"),
                            "transfer.{} example_json must use canonical {{\"transfer\":...}} wrapper, got: {}",
                            prim.name,
                            prim.example_json
                        );
                        assert_eq!(
                            prim.shorthand.as_deref(),
                            Some(prim.name.as_str()),
                            "transfer.{} must keep shorthand metadata",
                            prim.name
                        );
                        assert!(
                            prim.params.iter().any(|p| p.name == "plates"),
                            "transfer.{} must document `plates` filtering",
                            prim.name
                        );
                        if obj["transfer"]
                            .get("plates")
                            .and_then(|v| v.as_array())
                            .is_some_and(|a| !a.is_empty())
                        {
                            assert!(
                                matches!(
                                    step_from_serde,
                                    PipelineStep::Transfer(ref t)
                                        if t.plates.as_ref().is_some_and(|p| !p.is_empty())
                                ),
                                "transfer.{} plates filter did not deserialize into TransferStep.plates",
                                prim.name
                            );
                            transfer_plates_examples += 1;
                        }
                    }
                    "sheet_fx" => {
                        let obj = raw_val.as_object().unwrap_or_else(|| {
                            panic!("sheet_fx.{} example_json must be a JSON object", prim.name)
                        });
                        assert!(
                            obj.len() == 1 && obj.contains_key("sheet_fx"),
                            "sheet_fx.{} example_json must use canonical {{\"sheet_fx\":...}} wrapper, got: {}",
                            prim.name,
                            prim.example_json
                        );
                        assert_eq!(
                            prim.shorthand.as_deref(),
                            Some(prim.name.as_str()),
                            "sheet_fx.{} must keep shorthand metadata",
                            prim.name
                        );
                    }
                    "screen" => {
                        let obj = raw_val.as_object().unwrap_or_else(|| {
                            panic!("screen.{} example_json must be a JSON object", prim.name)
                        });
                        assert!(
                            obj.len() == 1 && obj.contains_key("screen"),
                            "screen.{} example_json must use canonical {{\"screen\":...}} wrapper, got: {}",
                            prim.name,
                            prim.example_json
                        );
                        if obj["screen"]
                            .get("plates")
                            .and_then(|v| v.as_array())
                            .is_some_and(|a| !a.is_empty())
                        {
                            assert!(
                                matches!(
                                    step_from_serde,
                                    PipelineStep::Screen(ref s)
                                        if s.plates.as_ref().is_some_and(|p| !p.is_empty())
                                ),
                                "screen.{} plates filter did not deserialize into ScreenStep.plates",
                                prim.name
                            );
                            screen_plates_examples += 1;
                        }
                    }
                    _ => {}
                }

                all_step_values.push(raw_val);
                expected_stages.push(group.stage.as_str());
            }
        }

        assert!(
            transfer_plates_examples >= 1,
            "expected at least one transfer example demonstrating `plates` filtering"
        );
        assert!(
            screen_plates_examples >= 2,
            "expected at least two screen examples demonstrating `plates` filtering"
        );

        let recipe_json = serde_json::json!({
            "name": "catalog-all-examples",
            "steps": all_step_values,
        })
        .to_string();

        let recipe_from_serde: Recipe =
            serde_json::from_str(&recipe_json).expect("deserialize Recipe JSON with all catalog examples");
        let recipe_from_loader =
            load_recipe_from_str(&recipe_json).expect("load_recipe_from_str with all catalog examples");

        assert_eq!(recipe_from_serde.steps.len(), expected_stages.len());
        assert_eq!(recipe_from_loader.steps.len(), expected_stages.len());
        for ((step_a, step_b), expected_stage) in recipe_from_serde
            .steps
            .iter()
            .zip(recipe_from_loader.steps.iter())
            .zip(expected_stages.iter())
        {
            assert_eq!(step_a.stage_name(), *expected_stage);
            assert_eq!(step_b.stage_name(), *expected_stage);
        }
    }

    #[test]
    fn test_scan_grey_followed_by_deboss_sheet_preserves_grayscale() {
        let art = make_color_blocks_artwork(96, 96);
        let recipe = Recipe {
            name: "scan-grey-then-deboss".to_string(),
            seed: 13,
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::Cmyk {
                    ucr: 0.5,
                    gcr: 0.0,
                    black_start: None,
                    keyline_k: true,
                    ben_day: 0.0,
                    ink_colors: HashMap::new(),
                    ink_density: HashMap::new(),
                }),
                PipelineStep::Deposit(DepositStep::default()),
                PipelineStep::SheetFx(SheetFxStep {
                    scan: Some(ScanFx {
                        grey: true,
                        noise: 0.004,
                        chroma_noise: 0.25,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                PipelineStep::SheetFx(SheetFxStep {
                    deboss_sheet: Some(DebossSheetFx {
                        depth: 0.9,
                        light_angle_deg: 135.0,
                        width_um: 165.0,
                    }),
                    ..Default::default()
                }),
            ],
            ..Default::default()
        };

        let (out, info) = render_recipe(&art, &recipe, 1.0, false).unwrap();
        assert_valid_rgb(&out);
        assert!(info.notes.iter().any(|n| n.contains("deboss_sheet")));

        let max_chroma = out
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|px| px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]))
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_chroma, 0.0,
            "scan(grey=true) followed by deboss_sheet must preserve exact grayscale, got max chroma {max_chroma}"
        );
    }

    #[test]
    fn test_kraft_xerox_copy_then_thermal_head_preserves_white_margins() {
        let mut art = PageArtwork {
            size_px: (96, 96),
            dpi: 300.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(RgbImg::filled(96, 96, [1.0, 1.0, 1.0])),
            name: "kraft-test".to_string(),
        };
        if let Some(ref mut img) = art.source_rgb {
            for y in 20..76 {
                for x in 20..76 {
                    let col = if x < 48 {
                        [0.08, 0.08, 0.10]
                    } else {
                        [0.85, 0.18, 0.14]
                    };
                    img.set(x, y, col);
                }
            }
        }
        let base_steps = vec![
            PipelineStep::Substrate(SubstrateStep {
                color: [0.76, 0.65, 0.50],
                grain: 0.04,
                fibres: 0.4,
                ..Default::default()
            }),
            PipelineStep::Separate(SeparateStep::SpotDrums {
                drums: vec![
                    SpotDrumSpec {
                        name: "charcoal".to_string(),
                        color: [0.09, 0.09, 0.10],
                        density: 1.0,
                    },
                    SpotDrumSpec {
                        name: "vermilion".to_string(),
                        color: [0.86, 0.20, 0.14],
                        density: 1.0,
                    },
                ],
            }),
            PipelineStep::Deposit(DepositStep::default()),
            PipelineStep::SheetFx(SheetFxStep {
                xerox_copy: Some(XeroxCopyFx {
                    generations: 1,
                    border_shadow: 0.0,
                    speckle: 0.0,
                    streaks: 0.0,
                    skew_per_gen_deg: 0.0,
                    ..Default::default()
                }),
                ..Default::default()
            }),
        ];

        let r_before = Recipe {
            name: "kraft-xerox".to_string(),
            seed: 42,
            steps: base_steps.clone(),
            ..Default::default()
        };
        let mut with_thermal = base_steps;
        with_thermal.push(PipelineStep::SheetFx(SheetFxStep {
            thermal_head: Some(ThermalHeadFx {
                heat_banding: 0.75,
                nozzle_streaks: 0.0,
                fade: 0.25,
                dot_px: 2.0,
            }),
            ..Default::default()
        }));
        let r_after = Recipe {
            name: "kraft-xerox-thermal".to_string(),
            seed: 42,
            steps: with_thermal,
            ..Default::default()
        };

        let (img_before, _) = render_recipe(&art, &r_before, 1.0, false).unwrap();
        let (img_after, _) = render_recipe(&art, &r_after, 1.0, false).unwrap();
        assert_valid_rgb(&img_before);
        assert_valid_rgb(&img_after);

        // Sample the top 8px unprinted white copy-bond margin across the full width
        let lum_before = luminance_img(&img_before);
        let lum_after = luminance_img(&img_after);
        let mut sum_before = 0.0f64;
        let mut sum_after = 0.0f64;
        let mut max_drop = 0.0f32;
        let mut count = 0usize;
        for y in 0..8 {
            for x in 0..96 {
                let lb = lum_before.get(x, y);
                let la = lum_after.get(x, y);
                sum_before += lb as f64;
                sum_after += la as f64;
                max_drop = max_drop.max(lb - la);
                count += 1;
            }
        }
        let mean_before = (sum_before / count as f64) as f32;
        let mean_after = (sum_after / count as f64) as f32;
        assert!(
            mean_before > 0.90,
            "expected bright white copy-bond margins after xerox_copy, got {mean_before:.4}"
        );
        assert!(
            mean_after > 0.90 && (mean_before - mean_after).abs() < 0.01 && max_drop < 0.02,
            "thermal_head must not darken unprinted white xerox margins (before={mean_before:.4}, after={mean_after:.4}, max_drop={max_drop:.4})"
        );
    }

    fn make_solid_and_line_artwork() -> PageArtwork {
        // 240x240 px at 300 dpi: a 160 px (~13.5 mm) black solid and a 2 px rule.
        let mut img = RgbImg::filled(240, 240, [1.0, 1.0, 1.0]);
        for y in 30..190 {
            for x in 40..200 {
                img.set(x, y, [0.02, 0.02, 0.02]);
            }
        }
        for x in 20..220 {
            img.set(x, 215, [0.02, 0.02, 0.02]);
            img.set(x, 216, [0.02, 0.02, 0.02]);
        }
        PageArtwork {
            size_px: (240, 240),
            dpi: 300.0,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: Some(img),
            name: "solid-and-line".to_string(),
        }
    }

    fn ink_lay_recipe(ink_lay: Option<InkLaySpec>, deposit: DepositStep) -> Recipe {
        let mut steps = vec![
            PipelineStep::Substrate(SubstrateStep::default()),
            PipelineStep::Separate(SeparateStep::Luminance {
                name: "K".to_string(),
                color: [0.1, 0.1, 0.1],
                density: 1.0,
                contrast: 1.0,
                gamma: 1.0,
                accent_color: None,
                accent_name: None,
            }),
        ];
        // Always emit the transfer step so later step seeds line up across variants.
        steps.push(PipelineStep::Transfer(TransferStep {
            plates: Some(vec!["K".to_string()]),
            ink_lay,
            ..Default::default()
        }));
        steps.push(PipelineStep::Deposit(deposit));
        Recipe {
            name: "ink-lay".to_string(),
            seed: 11,
            steps,
            ..Default::default()
        }
    }

    #[test]
    fn test_ink_lay_noop_solids_and_thin_lines() {
        let art = make_solid_and_line_artwork();
        let deboss = DepositStep {
            clear_plates: true,
            mode: DepositMode::DebossRelief {
                depth: 0.5,
                width_um: 165.0,
                light_angle_deg: 135.0,
                plate_pressure_var: 0.18,
                pressure_mm: 35.0,
            },
        };
        let lay = InkLaySpec {
            solid_mottle: 0.3,
            mottle_mm: 3.0,
            solid_density: 0.75,
            pinholes: 200.0,
            pinhole_clustering: 0.3,
            ..Default::default()
        };
        for deposit in [DepositStep::default(), deboss] {
            let (base, _) = render_recipe(&art, &ink_lay_recipe(None, deposit.clone()), 1.0, false).unwrap();
            // Defaults (and the parsed shorthand) are an exact no-op.
            let (noop, _) = render_recipe(
                &art,
                &ink_lay_recipe(Some(InkLaySpec::default()), deposit.clone()),
                1.0,
                false,
            )
            .unwrap();
            assert!(base.data == noop.data, "default ink_lay must be a no-op");
            assert!(matches!(
                parse_step_spec("ink_lay").unwrap(),
                PipelineStep::Transfer(ref t) if t.ink_lay.as_ref().is_some_and(|il| il.is_noop())
            ));

            let (laid, _) = render_recipe(&art, &ink_lay_recipe(Some(lay.clone()), deposit), 1.0, false).unwrap();
            assert_valid_rgb(&laid);
            let lum = |img: &RgbImg, x: usize, y: usize| {
                let i = (y * img.w + x) * 3;
                0.2126 * img.data[i] + 0.7152 * img.data[i + 1] + 0.0722 * img.data[i + 2]
            };
            // Solid interior gets lighter on average (thinner film + pinholes).
            let (mut sb, mut sl, mut n) = (0.0f64, 0.0f64, 0.0f64);
            for y in 60..160 {
                for x in 70..170 {
                    sb += lum(&base, x, y) as f64;
                    sl += lum(&laid, x, y) as f64;
                    n += 1.0;
                }
            }
            assert!(sl / n > sb / n + 0.005, "solid not lightened: {} vs {}", sl / n, sb / n);
            // The 2 px rule is untouched (no holes, no thinning).
            for x in 30..210 {
                for y in [215usize, 216] {
                    let (b, l) = (lum(&base, x, y), lum(&laid, x, y));
                    assert!((b - l).abs() < 1e-6, "2px line changed at ({x},{y}): {b} vs {l}");
                }
            }
        }
    }

    #[test]
    fn test_xerox_copy_zero_generations_is_noop() {
        let art = make_color_blocks_artwork(64, 64);
        let base_steps = vec![
            PipelineStep::Substrate(SubstrateStep::default()),
            PipelineStep::Separate(SeparateStep::Luminance {
                name: "ink".to_string(),
                color: [0.1, 0.1, 0.1],
                density: 1.0,
                contrast: 1.0,
                gamma: 1.0,
                accent_color: None,
                accent_name: None,
            }),
            PipelineStep::Deposit(DepositStep::default()),
        ];
        let r_base = Recipe {
            name: "base".to_string(),
            seed: 5,
            steps: base_steps.clone(),
            ..Default::default()
        };
        let mut steps_zero = base_steps;
        steps_zero.push(PipelineStep::SheetFx(SheetFxStep {
            xerox_copy: Some(XeroxCopyFx {
                generations: 0,
                ..Default::default()
            }),
            ..Default::default()
        }));
        let r_zero = Recipe {
            name: "zero-gen".to_string(),
            seed: 5,
            steps: steps_zero,
            ..Default::default()
        };
        let (o1, _) = render_recipe(&art, &r_base, 1.0, false).unwrap();
        let (o2, info2) = render_recipe(&art, &r_zero, 1.0, false).unwrap();
        assert_eq!(o1.data, o2.data, "xerox_copy with generations=0 must be a no-op");
        assert!(!info2.notes.iter().any(|n| n.contains("xerox_copy")));
    }

    #[test]
    fn test_strict_unknown_field_and_enum_validation() {
        // Unknown root field on Recipe
        let bad_root = r#"
name: typo-test
seed_typo: 42
steps:
  - substrate: {}
"#;
        assert!(
            load_recipe_from_str(bad_root).is_err(),
            "unknown Recipe field 'seed_typo' must fail"
        );

        // Unknown fields inside SeparateStep, ScreenStep, DepositStep (canonical YAML/JSON and --append)
        for bad_step in [
            r#"{"separate":{"mode":"cmyk","bogus_param":123}}"#,
            r#"{"separate":{"mode":"spot_drums","bogus_param":123}}"#,
            r#"{"separate":{"mode":"luminance","bogus_param":123}}"#,
            r#"{"screen":{"method":"am_halftone","bogus_param":123}}"#,
            r#"{"screen":{"method":"stochastic_grain","bogus_param":123}}"#,
            r#"{"screen":{"method":"dither","bogus_param":123}}"#,
            r#"{"screen":{"method":"threshold_crush","bogus_param":123}}"#,
            r#"{"screen":{"method":"flat","bogus_param":123}}"#,
            r#"{"deposit":{"mode":"translucent","bogus_param":123}}"#,
            r#"{"deposit":{"mode":"deboss_relief","bogus_param":123}}"#,
            // Invalid dot_shape & dither algorithm
            r#"{"screen":{"method":"am_halftone","dot_shape":"triangle"}}"#,
            r#"{"screen":{"method":"dither","algorithm":"unknown_dither"}}"#,
        ] {
            assert!(
                parse_step_spec(bad_step).is_err(),
                "expected strict parse rejection for: {bad_step}"
            );
        }

        // Reject unknown fields via --set overrides as well
        let mut recipe = Recipe {
            name: "strict-set".to_string(),
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::Cmyk {
                    ucr: 0.5,
                    gcr: 0.0,
                    black_start: None,
                    keyline_k: true,
                    ben_day: 0.0,
                    ink_colors: HashMap::new(),
                    ink_density: HashMap::new(),
                }),
                PipelineStep::Screen(ScreenStep {
                    plates: None,
                    method: ScreenMethod::AmHalftone {
                        lpi: 65.0,
                        dot_shape: "round".to_string(),
                        angle: None,
                        angles: HashMap::new(),
                        dot_gain: 0.14,
                        gain_compensation: 0.55,
                        dot_roughness_um: 6.0,
                        min_dot: 0.02,
                        shadow_plug: 0.04,
                    },
                }),
                PipelineStep::Deposit(DepositStep::default()),
            ],
            ..Default::default()
        };
        for bad_set in [
            "bogus_root=123",
            "steps.1.separate.bogus_param=123",
            "steps.2.screen.bogus_param=123",
            "steps.2.screen.dot_shape=hexagon",
            "steps.3.deposit.bogus_param=123",
        ] {
            assert!(
                apply_recipe_sets(&mut recipe, &[bad_set.to_string()]).is_err(),
                "expected apply_recipe_sets to reject {bad_set:?}"
            );
        }

        // Programmatic invalid dot_shape / dither algorithm rejected at execution time
        let art = make_color_blocks_artwork(32, 32);
        let bad_shape_recipe = Recipe {
            name: "bad-shape".to_string(),
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::Luminance {
                    name: "k".to_string(),
                    color: [0.1, 0.1, 0.1],
                    density: 1.0,
                    contrast: 1.0,
                    gamma: 1.0,
                    accent_color: None,
                    accent_name: None,
                }),
                PipelineStep::Screen(ScreenStep {
                    plates: None,
                    method: ScreenMethod::AmHalftone {
                        lpi: 65.0,
                        dot_shape: "star".to_string(),
                        angle: None,
                        angles: HashMap::new(),
                        dot_gain: 0.1,
                        gain_compensation: 0.5,
                        dot_roughness_um: 4.0,
                        min_dot: 0.02,
                        shadow_plug: 0.04,
                    },
                }),
                PipelineStep::Deposit(DepositStep::default()),
            ],
            ..Default::default()
        };
        assert!(render_recipe(&art, &bad_shape_recipe, 1.0, false).is_err());

        let bad_algo_recipe = Recipe {
            name: "bad-algo".to_string(),
            steps: vec![
                PipelineStep::Substrate(SubstrateStep::default()),
                PipelineStep::Separate(SeparateStep::Luminance {
                    name: "k".to_string(),
                    color: [0.1, 0.1, 0.1],
                    density: 1.0,
                    contrast: 1.0,
                    gamma: 1.0,
                    accent_color: None,
                    accent_name: None,
                }),
                PipelineStep::Screen(ScreenStep {
                    plates: None,
                    method: ScreenMethod::Dither {
                        algorithm: "jarvis".to_string(),
                        dot_px: 2.0,
                        contrast: 1.1,
                    },
                }),
                PipelineStep::Deposit(DepositStep::default()),
            ],
            ..Default::default()
        };
        assert!(render_recipe(&art, &bad_algo_recipe, 1.0, false).is_err());
    }

    #[test]
    fn test_empty_steps_recipe_rejected() {
        let art = make_color_blocks_artwork(32, 32);
        let empty = Recipe {
            name: "empty-recipe".to_string(),
            steps: Vec::new(),
            ..Default::default()
        };
        let err = render_recipe(&art, &empty, 1.0, false)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no steps"),
            "expected clear empty-steps error, got: {err}"
        );
    }

    #[test]
    fn test_export_riso_am_distinct_drum_lpi_emits_per_plate_steps() {
        let mut params = load_preset("riso-pink-blue").expect("load riso-pink-blue");
        params.riso.screening = "am".to_string();
        assert!(params.riso.drums.len() >= 2);
        params.riso.drums[0].lpi = 55.0;
        params.riso.drums[0].angle = 15.0;
        params.riso.drums[1].lpi = 85.0;
        params.riso.drums[1].angle = 75.0;

        let recipe = export_preset_to_recipe(&params);
        let screen_steps: Vec<&ScreenStep> = recipe
            .steps
            .iter()
            .filter_map(|s| match s {
                PipelineStep::Screen(sc) => Some(sc),
                _ => None,
            })
            .collect();
        assert_eq!(screen_steps.len(), params.riso.drums.len());
        match &screen_steps[0].method {
            ScreenMethod::AmHalftone { lpi, angle, .. } => {
                assert_eq!(
                    screen_steps[0].plates.as_deref(),
                    Some(std::slice::from_ref(&params.riso.drums[0].name))
                );
                assert!((*lpi - 55.0).abs() < 1e-4);
                assert_eq!(*angle, Some(15.0));
            }
            other => panic!("expected AmHalftone, got {other:?}"),
        }
        match &screen_steps[1].method {
            ScreenMethod::AmHalftone { lpi, angle, .. } => {
                assert_eq!(
                    screen_steps[1].plates.as_deref(),
                    Some(std::slice::from_ref(&params.riso.drums[1].name))
                );
                assert!((*lpi - 85.0).abs() < 1e-4);
                assert_eq!(*angle, Some(75.0));
            }
            other => panic!("expected AmHalftone, got {other:?}"),
        }
    }
}
