//! Live print render engine, source loader, runs-store persistence, and latest-wins worker.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use papel::img::{self, GrayImg, RgbImg};
use papel::model::{self, PageArtwork, PressParams, RenderInfo};
use papel::pipeline::{self, PipelineStep, Recipe};
use papel::simulate;
use papel::spec;
use papel::store::{self, RunBundle, RunRecord};
use papel::typeset;
use serde_json::{json, Map, Value};

pub const PREVIEW_MAX_PX: usize = 1000;
pub const LOUPE_CROP_PX: usize = 520;
pub const THUMB_MAX_PX: usize = 128;

const LOUPE_PAD_PX: usize = 64;
const SAVE_JPEG_QUALITY: u8 = 92;

#[derive(Clone, Debug)]
pub struct LoadedSource {
    pub artwork: Arc<PageArtwork>,
    pub block: bool,
    pub seed: u64,
    pub input_path: Option<PathBuf>,
    pub is_fallback_render: bool,
    pub original_image_rgba: Option<(u32, u32, Arc<[u8]>)>,
    pub original_image_rgb: Option<Arc<RgbImg>>,
    pub saved_params: Option<PressParams>,
    pub saved_recipe: Option<Recipe>,
    pub saved_recipe_path: Option<PathBuf>,
    pub is_recipe_run: bool,
    pub saved_appended_steps: Vec<PipelineStep>,
    pub slot: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RenderRequest {
    pub seq: u64,
    pub run_id: String,
    pub artwork: Arc<PageArtwork>,
    pub params: PressParams,
    pub recipe: Option<Recipe>,
    pub appended_steps: Vec<PipelineStep>,
    pub block: bool,
    pub loupe: bool,
    /// Normalized focus center in [0.0, 1.0] x [0.0, 1.0] for 1:1 loupe cropping.
    pub loupe_focus: [f32; 2],
    pub preview_max_px: usize,
}

#[derive(Clone, Debug)]
pub struct RenderResult {
    pub seq: u64,
    pub run_id: String,
    pub preset: String,
    pub loupe: bool,
    pub width: u32,
    pub height: u32,
    pub rgba: Arc<[u8]>,
    pub duration_ms: f64,
    pub image_dims_full: (usize, usize),
    pub error: Option<String>,
}

// ================================================================================================
// Pixel conversion, resizing & cropping helpers
// ================================================================================================

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    if v.is_finite() {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    } else {
        0
    }
}

/// Convert `RgbImg` (sRGB f32 [0..1]) to straight-alpha RGBA8 (`w * h * 4`).
pub fn rgb_img_to_rgba8(img: &RgbImg) -> Vec<u8> {
    let n_pix = img.w.saturating_mul(img.h);
    let mut out = Vec::with_capacity(n_pix * 4);
    for px in img.data.as_chunks::<3>().0.iter().take(n_pix) {
        out.push(f32_to_u8(px[0]));
        out.push(f32_to_u8(px[1]));
        out.push(f32_to_u8(px[2]));
        out.push(255);
    }
    out
}

fn resize_to_max_rgba(rgb: &RgbImg, max_px: usize) -> (u32, u32, Arc<[u8]>) {
    if rgb.w == 0 || rgb.h == 0 {
        return (0, 0, Arc::from([]));
    }
    let max_px = max_px.max(1);
    let long = rgb.w.max(rgb.h);
    if long > max_px {
        let scale = max_px as f32 / long as f32;
        let nw = ((rgb.w as f32 * scale).round() as usize).max(1);
        let nh = ((rgb.h as f32 * scale).round() as usize).max(1);
        let resized = img::resize_rgb(rgb, nw, nh);
        (
            resized.w as u32,
            resized.h as u32,
            Arc::from(rgb_img_to_rgba8(&resized)),
        )
    } else {
        (
            rgb.w as u32,
            rgb.h as u32,
            Arc::from(rgb_img_to_rgba8(rgb)),
        )
    }
}

/// Load an image file from disk and scale down to fit `max_px` longest side, returning `(w, h, rgba)`.
pub fn load_thumbnail_rgba(path: &Path, max_px: usize) -> Result<(u32, u32, Vec<u8>)> {
    let rgb = img::load_rgb_image(path)
        .with_context(|| format!("loading thumbnail '{}'", path.display()))?;
    if rgb.w == 0 || rgb.h == 0 {
        bail!("image '{}' has zero dimensions", path.display());
    }
    let max_px = max_px.max(1);
    let long = rgb.w.max(rgb.h);
    if long > max_px {
        let scale = max_px as f32 / long as f32;
        let nw = ((rgb.w as f32 * scale).round() as usize).max(1);
        let nh = ((rgb.h as f32 * scale).round() as usize).max(1);
        let resized = img::resize_rgb(&rgb, nw, nh);
        Ok((resized.w as u32, resized.h as u32, rgb_img_to_rgba8(&resized)))
    } else {
        Ok((rgb.w as u32, rgb.h as u32, rgb_img_to_rgba8(&rgb)))
    }
}

/// Compute the edge-clamped 1:1 loupe crop rectangle `(x0, y0, cw, ch)` centered at normalized
/// `focus` (`[fx, fy]` in `[0.0, 1.0]`, defaulting non-finite coordinates to `0.5`).
pub fn compute_loupe_crop_rect(
    img_w: usize,
    img_h: usize,
    focus: [f32; 2],
    crop_px: usize,
) -> (usize, usize, usize, usize) {
    if img_w == 0 || img_h == 0 {
        return (0, 0, 0, 0);
    }
    let target = crop_px.max(1);
    let cw = target.min(img_w);
    let ch = target.min(img_h);
    let fx = if focus[0].is_finite() {
        focus[0].clamp(0.0, 1.0)
    } else {
        0.5
    };
    let fy = if focus[1].is_finite() {
        focus[1].clamp(0.0, 1.0)
    } else {
        0.5
    };
    let cx = (fx * img_w as f32).round() as isize;
    let cy = (fy * img_h as f32).round() as isize;
    let max_x0 = (img_w - cw) as isize;
    let max_y0 = (img_h - ch) as isize;
    let x0 = (cx - (cw as isize) / 2).clamp(0, max_x0) as usize;
    let y0 = (cy - (ch as isize) / 2).clamp(0, max_y0) as usize;
    (x0, y0, cw, ch)
}

fn extract_rgba_rect(img: &RgbImg, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<u8> {
    if cw == 0 || ch == 0 || img.w == 0 || img.h == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(cw * ch * 4);
    for row in 0..ch {
        let y = (y0 + row).min(img.h - 1);
        let row_start = y * img.w * 3;
        for col in 0..cw {
            let x = (x0 + col).min(img.w - 1);
            let idx = row_start + x * 3;
            out.push(f32_to_u8(img.data[idx]));
            out.push(f32_to_u8(img.data[idx + 1]));
            out.push(f32_to_u8(img.data[idx + 2]));
            out.push(255);
        }
    }
    out
}

/// Crop a 1:1 pixel region centered at `focus` (`[fx, fy]` in 0..1) of size up to `crop_px x crop_px`
/// from `img` and return `(w, h, rgba8)`.
pub fn crop_loupe_rgba(img: &RgbImg, focus: [f32; 2], crop_px: usize) -> (u32, u32, Vec<u8>) {
    let (x0, y0, cw, ch) = compute_loupe_crop_rect(img.w, img.h, focus, crop_px);
    if cw == 0 || ch == 0 {
        return (0, 0, Vec::new());
    }
    let rgba = extract_rgba_rect(img, x0, y0, cw, ch);
    (cw as u32, ch as u32, rgba)
}

// ================================================================================================
// Source loading
// ================================================================================================

fn is_spec_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "yaml" | "yml" | "json"))
}

fn resolve_existing_file(raw: &str, base_dir: &Path) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = PathBuf::from(trimmed);
    if direct.is_file() {
        return Some(direct);
    }
    if !direct.is_absolute() {
        let joined = base_dir.join(&direct);
        if joined.is_file() {
            return Some(joined);
        }
    }
    None
}

fn generate_spec_artwork(
    preset_name: &str,
    fallback_type_preset: Option<&str>,
    loaded_spec: &spec::Spec,
    block: bool,
    seed: i64,
    layout_dpi: Option<f32>,
    slot: Option<&str>,
) -> Result<typeset::GeneratedPage> {
    let layout_mode = if block { "block" } else { "page" };
    if spec::load_type_preset(preset_name).is_ok() {
        return typeset::generate_artwork(
            preset_name,
            Some(loaded_spec),
            None,
            layout_mode,
            seed,
            layout_dpi,
            slot,
        );
    }
    let fallback_type = fallback_type_preset
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("literary-weekly-1960-bw");
    typeset::generate_artwork(
        fallback_type,
        Some(loaded_spec),
        None,
        layout_mode,
        seed,
        layout_dpi,
        slot,
    )
}

/// Reconstruct the source `PageArtwork` for a `RunRecord`:
/// - Reads sidecar `result.json` if present (extracting `seed`, `mode`, `page.dpi`, `page.slot`,
///   and optional `inputs.artwork` / `inputs.spec`).
/// - Uses `record.input` (or `inputs.spec`/`inputs.artwork` from JSON) if the file exists:
///   - `.yaml`/`.yml`/`.json` -> `spec::load_spec` + `typeset::generate_artwork` (matching CLI's fallback `type_preset` logic)
///   - image file -> `typeset::generate_direct_artwork`
/// - Falls back to loading `record.image` as direct artwork if the original input is missing/unavailable.
/// - Also loads `record.image` as `original_image_rgb` + `original_image_rgba` (preview-sized) for A/B comparison.
pub fn load_run_source(record: &RunRecord) -> Result<LoadedSource> {
    let run_dir = Path::new(&record.run_dir);
    let sidecar_path = record
        .json
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| run_dir.join("result.json"));

    let sidecar_doc: Option<Value> = std::fs::read_to_string(&sidecar_path)
        .ok()
        .and_then(|txt| serde_json::from_str::<Value>(&txt).ok());

    let seed: u64 = sidecar_doc
        .as_ref()
        .and_then(|doc| doc.get("seed"))
        .and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|n| n.max(0) as u64)))
        .unwrap_or(0);

    let block: bool = sidecar_doc
        .as_ref()
        .and_then(|doc| {
            doc.get("mode")
                .and_then(Value::as_str)
                .map(|m| m.eq_ignore_ascii_case("block"))
                .or_else(|| doc.get("block").and_then(Value::as_bool))
        })
        .unwrap_or(false);

    let json_dpi: Option<f32> = sidecar_doc
        .as_ref()
        .and_then(|doc| doc.pointer("/page/dpi"))
        .and_then(Value::as_f64)
        .map(|d| d as f32)
        .filter(|d| d.is_finite() && *d > 0.0);

    let json_slot: Option<String> = sidecar_doc
        .as_ref()
        .and_then(|doc| doc.pointer("/page/slot"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let saved_params: Option<PressParams> = sidecar_doc
        .as_ref()
        .and_then(|doc| doc.get("params"))
        .filter(|v| v.is_object())
        .and_then(|v| serde_json::from_value::<PressParams>(v.clone()).ok())
        .map(|mut p| {
            p.merge_defaults();
            p
        });

    let saved_recipe: Option<Recipe> = sidecar_doc
        .as_ref()
        .and_then(|doc| doc.get("recipe"))
        .filter(|v| v.is_object())
        .and_then(|v| serde_json::from_value::<Recipe>(v.clone()).ok());

    let has_recipe_path_field = sidecar_doc
        .as_ref()
        .is_some_and(|doc| doc.get("recipe_path").is_some());

    let saved_recipe_path: Option<PathBuf> = sidecar_doc
        .as_ref()
        .and_then(|doc| {
            doc.get("recipe_path")
                .or_else(|| doc.pointer("/inputs/recipe"))
                .and_then(Value::as_str)
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| resolve_existing_file(raw, run_dir).unwrap_or_else(|| PathBuf::from(raw)));

    let saved_appended_steps: Vec<PipelineStep> = sidecar_doc
        .as_ref()
        .and_then(|doc| doc.get("appended_steps"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| pipeline::parse_step_value(v.clone()).ok())
                .collect()
        })
        .unwrap_or_default();

    let seed_i64 = seed.min(i64::MAX as u64) as i64;

    let json_spec_path = sidecar_doc
        .as_ref()
        .and_then(|doc| doc.pointer("/inputs/spec"))
        .and_then(Value::as_str);

    let json_art_path = sidecar_doc
        .as_ref()
        .and_then(|doc| doc.pointer("/inputs/artwork"))
        .and_then(Value::as_str);

    let candidate_input = record
        .input
        .as_deref()
        .and_then(|p| resolve_existing_file(p, run_dir))
        .or_else(|| json_spec_path.and_then(|p| resolve_existing_file(p, run_dir)))
        .or_else(|| json_art_path.and_then(|p| resolve_existing_file(p, run_dir)));

    let preset_params = model::load_preset(&record.preset).ok();
    let is_recipe_run =
        has_recipe_path_field || (saved_recipe.is_some() && preset_params.is_none());
    let effective_dpi = json_dpi
        .or_else(|| {
            if is_recipe_run {
                saved_recipe
                    .as_ref()
                    .map(|r| r.dpi)
                    .filter(|d| d.is_finite() && *d > 0.0)
            } else {
                preset_params.as_ref().map(|p| p.page.dpi)
            }
        })
        .or_else(|| preset_params.as_ref().map(|p| p.page.dpi))
        .or_else(|| {
            saved_recipe
                .as_ref()
                .map(|r| r.dpi)
                .filter(|d| d.is_finite() && *d > 0.0)
        })
        .unwrap_or(300.0);

    // Load original rendered image for A/B comparison (and as fallback if original input is missing).
    let record_image_path = Path::new(&record.image);
    let original_rgb_loaded = img::load_rgb_image(record_image_path).ok();
    let (original_image_rgb, original_image_rgba) = match original_rgb_loaded {
        Some(rgb) => {
            let preview_rgba = resize_to_max_rgba(&rgb, PREVIEW_MAX_PX);
            (Some(Arc::new(rgb)), Some(preview_rgba))
        }
        None => (None, None),
    };

    // Attempt to reconstruct source artwork from the original spec or artwork input.
    if let Some(ref input_p) = candidate_input {
        let reconstructed = if is_spec_path(input_p) {
            let fallback_type = if is_recipe_run {
                saved_recipe
                    .as_ref()
                    .and_then(|r| r.type_preset.as_deref())
                    .or_else(|| {
                        preset_params
                            .as_ref()
                            .and_then(|p| p.meta.get("type_preset"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                    })
            } else {
                preset_params
                    .as_ref()
                    .and_then(|p| p.meta.get("type_preset"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| saved_recipe.as_ref().and_then(|r| r.type_preset.as_deref()))
            };
            spec::load_spec(input_p).and_then(|sp| {
                generate_spec_artwork(
                    &record.preset,
                    fallback_type,
                    &sp,
                    block,
                    seed_i64,
                    json_dpi,
                    json_slot.as_deref(),
                )
            })
        } else {
            typeset::generate_direct_artwork(input_p, effective_dpi, &record.preset, seed_i64)
        };

        if let Ok(generated) = reconstructed {
            return Ok(LoadedSource {
                artwork: Arc::new(generated.artwork),
                block,
                seed,
                input_path: Some(input_p.clone()),
                is_fallback_render: false,
                original_image_rgba,
                original_image_rgb,
                saved_params,
                saved_recipe,
                saved_recipe_path,
                is_recipe_run,
                saved_appended_steps,
                slot: json_slot,
            });
        }
    }

    // Fallback: use the run's rendered image as direct artwork.
    let fallback_art = if let Some(ref rgb) = original_image_rgb {
        let alpha = GrayImg::filled(rgb.w, rgb.h, 1.0);
        let mut art = PageArtwork::from_color_image(rgb, &alpha, effective_dpi);
        art.name = format!("{}:fallback:{}", record.preset, seed);
        art
    } else {
        let generated = typeset::generate_direct_artwork(
            record_image_path,
            effective_dpi,
            &record.preset,
            seed_i64,
        )
        .with_context(|| {
            format!(
                "failed to load source or fallback image '{}' for run '{}'",
                record.image, record.run_id
            )
        })?;
        generated.artwork
    };

    Ok(LoadedSource {
        artwork: Arc::new(fallback_art),
        block,
        seed,
        input_path: None,
        is_fallback_render: true,
        original_image_rgba,
        original_image_rgb,
        saved_params,
        saved_recipe,
        saved_recipe_path,
        is_recipe_run,
        saved_appended_steps,
        slot: json_slot,
    })
}

// ================================================================================================
// Synchronous render execution (full preview + 1:1 padded loupe)
// ================================================================================================

fn render_via_pipeline_or_preset(
    art: &PageArtwork,
    params: &PressParams,
    recipe: Option<&Recipe>,
    appended_steps: &[PipelineStep],
    scale: f32,
    block: bool,
) -> Result<(RgbImg, RenderInfo)> {
    if let Some(base_recipe) = recipe {
        let mut effective = base_recipe.clone();
        effective.seed = params.page.seed;
        if !appended_steps.is_empty() {
            effective.steps.extend(appended_steps.iter().cloned());
        }
        pipeline::render_recipe(art, &effective, scale, block)
    } else if !appended_steps.is_empty() {
        pipeline::render_preset_with_steps(art, params, appended_steps, scale, block)
    } else {
        simulate::render(art, params, scale, block)
    }
}

/// Synchronous render (used by both the background worker and headless `--screenshot` mode).
/// - When `req.loupe` is true: crops a 1:1 full-resolution region of `artwork` (with padding margin
///   so edge filters/halftones/misregistration don't clip, e.g. 64px pad around `LOUPE_CROP_PX`), renders at
///   `scale = 1.0` (`block = true` so page borders/gutter don't distort the local 1:1 patch), and trims the padding
///   to return crisp 1:1 full-DPI pixels.
/// - When `req.loupe` is false: renders the full artwork scaled to `req.preview_max_px` longest side.
pub fn execute_render(req: &RenderRequest) -> RenderResult {
    let t0 = Instant::now();
    let (aw, ah) = req.artwork.size_px;
    let preset = req
        .recipe
        .as_ref()
        .map(|r| r.name.clone())
        .filter(|n| !n.trim().is_empty())
        .unwrap_or_else(|| req.params.name.clone());

    if aw == 0 || ah == 0 {
        return RenderResult {
            seq: req.seq,
            run_id: req.run_id.clone(),
            preset,
            loupe: req.loupe,
            width: 0,
            height: 0,
            rgba: Arc::from([]),
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            image_dims_full: (aw, ah),
            error: Some("artwork has zero dimensions".to_string()),
        };
    }

    let rendered: Result<(u32, u32, Vec<u8>)> = if req.loupe {
        let (x0, y0, cw, ch) = compute_loupe_crop_rect(aw, ah, req.loupe_focus, LOUPE_CROP_PX);
        let px0 = x0.saturating_sub(LOUPE_PAD_PX);
        let py0 = y0.saturating_sub(LOUPE_PAD_PX);
        let px1 = (x0 + cw + LOUPE_PAD_PX).min(aw);
        let py1 = (y0 + ch + LOUPE_PAD_PX).min(ah);
        let pw = (px1 - px0).max(1);
        let ph = (py1 - py0).max(1);

        let cropped_art = simulate::crop_artwork(
            &req.artwork,
            [px0 as f32, py0 as f32, pw as f32, ph as f32],
        );

        let loupe_params = if req.recipe.is_none() && !req.block {
            simulate::page_variant(&req.params)
        } else {
            req.params.clone()
        };

        render_via_pipeline_or_preset(
            &cropped_art,
            &loupe_params,
            req.recipe.as_ref(),
            &req.appended_steps,
            1.0,
            true,
        )
        .map(|(rgb, _info)| {
            if rgb.w == 0 || rgb.h == 0 {
                return (0, 0, Vec::new());
            }
            let trim_x = (x0 - px0).min(rgb.w - 1);
            let trim_y = (y0 - py0).min(rgb.h - 1);
            let out_w = cw.min(rgb.w - trim_x);
            let out_h = ch.min(rgb.h - trim_y);
            if out_w == 0 || out_h == 0 {
                return (0, 0, Vec::new());
            }
            let rgba = extract_rgba_rect(&rgb, trim_x, trim_y, out_w, out_h);
            (out_w as u32, out_h as u32, rgba)
        })
    } else {
        let max_px = req.preview_max_px.max(1);
        let long_side = aw.max(ah).max(1) as f32;
        let scale = (max_px as f32 / long_side).min(1.0);
        render_via_pipeline_or_preset(
            &req.artwork,
            &req.params,
            req.recipe.as_ref(),
            &req.appended_steps,
            scale,
            req.block,
        )
        .map(|(rgb, _info)| (rgb.w as u32, rgb.h as u32, rgb_img_to_rgba8(&rgb)))
    };

    let duration_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match rendered {
        Ok((w, h, rgba)) => RenderResult {
            seq: req.seq,
            run_id: req.run_id.clone(),
            preset,
            loupe: req.loupe,
            width: w,
            height: h,
            rgba: Arc::from(rgba),
            duration_ms,
            image_dims_full: (aw, ah),
            error: None,
        },
        Err(err) => RenderResult {
            seq: req.seq,
            run_id: req.run_id.clone(),
            preset,
            loupe: req.loupe,
            width: 0,
            height: 0,
            rgba: Arc::from([]),
            duration_ms,
            image_dims_full: (aw, ah),
            error: Some(format!("{err:#}")),
        },
    }
}

// ================================================================================================
// Non-destructive Save Run & Sample Run generation
// ================================================================================================

fn round_dp(v: f64, dp: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let f = 10.0_f64.powi(dp);
    let r = (v * f).round() / f;
    if r == 0.0 { 0.0 } else { r }
}

fn abs_path_string(path: &Path) -> String {
    store::absolutize_path(path).display().to_string()
}

fn build_stage_timings_json(info: &RenderInfo) -> Value {
    let mut map = Map::new();
    let mut sum_without_total = 0.0_f64;
    let mut keys: Vec<&String> = info.timings_ms.keys().collect();
    keys.sort();
    for k in keys {
        let v = info.timings_ms[k];
        if k != "total" {
            sum_without_total += v;
        }
        map.insert(k.clone(), json!(round_dp(v, 2)));
    }
    if !map.contains_key("total") {
        map.insert("total".to_string(), json!(round_dp(sum_without_total, 2)));
    }
    Value::Object(map)
}

/// Removes a newly allocated run bundle directory on early error before indexing.
struct BundleCleanupGuard {
    run_dir: Option<PathBuf>,
}

impl BundleCleanupGuard {
    fn new(bundle: &RunBundle) -> Self {
        Self {
            run_dir: Some(bundle.run_dir.clone()),
        }
    }

    fn disarm(&mut self) {
        self.run_dir = None;
    }
}

impl Drop for BundleCleanupGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.run_dir.take() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// Non-destructive Save Run: renders at full resolution (`scale = 1.0`), allocates a fresh run bundle
/// via `store::allocate_run_bundle`, writes `render.jpg` + `result.json` (recording preset, seed, mode,
/// timings, `params` snapshot, `appended_steps`, equivalent `recipe`, `parent_run_id`, and `inputs`),
/// and appends to `index.jsonl`. Returns the newly created `RunRecord`.
pub fn save_tweaked_run(
    store_root: &Path,
    source: &LoadedSource,
    params: &PressParams,
    recipe: Option<&Recipe>,
    appended_steps: &[PipelineStep],
    parent_run_id: Option<&str>,
    tag: Option<&str>,
) -> Result<RunRecord> {
    let t_all = Instant::now();
    let (rgb, info) = render_via_pipeline_or_preset(
        &source.artwork,
        params,
        recipe,
        appended_steps,
        1.0,
        source.block,
    )
    .context("rendering full-resolution image for saved run")?;

    let (spec_arg, art_arg) = match source.input_path.as_deref() {
        Some(p) if is_spec_path(p) => (Some(p), None),
        Some(p) => (None, Some(p)),
        None => (None, None),
    };

    let preset_name = recipe
        .map(|r| r.name.as_str())
        .filter(|n| !n.trim().is_empty())
        .or_else(|| {
            let n = params.name.as_str();
            if n.trim().is_empty() { None } else { Some(n) }
        })
        .unwrap_or("custom");

    let bundle =
        store::allocate_run_bundle(store_root, "render", preset_name, spec_arg, art_arg)
            .context("allocating run bundle")?;
    let mut cleanup_guard = BundleCleanupGuard::new(&bundle);

    img::save_rgb_image(&bundle.image_path, &rgb, SAVE_JPEG_QUALITY).with_context(|| {
        format!(
            "saving full-resolution render to '{}'",
            bundle.image_path.display()
        )
    })?;

    let session = store::resolve_session(None);
    let clean_tag = tag
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let clean_parent = parent_run_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let mode_str = if source.block { "block" } else { "page" };
    let slot_str = source
        .slot
        .as_deref()
        .unwrap_or(if spec_arg.is_some() { "full" } else { "artwork" });
    let (aw, ah) = source.artwork.size_px;

    let mut doc = json!({
        "tool": { "name": "papel-studio", "version": env!("CARGO_PKG_VERSION") },
        "command": "render",
        "run_id": bundle.run_id,
        "run_dir": abs_path_string(&bundle.run_dir),
        "created_at": bundle.created_at,
        "image": abs_path_string(&bundle.image_path),
        "json": abs_path_string(&bundle.json_path),
        "preset": preset_name,
        "mode": mode_str,
        "seed": params.page.seed,
        "parent_run_id": clean_parent,
        "session": session,
        "tag": clean_tag,
        "inputs": {
            "spec": spec_arg.map(abs_path_string),
            "artwork": art_arg.map(abs_path_string),
            "is_fallback_render": source.is_fallback_render,
        },
        "page": {
            "size_px": [aw, ah],
            "dpi": round_dp(source.artwork.dpi as f64, 2),
            "image_px": [rgb.w, rgb.h],
            "slot": slot_str,
        },
        "timings_ms": build_stage_timings_json(&info),
    });

    if let Some(obj) = doc.as_object_mut() {
        if recipe.is_none() {
            let params_snapshot =
                serde_json::to_value(params).context("serializing PressParams snapshot")?;
            obj.insert("params".to_string(), params_snapshot);
        }

        if !appended_steps.is_empty() {
            obj.insert(
                "appended_steps".to_string(),
                serde_json::to_value(appended_steps).context("serializing appended_steps")?,
            );
        }

        let persisted_recipe: Option<Recipe> = if let Some(base_recipe) = recipe {
            let mut full = base_recipe.clone();
            full.seed = params.page.seed;
            if !appended_steps.is_empty() {
                full.steps.extend(appended_steps.iter().cloned());
            }
            Some(full)
        } else if !appended_steps.is_empty() {
            let mut full = pipeline::export_preset_to_recipe(params);
            full.steps.extend(appended_steps.iter().cloned());
            Some(full)
        } else {
            None
        };

        if let Some(full_recipe) = persisted_recipe {
            obj.insert(
                "recipe".to_string(),
                serde_json::to_value(&full_recipe).context("serializing recipe")?,
            );
        }

        if recipe.is_some() {
            let rp_val = source.saved_recipe_path.as_deref().map(abs_path_string);
            obj.insert("recipe_path".to_string(), json!(rp_val));
        }
    }

    let pretty = serde_json::to_string_pretty(&doc).context("serializing result.json")?;
    std::fs::write(&bundle.json_path, format!("{pretty}\n"))
        .with_context(|| format!("writing '{}'", bundle.json_path.display()))?;

    let duration_ms = round_dp(t_all.elapsed().as_secs_f64() * 1000.0, 2);
    let record = RunRecord {
        run_id: bundle.run_id.clone(),
        created_at: bundle.created_at.clone(),
        created_epoch_s: bundle.created_epoch_s,
        command: "render".to_string(),
        preset: preset_name.to_string(),
        input: source.input_path.as_deref().map(abs_path_string),
        session,
        tag: clean_tag,
        run_dir: abs_path_string(&bundle.run_dir),
        image: abs_path_string(&bundle.image_path),
        json: Some(abs_path_string(&bundle.json_path)),
        loupes: store::discover_loupes(&bundle.run_dir),
        realism_score: None,
        duration_ms,
    };

    store::append_index(&bundle.store_root, &record).context("appending saved run to index")?;
    cleanup_guard.disarm();
    Ok(record)
}

fn find_repo_file(rel: &str) -> Option<PathBuf> {
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            let p = anc.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1) {
            let p = anc.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Build a crisp built-in synthetic mid-century geometric test poster when no repo sample files exist.
fn build_synthetic_poster_artwork(dpi: f32) -> PageArtwork {
    let w = 900usize;
    let h = 1200usize;
    let mut rgb = RgbImg::filled(w, h, [0.97, 0.96, 0.94]);

    let fill_rect = |img: &mut RgbImg, x0: usize, y0: usize, x1: usize, y1: usize, col: [f32; 3]| {
        let x1 = x1.min(img.w);
        let y1 = y1.min(img.h);
        for y in y0.min(img.h)..y1 {
            for x in x0.min(img.w)..x1 {
                img.set(x, y, col);
            }
        }
    };

    let ink_dark = [0.09, 0.11, 0.17];
    let pink = [0.96, 0.25, 0.50];
    let blue = [0.12, 0.34, 0.68];
    let gold = [0.96, 0.80, 0.14];

    // Outer framing border
    fill_rect(&mut rgb, 48, 48, w - 48, 60, ink_dark);
    fill_rect(&mut rgb, 48, h - 60, w - 48, h - 48, ink_dark);
    fill_rect(&mut rgb, 48, 48, 60, h - 48, ink_dark);
    fill_rect(&mut rgb, w - 60, 48, w - 48, h - 48, ink_dark);

    // Bold blue header bar
    fill_rect(&mut rgb, 90, 96, w - 90, 220, blue);
    // Warm gold accent bar
    fill_rect(&mut rgb, 90, 240, w - 90, 286, gold);

    // Large centered fluorescent-pink geometric disc overlapping a blue diagonal column
    fill_rect(&mut rgb, 460, 330, 790, 820, blue);
    let cx = 390.0f32;
    let cy = 575.0f32;
    let radius = 215.0f32;
    for y in 340..810 {
        for x in 150..630 {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            if dx * dx + dy * dy <= radius * radius {
                let cur = rgb.get(x, y);
                // Blend cleanly where disc overlaps blue block for rich overprint test zone
                let blended = [cur[0] * pink[0], cur[1] * pink[1], cur[2] * pink[2]];
                rgb.set(x, y, blended);
            }
        }
    }

    // Continuous-tone gradient ramp (highlights halftone dots & dithering clearly)
    for y in 860..970 {
        for x in 90..(w - 90) {
            let t = (x - 90) as f32 / ((w - 180).max(1) as f32);
            let v = 1.0 - t * 0.92;
            rgb.set(x, y, [v, v, v]);
        }
    }

    // Fine horizontal typographic rule lines & registration crosshairs
    for i in 0..5 {
        let y = 1010 + i * 24;
        fill_rect(&mut rgb, 90, y, 560, y + 4, ink_dark);
    }
    let rx = 720usize;
    let ry = 1060usize;
    fill_rect(&mut rgb, rx - 36, ry - 2, rx + 36, ry + 2, ink_dark);
    fill_rect(&mut rgb, rx - 2, ry - 36, rx + 2, ry + 36, ink_dark);

    let alpha = GrayImg::filled(w, h, 1.0);
    let mut art = PageArtwork::from_color_image(&rgb, &alpha, dpi);
    art.name = "synthetic-poster".to_string();
    art
}

/// Generate a sample run into `store_root` when the store is empty.
/// Searches for `benchmarks/out/showcase/source_poster.png`, then `examples/specs/one-thing.yaml`,
/// then `examples/specs/lost-cat.yaml` (checking CWD and ancestor dirs), or falls back to a clean
/// built-in synthetic test poster `PageArtwork` if no repo files are found.
/// Renders with `riso-pink-blue` (or `cmyk-comic-1964`) and saves into `store_root`.
pub fn generate_sample_run(store_root: &Path) -> Result<RunRecord> {
    let mut params = model::load_preset("riso-pink-blue")
        .or_else(|_| model::load_preset("cmyk-comic-1964"))
        .unwrap_or_else(|_| {
            let mut p = PressParams {
                name: "riso-pink-blue".to_string(),
                ..Default::default()
            };
            p.riso.enabled = true;
            p
        });
    params.page.seed = 42;
    let seed = params.page.seed;
    let seed_i64 = seed.min(i64::MAX as u64) as i64;

    let source = if let Some(poster_path) = find_repo_file("benchmarks/out/showcase/source_poster.png") {
        let generated = typeset::generate_direct_artwork(
            &poster_path,
            params.page.dpi,
            &params.name,
            seed_i64,
        )?;
        LoadedSource {
            artwork: Arc::new(generated.artwork),
            block: false,
            seed,
            input_path: Some(poster_path),
            is_fallback_render: false,
            original_image_rgba: None,
            original_image_rgb: None,
            saved_params: None,
            saved_recipe: None,
            saved_recipe_path: None,
            is_recipe_run: false,
            saved_appended_steps: Vec::new(),
            slot: None,
        }
    } else if let Some(spec_path) = find_repo_file("examples/specs/one-thing.yaml")
        .or_else(|| find_repo_file("examples/specs/lost-cat.yaml"))
    {
        let sp = spec::load_spec(&spec_path)?;
        let fallback_type = params
            .meta
            .get("type_preset")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty());
        let generated = generate_spec_artwork(
            &params.name,
            fallback_type,
            &sp,
            false,
            seed_i64,
            Some(params.page.dpi),
            None,
        )?;
        LoadedSource {
            artwork: Arc::new(generated.artwork),
            block: false,
            seed,
            input_path: Some(spec_path),
            is_fallback_render: false,
            original_image_rgba: None,
            original_image_rgb: None,
            saved_params: None,
            saved_recipe: None,
            saved_recipe_path: None,
            is_recipe_run: false,
            saved_appended_steps: Vec::new(),
            slot: None,
        }
    } else {
        LoadedSource {
            artwork: Arc::new(build_synthetic_poster_artwork(params.page.dpi)),
            block: false,
            seed,
            input_path: None,
            is_fallback_render: false,
            original_image_rgba: None,
            original_image_rgb: None,
            saved_params: None,
            saved_recipe: None,
            saved_recipe_path: None,
            is_recipe_run: false,
            saved_appended_steps: Vec::new(),
            slot: None,
        }
    };

    save_tweaked_run(store_root, &source, &params, None, &[], None, Some("sample"))
}

// ================================================================================================
// Human-readable run display name
// ================================================================================================

pub fn humanize_slug(raw: &str) -> String {
    raw.split(['-', '_', ' '])
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => {
                    let mut out = first.to_uppercase().to_string();
                    out.push_str(chars.as_str());
                    out
                }
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Clean human-readable display title for a `RunRecord` (e.g. derived from `input` file stem or `run_dir` target slug).
pub fn run_display_name(record: &RunRecord) -> String {
    if let Some(stem) = record
        .input
        .as_deref()
        .and_then(|p| Path::new(p).file_stem())
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let title = humanize_slug(stem);
        if !title.is_empty() {
            return title;
        }
    }

    if let Some(dir_name) = Path::new(&record.run_dir)
        .file_name()
        .and_then(|s| s.to_str())
    {
        let parts: Vec<&str> = dir_name.split('_').collect();
        if parts.len() >= 4 {
            let target = parts[3..].join("_");
            if !target.is_empty() && target != "run" {
                let title = humanize_slug(&target);
                if !title.is_empty() {
                    return title;
                }
            }
        }
    }

    if let Some(tag) = record
        .tag
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let title = humanize_slug(tag);
        if !title.is_empty() {
            return title;
        }
    }

    if !record.preset.trim().is_empty() {
        return humanize_slug(&record.preset);
    }

    record.run_id.clone()
}

// ================================================================================================
// Background latest-wins render worker
// ================================================================================================

struct WorkerQueue {
    pending: Option<RenderRequest>,
    shutdown: bool,
}

/// Background latest-wins render worker thread.
/// Submitting a new request supersedes any queued unstarted request so slider dragging stays smooth.
pub struct RenderWorker {
    shared: Arc<(Mutex<WorkerQueue>, Condvar)>,
    latest_result: Arc<Mutex<Option<RenderResult>>>,
    handle: Option<JoinHandle<()>>,
}

impl RenderWorker {
    /// Spawns the worker thread. When a result finishes, stores it in the latest result slot and
    /// calls `on_complete(result)` (which the UI uses to update `Pixels` and wake Rune via `AppHandle` or `Waker`).
    pub fn spawn<F>(on_complete: F) -> Self
    where
        F: Fn(RenderResult) + Send + Sync + 'static,
    {
        let shared = Arc::new((
            Mutex::new(WorkerQueue {
                pending: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let latest_result = Arc::new(Mutex::new(None));

        let shared_bg = Arc::clone(&shared);
        let latest_bg = Arc::clone(&latest_result);

        let handle = thread::Builder::new()
            .name("studio-render-worker".to_string())
            .spawn(move || {
                loop {
                    let next_req = {
                        let (lock, cvar) = &*shared_bg;
                        let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while queue.pending.is_none() && !queue.shutdown {
                            queue = cvar.wait(queue).unwrap_or_else(|e| e.into_inner());
                        }
                        if queue.shutdown {
                            break;
                        }
                        queue.pending.take()
                    };

                    if let Some(req) = next_req {
                        let result = execute_render(&req);
                        if let Ok(mut slot) = latest_bg.lock() {
                            *slot = Some(result.clone());
                        }
                        on_complete(result);
                    }
                }
            })
            .expect("failed to spawn studio-render-worker thread");

        Self {
            shared,
            latest_result,
            handle: Some(handle),
        }
    }

    /// Enqueue a render request (replaces any pending unstarted request; wakes the worker immediately).
    pub fn submit(&self, req: RenderRequest) {
        let (lock, cvar) = &*self.shared;
        let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !queue.shutdown {
            queue.pending = Some(req);
            cvar.notify_one();
        }
    }

    /// Retrieve the most recently completed `RenderResult`, if any.
    #[allow(dead_code)]
    pub fn latest_result(&self) -> Option<RenderResult> {
        self.latest_result
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            queue.shutdown = true;
            queue.pending = None;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    fn tiny_artwork(w: usize, h: usize) -> Arc<PageArtwork> {
        let mut rgb = RgbImg::filled(w, h, [0.95, 0.93, 0.88]);
        for y in (h / 4)..(3 * h / 4) {
            for x in (w / 4)..(3 * w / 4) {
                rgb.set(x, y, [0.15, 0.30, 0.70]);
            }
        }
        let alpha = GrayImg::filled(w, h, 1.0);
        Arc::new(PageArtwork::from_color_image(&rgb, &alpha, 150.0))
    }

    fn temp_store_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "papel_studio_test_{}_{}_{}",
            name,
            std::process::id(),
            store::generate_run_id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rgb_img_to_rgba8_clamps_and_converts() {
        let img = RgbImg::from_vec(
            2,
            1,
            vec![0.0, 0.5, 1.0, -0.25, 1.5, f32::NAN],
        );
        let rgba = rgb_img_to_rgba8(&img);
        assert_eq!(rgba.len(), 2 * 4);
        assert_eq!(&rgba[0..4], &[0, 128, 255, 255]);
        assert_eq!(&rgba[4..8], &[0, 255, 0, 255]);
    }

    #[test]
    fn crop_loupe_rgba_handles_edges_and_small_images() {
        let mut img = RgbImg::zeros(100, 80);
        for y in 0..80 {
            for x in 0..100 {
                img.set(x, y, [x as f32 / 99.0, y as f32 / 79.0, 0.5]);
            }
        }

        // Standard center crop
        let (cw, ch, rgba) = crop_loupe_rgba(&img, [0.5, 0.5], 40);
        assert_eq!((cw, ch), (40, 40));
        assert_eq!(rgba.len(), 40 * 40 * 4);

        // Edge focus stays full crop size without out-of-bounds
        let (cw, ch, rgba) = crop_loupe_rgba(&img, [0.0, 1.0], 40);
        assert_eq!((cw, ch), (40, 40));
        assert_eq!(rgba.len(), 40 * 40 * 4);

        // Crop larger than image clamps gracefully to image dimensions
        let (cw, ch, rgba) = crop_loupe_rgba(&img, [0.5, 0.5], LOUPE_CROP_PX);
        assert_eq!((cw, ch), (100, 80));
        assert_eq!(rgba.len(), 100 * 80 * 4);
    }

    #[test]
    fn compute_loupe_crop_rect_handles_edges_and_non_finite_focus() {
        assert_eq!(compute_loupe_crop_rect(0, 100, [0.5, 0.5], 40), (0, 0, 0, 0));
        assert_eq!(compute_loupe_crop_rect(100, 0, [0.5, 0.5], 40), (0, 0, 0, 0));

        // Center
        assert_eq!(
            compute_loupe_crop_rect(100, 80, [0.5, 0.5], 40),
            (30, 20, 40, 40)
        );
        // Top-left & bottom-right edge clamping
        assert_eq!(
            compute_loupe_crop_rect(100, 80, [0.0, 0.0], 40),
            (0, 0, 40, 40)
        );
        assert_eq!(
            compute_loupe_crop_rect(100, 80, [1.0, 1.0], 40),
            (60, 40, 40, 40)
        );
        assert_eq!(
            compute_loupe_crop_rect(100, 80, [-0.5, 1.5], 40),
            (0, 40, 40, 40)
        );
        // NaN / infinite focus coordinates safely fall back to 0.5
        assert_eq!(
            compute_loupe_crop_rect(100, 80, [f32::NAN, f32::INFINITY], 40),
            (30, 20, 40, 40)
        );
        assert_eq!(
            compute_loupe_crop_rect(100, 80, [f32::NEG_INFINITY, f32::NAN], 40),
            (30, 20, 40, 40)
        );
    }

    #[test]
    fn execute_render_full_and_loupe_both_small_and_large() {
        let params = model::load_preset("riso-pink-blue").unwrap();

        // Small artwork (< LOUPE_CROP_PX)
        let small_art = tiny_artwork(180, 140);
        let full_req = RenderRequest {
            seq: 1,
            run_id: "r1".to_string(),
            artwork: Arc::clone(&small_art),
            params: params.clone(),
            recipe: None,
            appended_steps: Vec::new(),
            block: false,
            loupe: false,
            loupe_focus: [0.5, 0.5],
            preview_max_px: 120,
        };
        let full_res = execute_render(&full_req);
        assert!(full_res.error.is_none(), "unexpected error: {:?}", full_res.error);
        assert_eq!(full_res.width, 120);
        assert_eq!(full_res.image_dims_full, (180, 140));
        assert_eq!(full_res.rgba.len(), (full_res.width * full_res.height * 4) as usize);

        let small_loupe_req = RenderRequest {
            seq: 2,
            loupe: true,
            ..full_req.clone()
        };
        let small_loupe = execute_render(&small_loupe_req);
        assert!(small_loupe.error.is_none());
        assert_eq!((small_loupe.width, small_loupe.height), (180, 140));
        assert_eq!(small_loupe.rgba.len(), 180 * 140 * 4);

        // Larger artwork (> LOUPE_CROP_PX)
        let large_art = tiny_artwork(700, 640);
        let large_loupe_req = RenderRequest {
            seq: 3,
            run_id: "r2".to_string(),
            artwork: large_art,
            params,
            recipe: None,
            appended_steps: Vec::new(),
            block: false,
            loupe: true,
            loupe_focus: [0.5, 0.5],
            preview_max_px: PREVIEW_MAX_PX,
        };
        let large_loupe = execute_render(&large_loupe_req);
        assert!(large_loupe.error.is_none(), "unexpected error: {:?}", large_loupe.error);
        assert_eq!(
            (large_loupe.width, large_loupe.height),
            (LOUPE_CROP_PX as u32, LOUPE_CROP_PX as u32)
        );
        assert_eq!(large_loupe.rgba.len(), LOUPE_CROP_PX * LOUPE_CROP_PX * 4);
    }

    #[test]
    fn save_tweaked_run_and_reload_source_in_temp_store() {
        let store_root = temp_store_dir("save_reload");
        let params = model::load_preset("xerox-zine-1982").unwrap();
        let art = tiny_artwork(160, 120);
        let source = LoadedSource {
            artwork: art,
            block: true,
            seed: 7,
            input_path: None,
            is_fallback_render: false,
            original_image_rgba: None,
            original_image_rgb: None,
            saved_params: None,
            saved_recipe: None,
            saved_recipe_path: None,
            is_recipe_run: false,
            saved_appended_steps: Vec::new(),
            slot: Some("back-cover".to_string()),
        };

        let mut tweaked = params.clone();
        tweaked.page.seed = 19;
        tweaked.xerox.contrast = 2.35;
        let rec = save_tweaked_run(
            &store_root,
            &source,
            &tweaked,
            None,
            &[],
            Some("parent01"),
            Some("tweaked"),
        )
        .expect("save_tweaked_run failed");

        assert!(Path::new(&rec.image).is_file());
        let json_path = rec.json.as_deref().expect("json path recorded");
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(json_path).unwrap()).unwrap();
        assert_eq!(doc["seed"], 19);
        assert_eq!(doc["mode"], "block");
        assert_eq!(doc["parent_run_id"], "parent01");
        assert_eq!(doc["preset"], "xerox-zine-1982");
        assert_eq!(doc["page"]["slot"], "back-cover");
        assert!(doc["params"].is_object());

        let index = store::read_index(&store_root).unwrap();
        assert_eq!(index.len(), 1);
        assert_eq!(index[0].run_id, rec.run_id);

        // Load thumbnail & reload source via fallback render
        let (tw, th, thumb_rgba) = load_thumbnail_rgba(Path::new(&rec.image), 64).unwrap();
        assert_eq!(tw, 64);
        assert!(th > 0 && th <= 64);
        assert_eq!(thumb_rgba.len(), (tw * th * 4) as usize);

        let reloaded = load_run_source(&rec).expect("load_run_source failed");
        assert!(reloaded.is_fallback_render);
        assert!(reloaded.block);
        assert_eq!(reloaded.seed, 19);
        assert_eq!(reloaded.slot.as_deref(), Some("back-cover"));
        let saved_params = reloaded
            .saved_params
            .as_ref()
            .expect("expected saved_params to round-trip from result.json");
        assert_eq!(saved_params.page.seed, 19);
        assert!((saved_params.xerox.contrast - 2.35).abs() <= 1e-4);
        assert!(reloaded.original_image_rgb.is_some());
        assert!(reloaded.original_image_rgba.is_some());

        let _ = std::fs::remove_dir_all(&store_root);
    }

    #[test]
    fn render_worker_executes_and_shuts_down_cleanly() {
        let (tx, rx) = mpsc::channel();
        let worker = RenderWorker::spawn(move |res| {
            let _ = tx.send(res);
        });

        let params = model::load_preset("thermal-receipt").unwrap();
        let req = RenderRequest {
            seq: 42,
            run_id: "worker_test".to_string(),
            artwork: tiny_artwork(120, 100),
            params,
            recipe: None,
            appended_steps: Vec::new(),
            block: true,
            loupe: false,
            loupe_focus: [0.5, 0.5],
            preview_max_px: 100,
        };
        worker.submit(req);

        let res = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("worker did not deliver render result");
        assert_eq!(res.seq, 42);
        assert!(res.error.is_none());
        assert_eq!(res.width, 100);
        assert!(worker.latest_result().is_some());

        drop(worker); // Must join cleanly without hanging
    }

    #[test]
    fn run_display_name_formats_inputs_and_fallbacks() {
        let mut rec = RunRecord {
            run_id: "a1b2c3d4".to_string(),
            created_at: "2026-12-07T00:00:00Z".to_string(),
            created_epoch_s: 0,
            command: "render".to_string(),
            preset: "riso-pink-blue".to_string(),
            input: Some("/tmp/examples/source_poster.png".to_string()),
            session: None,
            tag: None,
            run_dir: "/tmp/runs/2026-12-07T00-00-00Z_a1b2c3d4_riso-pink-blue_source-poster"
                .to_string(),
            image: "/tmp/runs/render.jpg".to_string(),
            json: None,
            loupes: Vec::new(),
            realism_score: None,
            duration_ms: 10.0,
        };
        assert_eq!(run_display_name(&rec), "Source Poster");

        rec.input = None;
        assert_eq!(run_display_name(&rec), "Source Poster");

        rec.run_dir = "/tmp/runs/2026-12-07T00-00-00Z_a1b2c3d4_riso-pink-blue_run".to_string();
        assert_eq!(run_display_name(&rec), "Riso Pink Blue");
    }

    #[test]
    fn generate_sample_run_and_non_fallback_source_reload() {
        let store_root = temp_store_dir("sample_run");
        let rec = generate_sample_run(&store_root).expect("generate_sample_run failed");
        assert!(Path::new(&rec.image).is_file());
        assert_eq!(rec.tag.as_deref(), Some("sample"));

        let loaded = load_run_source(&rec).expect("load_run_source failed on sample run");
        assert!(!loaded.is_fallback_render);
        assert!(loaded.input_path.is_some());
        assert_eq!(loaded.seed, 42);
        assert!(loaded.original_image_rgba.is_some());
        assert!(loaded.original_image_rgb.is_some());

        // Also exercise synthetic poster artwork builder directly.
        let synth = build_synthetic_poster_artwork(300.0);
        assert_eq!(synth.size_px, (900, 1200));
        assert!(synth.source_rgb.is_some());

        let _ = std::fs::remove_dir_all(&store_root);
    }

    #[test]
    fn execute_render_supports_stacked_passes_and_custom_recipe_preview_and_loupe() {
        let params = model::load_preset("riso-pink-blue").unwrap();
        let art = tiny_artwork(200, 160);

        let stack = crate::params::StackPasses {
            deboss_relief: true,
            deboss_depth: 0.85,
            xerox_recopy: true,
            xerox_generations: 2.0,
            ..Default::default()
        };
        let appended = stack.to_pipeline_steps();

        let base_req = RenderRequest {
            seq: 1,
            run_id: "stack_r1".to_string(),
            artwork: Arc::clone(&art),
            params: params.clone(),
            recipe: None,
            appended_steps: Vec::new(),
            block: true,
            loupe: false,
            loupe_focus: [0.5, 0.5],
            preview_max_px: 120,
        };
        let stacked_req = RenderRequest {
            seq: 2,
            appended_steps: appended.clone(),
            ..base_req.clone()
        };
        let base_res = execute_render(&base_req);
        let stacked_res = execute_render(&stacked_req);
        assert!(base_res.error.is_none());
        assert!(stacked_res.error.is_none(), "stacked error: {:?}", stacked_res.error);
        assert_eq!((stacked_res.width, stacked_res.height), (base_res.width, base_res.height));
        assert_ne!(
            stacked_res.rgba.as_ref(),
            base_res.rgba.as_ref(),
            "stacked passes should visibly modify rendered pixels"
        );

        let stacked_loupe = execute_render(&RenderRequest {
            seq: 3,
            loupe: true,
            ..stacked_req
        });
        assert!(stacked_loupe.error.is_none(), "loupe error: {:?}", stacked_loupe.error);
        assert_eq!((stacked_loupe.width, stacked_loupe.height), (200, 160));

        // Custom recipe render (preview + 1:1 loupe)
        let mut custom_recipe = pipeline::export_preset_to_recipe(&params);
        custom_recipe.name = "custom-hybrid".to_string();
        let recipe_req = RenderRequest {
            seq: 4,
            run_id: "recipe_r1".to_string(),
            artwork: Arc::clone(&art),
            params,
            recipe: Some(custom_recipe),
            appended_steps: appended,
            block: true,
            loupe: false,
            loupe_focus: [0.5, 0.5],
            preview_max_px: 120,
        };
        let recipe_prev = execute_render(&recipe_req);
        assert!(recipe_prev.error.is_none(), "recipe preview error: {:?}", recipe_prev.error);
        assert_eq!(recipe_prev.preset, "custom-hybrid");
        assert_eq!(recipe_prev.width, 120);

        let recipe_loupe = execute_render(&RenderRequest {
            seq: 5,
            loupe: true,
            ..recipe_req
        });
        assert!(recipe_loupe.error.is_none(), "recipe loupe error: {:?}", recipe_loupe.error);
        assert_eq!((recipe_loupe.width, recipe_loupe.height), (200, 160));
    }

    #[test]
    fn save_tweaked_run_persists_appended_steps_and_recipe_and_reloads_cleanly() {
        let store_root = temp_store_dir("save_stack_recipe");
        let params = model::load_preset("riso-pink-blue").unwrap();
        let art = tiny_artwork(160, 120);
        let source = LoadedSource {
            artwork: art,
            block: true,
            seed: 12,
            input_path: None,
            is_fallback_render: false,
            original_image_rgba: None,
            original_image_rgb: None,
            saved_params: None,
            saved_recipe: None,
            saved_recipe_path: None,
            is_recipe_run: false,
            saved_appended_steps: Vec::new(),
            slot: None,
        };

        let mut stack = crate::params::StackPasses::default();
        stack.apply_cli_spec("deboss:0.85").unwrap();
        stack.apply_cli_spec("roller:0.50").unwrap();
        let steps = stack.to_pipeline_steps();

        let rec = save_tweaked_run(
            &store_root,
            &source,
            &params,
            None,
            &steps,
            None,
            Some("hybrid"),
        )
        .expect("save stacked run");

        let json_path = rec.json.as_deref().expect("json path");
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(json_path).unwrap()).unwrap();
        assert_eq!(doc["appended_steps"].as_array().map(Vec::len), Some(2));
        assert!(doc["recipe"].is_object(), "expected exported equivalent recipe in result.json");

        let reloaded = load_run_source(&rec).expect("reload stacked run");
        assert!(!reloaded.is_recipe_run);
        assert_eq!(reloaded.saved_appended_steps.len(), 2);
        assert!(reloaded.saved_recipe.is_some());
        let restored_stack = crate::params::StackPasses::from_pipeline_steps(&reloaded.saved_appended_steps);
        assert_eq!(restored_stack, stack);

        let _ = std::fs::remove_dir_all(&store_root);
    }

    #[test]
    fn save_tweaked_run_recipe_json_hygiene_and_relative_recipe_path_resolution() {
        let store_root = temp_store_dir("recipe_hygiene");
        let params = model::load_preset("riso-pink-blue").unwrap();
        let art = tiny_artwork(140, 110);

        let mut custom_recipe = pipeline::export_preset_to_recipe(&params);
        custom_recipe.name = "riso-pink-blue".to_string();
        custom_recipe
            .steps
            .push(pipeline::parse_step_spec(r#"{"spirit_fade":{"fade":0.45}}"#).unwrap());

        let source = LoadedSource {
            artwork: art,
            block: true,
            seed: 5,
            input_path: None,
            is_fallback_render: false,
            original_image_rgba: None,
            original_image_rgb: None,
            saved_params: None,
            saved_recipe: None,
            saved_recipe_path: None,
            is_recipe_run: true,
            saved_appended_steps: Vec::new(),
            slot: None,
        };

        let rec = save_tweaked_run(
            &store_root,
            &source,
            &params,
            Some(&custom_recipe),
            &[],
            None,
            Some("stdin-recipe"),
        )
        .expect("save custom recipe");

        let json_path = PathBuf::from(rec.json.as_deref().expect("json path"));
        let mut doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
        assert!(
            doc.get("params").is_none(),
            "recipe run result.json must omit bogus default params"
        );
        assert!(
            doc.get("recipe_path").is_some_and(Value::is_null),
            "recipe run without saved_recipe_path must emit recipe_path: null"
        );

        let reloaded = load_run_source(&rec).expect("reload stdin recipe run");
        assert!(reloaded.is_recipe_run);
        assert!(reloaded.saved_params.is_none());
        assert!(reloaded.saved_recipe_path.is_none());

        // Relative recipe_path resolves against run_dir when present on disk.
        let run_dir = PathBuf::from(&rec.run_dir);
        let rel_recipe_file = run_dir.join("local-recipe.yaml");
        std::fs::write(&rel_recipe_file, "name: riso-pink-blue\nsteps: []\n").unwrap();
        doc["recipe_path"] = json!("local-recipe.yaml");
        std::fs::write(&json_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();

        let reloaded_rel = load_run_source(&rec).expect("reload relative recipe_path");
        assert!(reloaded_rel.is_recipe_run);
        assert_eq!(reloaded_rel.saved_recipe_path.as_deref(), Some(rel_recipe_file.as_path()));

        let _ = std::fs::remove_dir_all(&store_root);
    }
}
