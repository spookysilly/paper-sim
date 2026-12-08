//! Standalone CLI for `papel` (presets, primitives, sim-layers, render, score, sweep, runs, fonts).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::img::RgbImg;
use crate::model::{PressParams, RenderInfo};
use crate::store::{
    self, CleanOptions, CleanReport, RunBundle, RunRecord,
};

const TOOL_NAME: &str = "papel";
const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");

// ================================================================================================
// Top-level CLI
// ================================================================================================

#[derive(Parser, Debug)]
#[command(
    name = "papel",
    version = TOOL_VERSION,
    about = "Pure-Rust vintage print simulator, typesetter, and realism scorer"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// List or inspect available print and typography presets
    Presets(PresetsArgs),
    /// List all composable print primitives and their parameters
    Primitives(PrimitivesArgs),
    /// Run the isolated 5-stage print simulator on pre-rendered artwork layers
    SimLayers(SimLayersArgs),
    /// End-to-end spec/artwork -> typeset -> print -> optional realism score
    Render(RenderArgs),
    /// Score realism of any image against a preset's reference statistics
    Score(ScoreArgs),
    /// Multithreaded parameter sweep producing a labelled contact sheet and sidecar JSON
    Sweep(SweepArgs),
    /// Inspect, locate, and clean managed run bundles
    Runs(RunsArgs),
    /// Manage pinned fonts (list, check, fetch, export)
    Fonts(FontsArgs),
}

// ---- primitives ----

#[derive(Args, Debug)]
struct PrimitivesArgs {
    /// Output JSON instead of human-readable text
    #[arg(long)]
    json: bool,
}

// ---- presets ----

#[derive(Args, Debug)]
struct PresetsArgs {
    #[command(subcommand)]
    action: PresetsAction,
}

#[derive(Subcommand, Debug)]
enum PresetsAction {
    /// List all available presets
    List {
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Show detailed parameters for a single preset
    Show {
        /// Preset name, alias, or YAML file path
        name: String,
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
        /// Output raw print preset YAML
        #[arg(long, conflicts_with = "json")]
        yaml: bool,
    },
    /// Export an existing preset into a declarative composable recipe
    ExportRecipe {
        /// Preset name, alias, or YAML file path
        name: String,
        /// Output JSON instead of YAML
        #[arg(long)]
        json: bool,
    },
}

// ---- sim-layers ----

#[derive(Args, Debug)]
struct SimLayersArgs {
    /// Directory containing manifest.json and pre-rendered artwork layer files
    #[arg(long = "layers-dir", value_name = "DIR")]
    layers_dir: PathBuf,

    /// Preset name, alias, or YAML path (defaults to manifest preset)
    #[arg(long, value_name = "NAME")]
    preset: Option<String>,

    /// Render as an isolated ad block (overrides manifest)
    #[arg(long, conflicts_with = "page")]
    block: bool,

    /// Render as a full page (overrides manifest)
    #[arg(long, conflicts_with = "block")]
    page: bool,

    /// Explicit output scale factor in (0, 1+] (takes precedence over --max-px)
    #[arg(long, value_name = "F")]
    scale: Option<f32>,

    /// Scale so the long side is at most N pixels (ignored if --scale is given)
    #[arg(long = "max-px", value_name = "N")]
    max_px: Option<usize>,

    /// Deterministic PRNG seed (defaults to manifest seed)
    #[arg(long, value_name = "N")]
    seed: Option<i64>,

    /// Parameter override as key=value (repeatable)
    #[arg(long = "set", value_name = "K=V")]
    set: Vec<String>,

    /// Output JPEG quality (1-100)
    #[arg(long, default_value_t = 92, value_name = "U8")]
    quality: u8,

    /// Output image path (e.g. out.jpg or out.png)
    #[arg(short = 'o', long = "output", value_name = "OUT.jpg")]
    output: PathBuf,

    /// Sidecar JSON output path ('-' for stdout; default: <out_stem>.json)
    #[arg(long, value_name = "OUT.json")]
    json: Option<String>,
}

// ---- render ----

#[derive(Args, Debug)]
struct RenderArgs {
    /// Preset name, alias, or YAML file path
    #[arg(long, value_name = "NAME", conflicts_with = "recipe")]
    preset: Option<String>,

    /// Composable print recipe YAML/JSON file path, or '-' to read from stdin
    #[arg(long, value_name = "PATH", conflicts_with = "preset")]
    recipe: Option<String>,

    /// Append composable primitive step JSON/YAML after preset or recipe (repeatable)
    #[arg(long = "append", value_name = "STEP")]
    append: Vec<String>,

    /// Ad/page specification YAML/JSON file
    #[arg(long, value_name = "YAML", conflicts_with = "artwork")]
    spec: Option<PathBuf>,

    /// Finished artwork image file (PNG/JPG)
    #[arg(long, value_name = "PNG", conflicts_with = "spec")]
    artwork: Option<PathBuf>,

    /// Spot-ink separation map (JSON '{"K":"#000","R":"#d8281e"}' or 'K=#000,R=#d8281e') for fitted publication presets
    #[arg(long, value_name = "SPEC")]
    inks: Option<String>,

    /// Override paper stock color (#rrggbb, rrggbb, #rgb, or r,g,b floats) for --preset renders
    #[arg(long, value_name = "COLOR")]
    paper: Option<String>,

    /// Black (K) ink density multiplier (default 1.0) for --preset renders
    #[arg(long, value_name = "FLOAT")]
    kd: Option<f32>,

    /// Render just the ad block
    #[arg(long, conflicts_with = "page")]
    block: bool,

    /// Render the whole generated page (default)
    #[arg(long, conflicts_with = "block")]
    page: bool,

    /// Fast lower-resolution preview scaled to --max-px
    #[arg(long)]
    preview: bool,

    /// Maximum long-side pixels in --preview mode
    #[arg(long = "max-px", default_value_t = 900, value_name = "N")]
    max_px: usize,

    /// Deterministic seed for layout and all print stages
    #[arg(long, value_name = "N")]
    seed: Option<i64>,

    /// Override layout resolution in DPI
    #[arg(long, value_name = "F")]
    dpi: Option<f32>,

    /// Override ad placement slot (e.g. full, half, quarter, small-space)
    #[arg(long, value_name = "SLOT")]
    slot: Option<String>,

    /// Parameter override as key=value (repeatable)
    #[arg(long = "set", value_name = "K=V")]
    set: Vec<String>,

    /// Skip realism scoring
    #[arg(long = "no-realism", visible_alias = "no-score")]
    no_realism: bool,

    /// Output JPEG quality (1-100)
    #[arg(long, default_value_t = 92, value_name = "U8")]
    quality: u8,

    /// Output image path (omit to auto-allocate a managed run bundle)
    #[arg(short = 'o', long = "output", visible_alias = "out", value_name = "OUT.jpg")]
    output: Option<PathBuf>,

    /// Sidecar JSON output path ('-' for stdout; default: <out_stem>.json or <run_dir>/result.json)
    #[arg(long, value_name = "OUT.json")]
    json: Option<String>,

    /// Override managed runs store directory (managed runs only, when -o is omitted; or $PAPEL_RUNS_DIR)
    #[arg(long = "runs-dir", value_name = "DIR")]
    runs_dir: Option<PathBuf>,

    /// Logical session ID for grouping managed runs (managed runs only, when -o is omitted; or $PAPEL_SESSION)
    #[arg(long, value_name = "ID")]
    session: Option<String>,

    /// Optional label/tag attached to this managed run (managed runs only, when -o is omitted)
    #[arg(long, value_name = "LABEL")]
    tag: Option<String>,
}

// ---- score ----

#[derive(Args, Debug)]
struct ScoreArgs {
    /// Image file to score
    #[arg(long, value_name = "IMG")]
    image: PathBuf,

    /// Preset name, alias, or YAML file path
    #[arg(long, value_name = "NAME")]
    preset: String,

    /// Image resolution in DPI (optional; inferred from preset/image if omitted)
    #[arg(long, value_name = "F")]
    dpi: Option<f32>,

    /// Write JSON to path, or stdout if '-' or flag given without a path
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "-",
        value_name = "OUT.json"
    )]
    json: Option<String>,
}

// ---- sweep ----

#[derive(Args, Debug)]
struct SweepArgs {
    /// Preset name, alias, or YAML file path
    #[arg(long, value_name = "NAME")]
    preset: String,

    /// Ad/page specification YAML/JSON file
    #[arg(long, value_name = "YAML", conflicts_with = "artwork")]
    spec: Option<PathBuf>,

    /// Finished artwork image file (PNG/JPG)
    #[arg(long, value_name = "PNG", conflicts_with = "spec")]
    artwork: Option<PathBuf>,

    /// Sweep axis: path=start:stop:count, path=a,b,c, or path=* (1 or 2 axes)
    #[arg(long = "param", required = true, value_name = "AXIS")]
    param: Vec<String>,

    /// Render just the ad block
    #[arg(long, conflicts_with = "page")]
    block: bool,

    /// Render the whole generated page (default)
    #[arg(long, conflicts_with = "block")]
    page: bool,

    /// Render and score every cell at full resolution (scale = 1.0)
    #[arg(long)]
    full: bool,

    /// Max long-side pixels for each cell thumbnail on the contact sheet
    #[arg(long = "max-px", default_value_t = 520, value_name = "N")]
    max_px: usize,

    /// Max long-side pixels used when rendering & scoring cells without --full
    #[arg(long = "score-px", default_value_t = 1400, value_name = "N")]
    score_px: usize,

    /// Deterministic seed for layout and all print stages
    #[arg(long, value_name = "N")]
    seed: Option<i64>,

    /// Override layout resolution in DPI
    #[arg(long, value_name = "F")]
    dpi: Option<f32>,

    /// Override ad placement slot
    #[arg(long, value_name = "SLOT")]
    slot: Option<String>,

    /// Parameter override as key=value (repeatable)
    #[arg(long = "set", value_name = "K=V")]
    set: Vec<String>,

    /// Skip realism scoring on sweep cells
    #[arg(long = "no-realism", visible_alias = "no-score")]
    no_realism: bool,

    /// Output JPEG quality for contact sheet (1-100)
    #[arg(long, default_value_t = 90, value_name = "U8")]
    quality: u8,

    /// Contact sheet output image path (omit to auto-allocate a managed run bundle)
    #[arg(short = 'o', long = "output", visible_alias = "out", value_name = "SHEET.jpg")]
    output: Option<PathBuf>,

    /// Sidecar JSON output path ('-' for stdout; default: <out_stem>.json or <run_dir>/result.json)
    #[arg(long, value_name = "OUT.json")]
    json: Option<String>,

    /// Override managed runs store directory (managed runs only, when -o is omitted; or $PAPEL_RUNS_DIR)
    #[arg(long = "runs-dir", value_name = "DIR")]
    runs_dir: Option<PathBuf>,

    /// Logical session ID for grouping managed runs (managed runs only, when -o is omitted; or $PAPEL_SESSION)
    #[arg(long, value_name = "ID")]
    session: Option<String>,

    /// Optional label/tag attached to this managed run (managed runs only, when -o is omitted)
    #[arg(long, value_name = "LABEL")]
    tag: Option<String>,
}

// ---- runs ----

#[derive(Args, Debug)]
struct RunsArgs {
    /// Override managed runs store directory (or $PAPEL_RUNS_DIR)
    #[arg(long = "runs-dir", global = true, value_name = "DIR")]
    runs_dir: Option<PathBuf>,

    #[command(subcommand)]
    action: RunsAction,
}

#[derive(Subcommand, Debug)]
enum RunsAction {
    /// List recorded runs newest-first
    List {
        /// Maximum number of runs to display
        #[arg(long, default_value_t = 20, value_name = "N")]
        limit: usize,
        /// Filter by preset name
        #[arg(long, value_name = "NAME")]
        preset: Option<String>,
        /// Filter by session ID
        #[arg(long, value_name = "ID")]
        session: Option<String>,
        /// Filter by tag label
        #[arg(long, value_name = "LABEL")]
        tag: Option<String>,
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Show the newest run matching optional filters
    Latest {
        /// Filter by session ID
        #[arg(long, value_name = "ID")]
        session: Option<String>,
        /// Filter by preset name
        #[arg(long, value_name = "NAME")]
        preset: Option<String>,
        /// Filter by tag label
        #[arg(long, value_name = "LABEL")]
        tag: Option<String>,
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Show full metadata for a run by ID, unique prefix, or bundle directory name
    Show {
        /// Run ID, unique prefix (case-insensitive), or bundle directory name
        run_id: String,
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Print the active managed runs store directory path
    Path {
        /// Output JSON instead of plain path
        #[arg(long)]
        json: bool,
    },
    /// Delete old/excess run bundles and compact index.jsonl
    Clean {
        /// Keep at most N newest matching runs
        #[arg(long, value_name = "N")]
        keep: Option<usize>,
        /// Remove matching runs older than D days
        #[arg(long = "older-than-days", value_name = "D")]
        older_than_days: Option<f64>,
        /// Restrict cleanup to runs in this session
        #[arg(long, value_name = "ID")]
        session: Option<String>,
        /// Report what would be removed without deleting files or modifying index.jsonl
        #[arg(long = "dry-run")]
        dry_run: bool,
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
}

// ---- fonts ----

#[derive(Args, Debug)]
struct FontsArgs {
    #[command(subcommand)]
    action: FontsAction,
}

#[derive(Subcommand, Debug)]
enum FontsAction {
    /// List all pinned fonts and their local cache status
    List {
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Verify every pinned font in cache against its pinned SHA-256
    Check {
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Download missing or mismatched pinned fonts into the local cache
    Fetch {
        /// Re-download all pinned fonts even if already cached and verified
        #[arg(long)]
        force: bool,
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Copy all pinned fonts, aliases, and licenses flat into a directory
    Export {
        /// Destination directory
        #[arg(value_name = "DIR")]
        dir: PathBuf,
    },
}

// ================================================================================================
// Entry point
// ================================================================================================

pub fn run() -> Result<()> {
    dispatch(Cli::parse())
}

fn dispatch(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Presets(args) => cmd_presets(args),
        Commands::Primitives(args) => cmd_primitives(args),
        Commands::SimLayers(args) => cmd_sim_layers(args),
        Commands::Render(args) => cmd_render(args),
        Commands::Score(args) => cmd_score(args),
        Commands::Sweep(args) => cmd_sweep(args),
        Commands::Runs(args) => cmd_runs(args),
        Commands::Fonts(args) => cmd_fonts(args),
    }
}

// ================================================================================================
// Shared Helpers
// ================================================================================================

fn round_dp(v: f64, dp: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let f = 10.0_f64.powi(dp);
    let r = (v * f).round() / f;
    if r == 0.0 { 0.0 } else { r }
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("creating parent directory '{}'", parent.display())
            })?;
        }
    }
    Ok(())
}

fn abs_path_string(path: &Path) -> String {
    store::absolutize_path(path).display().to_string()
}

/// Removes a newly allocated managed bundle directory on early error before indexing.
struct BundleCleanupGuard {
    run_dir: Option<PathBuf>,
}

impl BundleCleanupGuard {
    fn new(bundle: Option<&RunBundle>) -> Self {
        Self {
            run_dir: bundle.map(|b| b.run_dir.clone()),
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

fn validate_quality(quality: u8) -> Result<()> {
    if quality == 0 || quality > 100 {
        bail!("--quality must be in 1..=100, got {quality}");
    }
    Ok(())
}

fn validate_positive_f32(flag: &str, val: f32) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        bail!("{flag} must be a positive finite number, got {val}");
    }
    Ok(())
}

fn validate_seed(s: i64) -> Result<u64> {
    if s < 0 {
        bail!("--seed must be non-negative, got {s}");
    }
    Ok(s as u64)
}

/// Compute layout DPI following the preset/CLI rules:
/// 1. Explicit `--dpi` flag wins.
/// 2. Explicit `--set dpi=...` or `--set page.dpi=...` uses `prm.page.dpi`.
/// 3. Fitted preset with non-empty `prm.meta["refstats"]` array uses `prm.page.dpi`.
/// 4. Otherwise `None` (typesetter uses the typography preset's default DPI).
fn compute_layout_dpi(prm: &PressParams, dpi_flag: Option<f32>, sets: &[String]) -> Option<f32> {
    if let Some(d) = dpi_flag {
        return Some(d);
    }
    let set_has_dpi = sets.iter().any(|item| {
        let key = item.split('=').next().unwrap_or("").trim();
        matches!(key, "dpi" | "page.dpi")
    });
    if set_has_dpi {
        return Some(prm.page.dpi);
    }
    let is_fitted = prm.meta.get("fitted") != Some(&Value::Bool(false));
    let has_refstats = prm
        .meta
        .get("refstats")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| !arr.is_empty());
    if is_fitted && has_refstats {
        return Some(prm.page.dpi);
    }
    None
}

/// Build the `timings_ms` JSON object from `RenderInfo`, always including `"total"`.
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

/// Resolve sidecar JSON target path (`None` when `"-"`, meaning stdout).
fn resolve_sidecar_json_path(json_flag: Option<&str>, default_path: &Path) -> Option<PathBuf> {
    resolve_sidecar_json_path_with_home(json_flag, default_path, store::home_dir().as_deref())
}

fn resolve_sidecar_json_path_with_home(
    json_flag: Option<&str>,
    default_path: &Path,
    home: Option<&str>,
) -> Option<PathBuf> {
    match json_flag {
        Some("-") => None,
        Some(custom) => Some(store::expand_tilde(Path::new(custom), home)),
        None => Some(default_path.to_path_buf()),
    }
}

/// Write a sidecar JSON document to `--json` (stdout if `"-"`, else the given path, or `default_path`).
/// Returns `true` if JSON was written to stdout.
fn write_sidecar_json(
    doc: &Value,
    json_flag: Option<&str>,
    default_path: &Path,
) -> Result<bool> {
    let pretty = serde_json::to_string_pretty(doc).context("serializing JSON output")?;
    match resolve_sidecar_json_path(json_flag, default_path) {
        None => {
            println!("{pretty}");
            Ok(true)
        }
        Some(p) => {
            ensure_parent_dir(&p)?;
            std::fs::write(&p, format!("{pretty}\n"))
                .with_context(|| format!("writing JSON to '{}'", p.display()))?;
            Ok(false)
        }
    }
}

fn normalize_optional_label(val: Option<&str>) -> Option<String> {
    val.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Extract summary fields from a serialized `RealismReport` JSON value without assuming concrete inner types.
struct RealismSummary {
    score: f64,
    score_raw: f64,
    weight_share: f64,
    partial: bool,
    n_refs: u64,
    elapsed_ms: f64,
}

fn summarize_realism_json(val: &Value) -> RealismSummary {
    let score = val.get("score").and_then(Value::as_f64).unwrap_or(0.0);
    let score_raw = val.get("score_raw").and_then(Value::as_f64).unwrap_or(score);
    let weight_share = val
        .get("weight_share")
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    let partial = val.get("partial").and_then(Value::as_bool).unwrap_or(false);
    let n_refs = val.get("n_refs").and_then(Value::as_u64).unwrap_or(0);
    let elapsed_ms = val.get("elapsed_ms").and_then(Value::as_f64).unwrap_or(0.0);
    RealismSummary {
        score,
        score_raw,
        weight_share,
        partial,
        n_refs,
        elapsed_ms,
    }
}

fn validate_render_inputs(spec: Option<&Path>, artwork: Option<&Path>) -> Result<()> {
    if spec.is_none() && artwork.is_none() {
        bail!("must provide either --spec <YAML> or --artwork <PNG>");
    }
    if let Some(art_path) = artwork {
        if !art_path.is_file() {
            bail!("--artwork '{}': file not found", art_path.display());
        }
    }
    if let Some(spec_path) = spec {
        if !spec_path.is_file() {
            bail!("--spec '{}': file not found", spec_path.display());
        }
    }
    Ok(())
}

fn generate_for_preset(
    prm: &PressParams,
    spec: Option<&crate::spec::Spec>,
    artwork_path: Option<&Path>,
    layout_mode: &str,
    seed: i64,
    layout_dpi: Option<f32>,
    slot: Option<&str>,
) -> Result<crate::typeset::GeneratedPage> {
    if crate::spec::load_type_preset(&prm.name).is_err() {
        if let Some(art_path) = artwork_path {
            let dpi = layout_dpi.unwrap_or(prm.page.dpi);
            return crate::typeset::generate_direct_artwork(art_path, dpi, &prm.name, seed);
        }
        let fallback_type = prm
            .meta
            .get("type_preset")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("literary-weekly-1960-bw");
        return crate::typeset::generate_artwork(
            fallback_type,
            spec,
            artwork_path,
            layout_mode,
            seed,
            layout_dpi,
            slot,
        );
    }
    crate::typeset::generate_artwork(
        &prm.name,
        spec,
        artwork_path,
        layout_mode,
        seed,
        layout_dpi,
        slot,
    )
}

fn generate_for_recipe(
    recipe: &crate::pipeline::Recipe,
    spec: Option<&crate::spec::Spec>,
    artwork_path: Option<&Path>,
    layout_mode: &str,
    seed: i64,
    layout_dpi: Option<f32>,
    slot: Option<&str>,
) -> Result<crate::typeset::GeneratedPage> {
    if let Some(art_path) = artwork_path {
        let dpi = layout_dpi.unwrap_or(recipe.dpi);
        return crate::typeset::generate_direct_artwork(art_path, dpi, &recipe.name, seed);
    }
    let type_preset = recipe
        .type_preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("literary-weekly-1960-bw");
    crate::typeset::generate_artwork(
        type_preset,
        spec,
        None,
        layout_mode,
        seed,
        layout_dpi,
        slot,
    )
}

fn active_process_summary(prm: &PressParams) -> Option<String> {
    match prm.active_process_name()? {
        "cmyk" => Some(format!(
            "cmyk (ucr {:.2}, black_start {:.2}, trapping {:.2}, ben_day {}, plate_jitter_um {:.1})",
            prm.cmyk.ucr,
            prm.cmyk.black_start,
            prm.cmyk.trapping,
            prm.cmyk.ben_day,
            prm.cmyk.plate_jitter_um
        )),
        "riso" => Some(format!(
            "riso ({} drum(s), screening {}, overprint {:.2}, roller_marks {:.2}, smudge {:.2})",
            prm.riso.drums.len(),
            prm.riso.screening,
            prm.riso.overprint_multiply,
            prm.riso.roller_marks,
            prm.riso.smudge
        )),
        "xerox" => Some(format!(
            "xerox (generations {}, contrast {:.2}, threshold {:.2}, speckle {:.2}, streaks {:.2})",
            prm.xerox.generations,
            prm.xerox.contrast,
            prm.xerox.threshold,
            prm.xerox.speckle,
            prm.xerox.streaks
        )),
        "letterpress" => Some(format!(
            "letterpress (deboss {:.2}, width_um {:.1}, squash_halo {:.2}, woodgrain {:.2})",
            prm.letterpress.deboss,
            prm.letterpress.deboss_width_um,
            prm.letterpress.squash_halo,
            prm.letterpress.woodgrain
        )),
        "thermal" => Some(format!(
            "thermal (dither {}, dot_px {:.1}, heat_banding {:.2}, nozzle_streaks {:.2})",
            prm.thermal.dither,
            prm.thermal.dot_px,
            prm.thermal.heat_banding,
            prm.thermal.nozzle_streaks
        )),
        other => Some(other.to_string()),
    }
}

// ================================================================================================
// 1. `presets`
// ================================================================================================

fn cmd_presets(args: PresetsArgs) -> Result<()> {
    match args.action {
        PresetsAction::List { json: as_json } => {
            let presets = crate::model::list_presets()?;
            if as_json {
                let items: Vec<Value> = presets
                    .iter()
                    .map(|p| {
                        json!({
                            "name": p.name,
                            "category": p.category,
                            "aliases": p.aliases,
                            "path": abs_path_string(&p.path),
                            "type_path": p.type_path.as_deref().map(abs_path_string),
                            "has_type": p.type_path.is_some(),
                            "description": p.description,
                            "usable": p.usable,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&items)?);
                return Ok(());
            }

            if presets.is_empty() {
                println!("No presets found in {}", crate::model::presets_dir().display());
                return Ok(());
            }
            for p in &presets {
                let halves = if p.type_path.is_some() {
                    "print + type"
                } else {
                    "print"
                };
                let status = if p.usable { "usable" } else { "experimental" };
                println!("{:<34} [{}] [{}] ({})", p.name, p.category, halves, status);
                if !p.aliases.is_empty() {
                    println!("{:<34} aliases: {}", "", p.aliases.join(", "));
                }
                if !p.description.is_empty() {
                    println!("{:<34} {}", "", p.description);
                }
            }
            Ok(())
        }
        PresetsAction::Show {
            name,
            json: as_json,
            yaml: as_yaml,
        } => {
            let prm = crate::model::load_preset(&name)?;
            let type_preset = crate::spec::load_type_preset(&prm.name)
                .or_else(|_| crate::spec::load_type_preset(&name))
                .ok();

            if as_json {
                let doc = json!({
                    "name": prm.name,
                    "aliases": prm.aliases,
                    "print": prm,
                    "type": type_preset,
                });
                println!("{}", serde_json::to_string_pretty(&doc)?);
                return Ok(());
            }

            if as_yaml {
                print!("{}", prm.to_yaml()?);
                return Ok(());
            }

            let usable = prm
                .meta
                .get("usable")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let desc = prm
                .meta
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            println!(
                "# {} ({})",
                prm.name,
                if usable { "usable" } else { "experimental" }
            );
            if !prm.aliases.is_empty() {
                println!("aliases     {}", prm.aliases.join(", "));
            }
            if !desc.is_empty() {
                println!("description {desc}");
            }
            println!(
                "page        {:.2} x {:.2} in @ {:.2} dpi (seed {})",
                prm.page.width_in, prm.page.height_in, prm.page.dpi, prm.page.seed
            );
            println!(
                "paper       color [{:.3}, {:.3}, {:.3}], yellowing {:.3}, grain {:.3}, bank {}",
                prm.paper.color[0],
                prm.paper.color[1],
                prm.paper.color[2],
                prm.paper.yellowing,
                prm.paper.grain,
                prm.paper.texture_bank.as_deref().unwrap_or("none")
            );
            println!(
                "press       process {}, screening {}, lpi {:.1}, dot_shape {}, dot_gain {:.3}",
                prm.press.process,
                prm.press.screening,
                prm.press.lpi,
                prm.press.dot_shape,
                prm.press.dot_gain
            );
            if let Some(proc_summary) = active_process_summary(&prm) {
                println!("process     {proc_summary}");
            }
            println!(
                "scan        blur_um {:.1}, noise {:.4}, jpeg_quality {}, grey {}",
                prm.scan.blur_um, prm.scan.noise, prm.scan.jpeg_quality, prm.scan.grey
            );
            let n_refstats = crate::model::refstats_paths(&prm).len();
            println!("refstats    {n_refstats} reference profile(s)");
            if let Some(tp) = type_preset {
                let dpi_str = tp
                    .page
                    .dpi
                    .map(|d| format!("{d:.1} dpi"))
                    .unwrap_or_else(|| "auto".to_string());
                println!(
                    "typography  {:.2} x {:.2} in ({}), {} columns, gutter {:.1} pt",
                    tp.page.width_in,
                    tp.page.height_in,
                    dpi_str,
                    tp.grid.columns,
                    tp.grid.gutter_pt
                );
            }
            Ok(())
        }
        PresetsAction::ExportRecipe {
            name,
            json: as_json,
        } => {
            let out = format_export_recipe_output(&name, as_json)?;
            print!("{out}");
            Ok(())
        }
    }
}

fn format_export_recipe_output(name: &str, as_json: bool) -> Result<String> {
    let prm = crate::model::load_preset(name)?;
    let recipe = crate::pipeline::export_preset_to_recipe(&prm);
    if as_json {
        Ok(format!("{}\n", recipe.to_json()?))
    } else {
        recipe.to_yaml()
    }
}

// ================================================================================================
// 1b. `primitives`
// ================================================================================================

fn format_primitives_output(as_json: bool) -> Result<String> {
    let catalog = crate::pipeline::primitives_catalog();
    if as_json {
        Ok(format!("{}\n", serde_json::to_string_pretty(&catalog)?))
    } else {
        Ok(crate::pipeline::format_primitives_text(&catalog))
    }
}

fn cmd_primitives(args: PrimitivesArgs) -> Result<()> {
    let out = format_primitives_output(args.json)?;
    print!("{out}");
    Ok(())
}

// ================================================================================================
// 2. `sim-layers`
// ================================================================================================

fn cmd_sim_layers(args: SimLayersArgs) -> Result<()> {
    validate_quality(args.quality)?;
    if let Some(s) = args.scale {
        validate_positive_f32("--scale", s)?;
    }
    if let Some(m) = args.max_px {
        if m == 0 {
            bail!("--max-px must be greater than 0");
        }
    }

    let (art, manifest_preset, manifest_block, manifest_seed) =
        crate::simulate::load_layers_dir(&args.layers_dir).with_context(|| {
            format!(
                "loading layers directory '{}'",
                args.layers_dir.display()
            )
        })?;

    let preset_name = args.preset.as_deref().unwrap_or(&manifest_preset);
    let mut prm = crate::model::load_preset(preset_name)?;
    let block = if args.block {
        true
    } else if args.page {
        false
    } else {
        manifest_block
    };

    // Apply manifest seed first, then --set overrides, then explicit --seed if provided.
    prm.page.seed = manifest_seed.max(0) as u64;
    crate::model::apply_sets(&mut prm, &args.set)?;
    if let Some(s) = args.seed {
        prm.page.seed = validate_seed(s)?;
    }
    let seed = prm.page.seed as i64;

    let long_side = art.size_px.0.max(art.size_px.1).max(1) as f32;
    let scale = if let Some(s) = args.scale {
        s
    } else if let Some(max_px) = args.max_px {
        (max_px as f32 / long_side).min(1.0)
    } else {
        1.0
    };

    let (rgb, info) = crate::simulate::render(&art, &prm, scale, block)?;
    ensure_parent_dir(&args.output)?;
    crate::img::save_rgb_image(&args.output, &rgb, args.quality)?;

    let timings_ms = build_stage_timings_json(&info);
    let total_ms = info.total_ms().max(0.0);

    let doc = json!({
        "command": "sim-layers",
        "image": abs_path_string(&args.output),
        "preset": prm.name,
        "block": block,
        "seed": seed,
        "size_px": [rgb.w, rgb.h],
        "dpi": round_dp(info.dpi as f64, 2),
        "scale": round_dp(info.scale as f64, 4),
        "timings_ms": timings_ms,
        "notes": info.notes,
    });

    let default_json_path = args.output.with_extension("json");
    let is_stdout = write_sidecar_json(&doc, args.json.as_deref(), &default_json_path)?;
    if !is_stdout {
        println!(
            "sim-layers {} ({}) seed {}  {}x{} px @ {:.2} dpi  {:.1} ms -> {}",
            prm.name,
            if block { "block" } else { "page" },
            seed,
            rgb.w,
            rgb.h,
            info.dpi,
            total_ms,
            args.output.display()
        );
    }
    Ok(())
}

// ================================================================================================
// 3. `render`
// ================================================================================================

fn cmd_render(args: RenderArgs) -> Result<()> {
    cmd_render_with_stdin(args, std::io::stdin())
}

fn cmd_render_with_stdin<R: Read>(args: RenderArgs, mut stdin_reader: R) -> Result<()> {
    let t_total = Instant::now();
    validate_quality(args.quality)?;
    if args.inks.is_some() {
        if args.recipe.is_some() {
            bail!("--inks is for fitted publication --preset renders, not --recipe (use separate.mode=spot_drums in recipes)");
        }
        if args.artwork.is_none() {
            bail!("--inks requires --artwork <PNG>");
        }
    }
    if args.paper.is_some() && args.recipe.is_some() {
        bail!("--paper is for --preset renders (set substrate.color in your --recipe or via --set steps.0.substrate.color=...)");
    }
    if let Some(kd) = args.kd {
        validate_positive_f32("--kd", kd)?;
        if args.recipe.is_some() {
            bail!("--kd is for --preset renders (set plate density in your --recipe)");
        }
    }
    validate_render_inputs(args.spec.as_deref(), args.artwork.as_deref())?;
    if let Some(d) = args.dpi {
        validate_positive_f32("--dpi", d)?;
    }
    if args.preview && args.max_px == 0 {
        bail!("--max-px must be greater than 0");
    }
    if args.preset.is_none() && args.recipe.is_none() {
        bail!("must provide either --preset <NAME> or --recipe <PATH>");
    }

    let appended_steps: Vec<crate::pipeline::PipelineStep> = args
        .append
        .iter()
        .map(|raw| crate::pipeline::parse_step_spec(raw))
        .collect::<Result<Vec<_>>>()?;

    let spec = match &args.spec {
        Some(path) => Some(crate::spec::load_spec(path)?),
        None => None,
    };

    let block = args.block && !args.page;
    let layout_mode = if block { "block" } else { "page" };
    let out_mode = if args.preview { "preview" } else { layout_mode };

    let run_name: String;
    let seed: i64;
    let gen: crate::typeset::GeneratedPage;
    let t_set: f64;
    let rgb: RgbImg;
    let info: RenderInfo;
    let t1: Instant;
    let loaded_preset_for_realism: Option<PressParams>;
    let mut recipe_meta_val: Option<Value> = None;
    let mut recipe_path_meta: Option<Option<String>> = None;
    let mut appended_steps_meta: Option<Value> = None;
    let mut ink_coverage_meta: Option<Value> = None;

    if let Some(ref preset_name) = args.preset {
        let mut prm = crate::model::load_preset(preset_name)?;
        crate::model::apply_sets(&mut prm, &args.set)?;
        if let Some(s) = args.seed {
            prm.page.seed = validate_seed(s)?;
        }
        if let Some(ref paper_raw) = args.paper {
            prm.paper.color = crate::spot::parse_color_spec("--paper", paper_raw)?;
        }
        if let Some(kd) = args.kd {
            let entry = prm.press.ink_density.entry("K".to_string()).or_insert(1.0);
            *entry *= kd;
        }
        seed = prm.page.seed as i64;

        if let Some(ref inks_raw) = args.inks {
            if prm.has_custom_process() {
                bail!(
                    "--inks is for fitted publication presets (e.g. literary-weekly-1960-bw), not custom process preset {:?} ({})",
                    prm.name,
                    prm.active_process_name().unwrap_or("custom")
                );
            }
            let parsed_inks = crate::spot::parse_inks_spec(inks_raw)?;
            prm.press.process = if parsed_inks.len() <= 2 {
                "spot".to_string()
            } else {
                "process".to_string()
            };
            let set_has_dpi = args.set.iter().any(|item| {
                let key = item.split('=').next().unwrap_or("").trim();
                matches!(key, "dpi" | "page.dpi")
            });
            let spot_dpi = if let Some(d) = args.dpi {
                d
            } else if set_has_dpi {
                prm.page.dpi
            } else {
                300.0
            };
            validate_positive_f32("page.dpi", spot_dpi)?;

            let t0 = Instant::now();
            let art_path = args.artwork.as_deref().unwrap();
            let unmix = crate::spot::load_and_unmix_artwork(art_path, &parsed_inks, spot_dpi)?;
            for w in &unmix.warnings {
                eprintln!("warning: {w}");
            }
            let mut cov_map = Map::new();
            for (name, frac) in &unmix.ink_coverage {
                cov_map.insert(name.clone(), json!(round_dp(*frac, 6)));
            }
            ink_coverage_meta = Some(Value::Object(cov_map));
            let (aw, ah) = unmix.artwork.size_px;
            gen = crate::typeset::GeneratedPage {
                artwork: unmix.artwork,
                slot: "spot".to_string(),
                ad_rect: Some([0, 0, aw as i32, ah as i32]),
            };
            t_set = t0.elapsed().as_secs_f64();
        } else {
            let layout_dpi = compute_layout_dpi(&prm, args.dpi, &args.set);
            let t0 = Instant::now();
            gen = generate_for_preset(
                &prm,
                spec.as_ref(),
                args.artwork.as_deref(),
                layout_mode,
                seed,
                layout_dpi,
                args.slot.as_deref(),
            )?;
            t_set = t0.elapsed().as_secs_f64();
        }

        t1 = Instant::now();
        let (aw, ah) = gen.artwork.size_px;
        let scale = if args.preview {
            (args.max_px as f32 / aw.max(ah).max(1) as f32).min(1.0)
        } else {
            1.0
        };
        let (rendered, rinfo) = crate::pipeline::render_preset_with_steps(
            &gen.artwork,
            &prm,
            &appended_steps,
            scale,
            block,
        )?;
        rgb = rendered;
        info = rinfo;
        run_name = prm.name.clone();

        if !appended_steps.is_empty() {
            let mut full_equivalent_recipe = crate::pipeline::export_preset_to_recipe(&prm);
            if let Some(d) = args.dpi {
                full_equivalent_recipe.dpi = d;
            } else if args.inks.is_some() {
                full_equivalent_recipe.dpi = gen.artwork.dpi;
            }
            full_equivalent_recipe
                .steps
                .extend(appended_steps.iter().cloned());
            recipe_meta_val = Some(
                serde_json::to_value(&full_equivalent_recipe)
                    .context("serializing equivalent recipe")?,
            );
            appended_steps_meta =
                Some(serde_json::to_value(&appended_steps).context("serializing appended steps")?);
            loaded_preset_for_realism = None;
        } else {
            loaded_preset_for_realism = Some(prm);
        }
    } else if let Some(ref recipe_arg) = args.recipe {
        let (mut recipe, recipe_abs_path) = if recipe_arg == "-" {
            let mut raw = String::new();
            stdin_reader
                .read_to_string(&mut raw)
                .context("reading recipe from stdin")?;
            let r = crate::pipeline::load_recipe_from_str(&raw)
                .context("parsing recipe from stdin")?;
            (r, None)
        } else {
            let p = Path::new(recipe_arg);
            let r = crate::pipeline::load_recipe_from_path(p)?;
            (r, Some(abs_path_string(p)))
        };

        crate::pipeline::apply_recipe_sets(&mut recipe, &args.set)?;
        if let Some(s) = args.seed {
            recipe.seed = validate_seed(s)?;
        }
        if let Some(d) = args.dpi {
            recipe.dpi = d;
        }
        validate_positive_f32("recipe.dpi", recipe.dpi)?;

        if !appended_steps.is_empty() {
            recipe.steps.extend(appended_steps.iter().cloned());
        }
        seed = recipe.seed as i64;

        let t0 = Instant::now();
        gen = generate_for_recipe(
            &recipe,
            spec.as_ref(),
            args.artwork.as_deref(),
            layout_mode,
            seed,
            Some(recipe.dpi),
            args.slot.as_deref(),
        )?;
        t_set = t0.elapsed().as_secs_f64();

        t1 = Instant::now();
        let (aw, ah) = gen.artwork.size_px;
        let scale = if args.preview {
            (args.max_px as f32 / aw.max(ah).max(1) as f32).min(1.0)
        } else {
            1.0
        };
        let (rendered, rinfo) = crate::pipeline::render_recipe(&gen.artwork, &recipe, scale, block)?;
        rgb = rendered;
        info = rinfo;
        run_name = recipe.name.clone();

        recipe_meta_val =
            Some(serde_json::to_value(&recipe).context("serializing recipe metadata")?);
        recipe_path_meta = Some(recipe_abs_path);
        if !appended_steps.is_empty() {
            appended_steps_meta =
                Some(serde_json::to_value(&appended_steps).context("serializing appended steps")?);
        }
        loaded_preset_for_realism = None;
    } else {
        bail!("must provide either --preset <NAME> or --recipe <PATH>");
    }

    let (aw, ah) = gen.artwork.size_px;

    let (bundle, out_image_path, default_json_path) = match &args.output {
        Some(out_path) => {
            ensure_parent_dir(out_path)?;
            (None, out_path.clone(), out_path.with_extension("json"))
        }
        None => {
            let store_root = store::resolve_runs_dir(args.runs_dir.as_deref());
            let b = store::allocate_run_bundle(
                &store_root,
                "render",
                &run_name,
                args.spec.as_deref(),
                args.artwork.as_deref(),
            )?;
            let img_p = b.image_path.clone();
            let json_p = b.json_path.clone();
            (Some(b), img_p, json_p)
        }
    };

    let mut cleanup_guard = BundleCleanupGuard::new(bundle.as_ref());

    crate::img::save_rgb_image(&out_image_path, &rgb, args.quality)?;
    let t_print = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let realism_val: Option<Value> = match loaded_preset_for_realism {
        Some(ref prm) if !args.no_realism && !crate::model::refstats_paths(prm).is_empty() => {
            let rep = crate::calibrate::score_image(&rgb, prm, Some(info.dpi))?;
            Some(serde_json::to_value(&rep).context("serializing RealismReport")?)
        }
        _ => None,
    };
    let t_realism = t2.elapsed().as_secs_f64();
    let t_all = t_total.elapsed().as_secs_f64();

    let session = store::resolve_session(args.session.as_deref());
    let tag = normalize_optional_label(args.tag.as_deref());
    let json_record_path =
        resolve_sidecar_json_path(args.json.as_deref(), &default_json_path)
            .as_deref()
            .map(abs_path_string);

    let mut doc = json!({
        "tool": { "name": TOOL_NAME, "version": TOOL_VERSION },
        "command": "render",
        "image": abs_path_string(&out_image_path),
        "preset": run_name,
        "mode": out_mode,
        "seed": seed,
        "page": {
            "size_px": [aw, ah],
            "dpi": round_dp(gen.artwork.dpi as f64, 2),
            "image_px": [rgb.w, rgb.h],
            "slot": gen.slot,
            "ad_rect": gen.ad_rect,
        },
        "timings_ms": build_stage_timings_json(&info),
        "timings_s": {
            "set": round_dp(t_set, 3),
            "print": round_dp(t_print, 3),
            "realism": round_dp(t_realism, 3),
            "total": round_dp(t_all, 3),
        },
        "realism": realism_val,
    });

    if let Some(obj) = doc.as_object_mut() {
        if let Some(r_val) = recipe_meta_val {
            obj.insert("recipe".to_string(), r_val);
        }
        if let Some(r_path) = recipe_path_meta {
            obj.insert("recipe_path".to_string(), json!(r_path));
        }
        if let Some(app_val) = appended_steps_meta {
            obj.insert("appended_steps".to_string(), app_val);
        }
        if let Some(ic) = ink_coverage_meta {
            obj.insert("ink_coverage".to_string(), ic);
        }
        if let Some(ref b) = bundle {
            obj.insert("run_id".to_string(), json!(b.run_id));
            obj.insert("run_dir".to_string(), json!(abs_path_string(&b.run_dir)));
            obj.insert("session".to_string(), json!(session));
            obj.insert("tag".to_string(), json!(tag));
            obj.insert("created_at".to_string(), json!(b.created_at));
            obj.insert("json".to_string(), json!(json_record_path));
        }
    }

    let is_stdout = write_sidecar_json(&doc, args.json.as_deref(), &default_json_path)?;

    if let Some(ref b) = bundle {
        let realism_score = realism_val
            .as_ref()
            .map(|v| round_dp(summarize_realism_json(v).score, 4));
        let record = RunRecord {
            run_id: b.run_id.clone(),
            created_at: b.created_at.clone(),
            created_epoch_s: b.created_epoch_s,
            command: "render".to_string(),
            preset: run_name.clone(),
            input: args
                .spec
                .as_deref()
                .or(args.artwork.as_deref())
                .map(abs_path_string),
            session,
            tag,
            run_dir: abs_path_string(&b.run_dir),
            image: abs_path_string(&b.image_path),
            json: json_record_path,
            loupes: store::discover_loupes(&b.run_dir),
            realism_score,
            duration_ms: round_dp(t_all * 1000.0, 2),
        };
        store::append_index(&b.store_root, &record)?;
    }
    cleanup_guard.disarm();

    if !is_stdout {
        let rl_str = match &realism_val {
            Some(v) => {
                let s = summarize_realism_json(v);
                if s.partial {
                    format!("{:.3} (partial)", s.score)
                } else {
                    format!("{:.3}", s.score)
                }
            }
            None => "n/a".to_string(),
        };
        if let Some(ref b) = bundle {
            println!(
                "run_id {}  render {} ({}) seed {}  {}x{} px  slot {}  realism {}  (set {:.2}s, print {:.2}s, realism {:.2}s, total {:.2}s) -> {}",
                b.run_id,
                run_name,
                out_mode,
                seed,
                rgb.w,
                rgb.h,
                gen.slot,
                rl_str,
                t_set,
                t_print,
                t_realism,
                t_all,
                abs_path_string(&out_image_path)
            );
        } else {
            println!(
                "render {} ({}) seed {}  {}x{} px  slot {}  realism {}  (set {:.2}s, print {:.2}s, realism {:.2}s, total {:.2}s) -> {}",
                run_name,
                out_mode,
                seed,
                rgb.w,
                rgb.h,
                gen.slot,
                rl_str,
                t_set,
                t_print,
                t_realism,
                t_all,
                out_image_path.display()
            );
        }
    }
    Ok(())
}

// ================================================================================================
// 4. `score`
// ================================================================================================

fn cmd_score(args: ScoreArgs) -> Result<()> {
    if !args.image.is_file() {
        bail!("--image '{}': file not found", args.image.display());
    }
    if let Some(d) = args.dpi {
        validate_positive_f32("--dpi", d)?;
    }

    let rgb = crate::img::load_rgb_image(&args.image)?;
    let prm = crate::model::load_preset(&args.preset)?;
    let rep = crate::calibrate::score_image(&rgb, &prm, args.dpi)?;
    let rep_val = serde_json::to_value(&rep).context("serializing RealismReport")?;
    let summary = summarize_realism_json(&rep_val);

    let mut doc_map = Map::new();
    doc_map.insert(
        "tool".to_string(),
        json!({ "name": TOOL_NAME, "version": TOOL_VERSION }),
    );
    doc_map.insert("command".to_string(), json!("score"));
    doc_map.insert("image".to_string(), json!(abs_path_string(&args.image)));
    doc_map.insert("preset".to_string(), json!(prm.name));
    doc_map.insert("size_px".to_string(), json!([rgb.w, rgb.h]));
    doc_map.insert(
        "dpi".to_string(),
        match args.dpi {
            Some(d) => json!(round_dp(d as f64, 2)),
            None => Value::Null,
        },
    );
    if let Value::Object(rep_fields) = &rep_val {
        for (k, v) in rep_fields {
            doc_map.insert(k.clone(), v.clone());
        }
    }
    let doc = Value::Object(doc_map);

    let mut wrote_stdout = false;
    let mut wrote_json_path: Option<PathBuf> = None;
    if let Some(target) = args.json.as_deref() {
        let pretty = serde_json::to_string_pretty(&doc).context("serializing score JSON")?;
        if target == "-" {
            println!("{pretty}");
            wrote_stdout = true;
        } else {
            let p = store::expand_tilde(Path::new(target), store::home_dir().as_deref());
            ensure_parent_dir(&p)?;
            std::fs::write(&p, format!("{pretty}\n"))
                .with_context(|| format!("writing score JSON to '{}'", p.display()))?;
            wrote_json_path = Some(p);
        }
    }

    if !wrote_stdout {
        let dpi_label = args
            .dpi
            .map(|d| format!("{d:.1}"))
            .unwrap_or_else(|| "auto".to_string());
        println!(
            "score    {:.4} (raw {:.4}, weight {:.0}%, refs {}, {:.1} ms){}",
            summary.score,
            summary.score_raw,
            summary.weight_share * 100.0,
            summary.n_refs,
            summary.elapsed_ms,
            if summary.partial { " [PARTIAL]" } else { "" }
        );
        println!(
            "preset   {}  image {}x{} px  dpi {}",
            prm.name, rgb.w, rgb.h, dpi_label
        );
        if let Some(subs) = rep_val.get("subscores").and_then(Value::as_object) {
            let mut keys: Vec<&String> = subs.keys().collect();
            keys.sort();
            for k in keys {
                match subs[k].as_f64() {
                    Some(v) => println!("  {k:<24} {v:.3}"),
                    None => println!("  {k:<24} n/a"),
                }
            }
        }
        if let Some(warnings) = rep_val.get("warnings").and_then(Value::as_array) {
            for w in warnings {
                if let Some(s) = w.as_str() {
                    println!("  ! {s}");
                }
            }
        }
        if let Some(p) = wrote_json_path {
            println!("wrote    {}", p.display());
        }
    }

    Ok(())
}

// ================================================================================================
// 5. `sweep`
// ================================================================================================

struct CellJob {
    id: String,
    row: usize,
    col: usize,
    overrides: BTreeMap<String, String>,
}

struct CellOutput {
    id: String,
    row: usize,
    col: usize,
    overrides: BTreeMap<String, String>,
    image_path: PathBuf,
    thumb: RgbImg,
    dpi: f32,
    render_ms: f64,
    realism_json: Option<Value>,
    score: Option<f64>,
    partial: bool,
}

fn cmd_sweep(args: SweepArgs) -> Result<()> {
    let t_total = Instant::now();
    validate_quality(args.quality)?;
    validate_render_inputs(args.spec.as_deref(), args.artwork.as_deref())?;
    if let Some(d) = args.dpi {
        validate_positive_f32("--dpi", d)?;
    }
    if args.max_px == 0 {
        bail!("--max-px must be greater than 0");
    }
    if args.score_px == 0 {
        bail!("--score-px must be greater than 0");
    }
    if args.param.is_empty() || args.param.len() > 2 {
        bail!(
            "sweep requires 1 or 2 --param axes, got {}",
            args.param.len()
        );
    }

    let mut prm0 = crate::model::load_preset(&args.preset)?;
    crate::model::apply_sets(&mut prm0, &args.set)?;
    if let Some(s) = args.seed {
        prm0.page.seed = validate_seed(s)?;
    }
    let seed = prm0.page.seed as i64;
    let layout_dpi = compute_layout_dpi(&prm0, args.dpi, &args.set);

    let axes: Vec<(String, Vec<String>)> = args
        .param
        .iter()
        .map(|s| crate::model::parse_sweep_axis_with_params(s, &prm0))
        .collect::<Result<_>>()?;

    let is_2d = axes.len() == 2;
    let col_vals = &axes[0].1;
    let row_vals: Vec<Option<&String>> = if is_2d {
        axes[1].1.iter().map(Some).collect()
    } else {
        vec![None]
    };
    let nrows = row_vals.len();
    let ncols = col_vals.len();

    let mut jobs = Vec::with_capacity(nrows * ncols);
    for (ri, rv) in row_vals.iter().enumerate() {
        for (ci, cv) in col_vals.iter().enumerate() {
            let cid = if is_2d {
                format!("r{ri}c{ci}")
            } else {
                format!("c{ci}")
            };
            let mut overrides = BTreeMap::new();
            overrides.insert(axes[0].0.clone(), cv.clone());
            if let Some(rv_str) = rv {
                overrides.insert(axes[1].0.clone(), (*rv_str).clone());
            }
            jobs.push(CellJob {
                id: cid,
                row: ri,
                col: ci,
                overrides,
            });
        }
    }

    // Pre-validate every job's --param overrides before typesetting or allocating any bundle dir.
    for job in &jobs {
        let mut prm_check = prm0.clone();
        for (k, v) in &job.overrides {
            crate::model::apply_set(&mut prm_check, k, v)?;
        }
    }

    let spec = match &args.spec {
        Some(path) => Some(crate::spec::load_spec(path)?),
        None => None,
    };

    let block = args.block && !args.page;
    let layout_mode = if block { "block" } else { "page" };

    // Generate PageArtwork ONCE.
    let t0 = Instant::now();
    let gen = generate_for_preset(
        &prm0,
        spec.as_ref(),
        args.artwork.as_deref(),
        layout_mode,
        seed,
        layout_dpi,
        args.slot.as_deref(),
    )?;
    let t_set = t0.elapsed().as_secs_f64();

    // Prepare output directories before parallel fan-out.
    let (bundle, out_image_path, default_json_path, cells_dir): (
        Option<RunBundle>,
        PathBuf,
        PathBuf,
        PathBuf,
    ) = match &args.output {
        Some(out_path) => {
            ensure_parent_dir(out_path)?;
            let out_parent = out_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let out_stem = out_path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("sheet");
            let cells = out_parent.join(format!("{out_stem}.cells"));
            std::fs::create_dir_all(&cells).with_context(|| {
                format!("creating sweep cells directory '{}'", cells.display())
            })?;
            (None, out_path.clone(), out_path.with_extension("json"), cells)
        }
        None => {
            let store_root = store::resolve_runs_dir(args.runs_dir.as_deref());
            let b = store::allocate_run_bundle(
                &store_root,
                "sweep",
                &prm0.name,
                args.spec.as_deref(),
                args.artwork.as_deref(),
            )?;
            let img_p = b.image_path.clone();
            let json_p = b.json_path.clone();
            let cells = b
                .cells_dir
                .clone()
                .unwrap_or_else(|| b.run_dir.join("cells"));
            (Some(b), img_p, json_p, cells)
        }
    };
    let mut cleanup_guard = BundleCleanupGuard::new(bundle.as_ref());

    let (aw, ah) = gen.artwork.size_px;
    let art_long = aw.max(ah).max(1) as f32;
    let has_refstats = !crate::model::refstats_paths(&prm0).is_empty();
    let do_realism = !args.no_realism && has_refstats;
    let render_scale = if args.full {
        1.0_f32
    } else if !do_realism {
        (args.max_px as f32 / art_long).min(1.0)
    } else {
        (args.score_px as f32 / art_long).min(1.0)
    };

    // Render & optionally score all cells in parallel with Rayon.
    let t1 = Instant::now();
    let mut cell_outputs: Vec<CellOutput> = jobs
        .into_par_iter()
        .map(|job| -> Result<CellOutput> {
            let mut prm = prm0.clone();
            for (k, v) in &job.overrides {
                crate::model::apply_set(&mut prm, k, v)?;
            }

            let (rendered, info) =
                crate::simulate::render(&gen.artwork, &prm, render_scale, block)?;

            let long_side = rendered.w.max(rendered.h).max(1);
            let thumb = if long_side > args.max_px {
                let k = args.max_px as f32 / long_side as f32;
                let nw = ((rendered.w as f32 * k).round() as usize).max(1);
                let nh = ((rendered.h as f32 * k).round() as usize).max(1);
                crate::img::resize_rgb(&rendered, nw, nh)
            } else {
                rendered.clone()
            };

            let cell_path = cells_dir.join(format!("{}.png", job.id));
            crate::img::save_rgb_image(&cell_path, &thumb, 92)?;

            let (realism_json, score, partial) =
                if !do_realism || crate::model::refstats_paths(&prm).is_empty() {
                    (None, None, false)
                } else {
                    let rep = crate::calibrate::score_image(&rendered, &prm, Some(info.dpi))?;
                    let val = serde_json::to_value(&rep).context("serializing RealismReport")?;
                    let s = summarize_realism_json(&val);
                    (Some(val), Some(s.score), s.partial)
                };

            Ok(CellOutput {
                id: job.id,
                row: job.row,
                col: job.col,
                overrides: job.overrides,
                image_path: cell_path,
                thumb,
                dpi: info.dpi,
                render_ms: info.total_ms().max(0.0),
                realism_json,
                score,
                partial,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    cell_outputs.sort_by_key(|c| (c.row, c.col));

    let best_pair: Option<(String, f64)> = cell_outputs
        .iter()
        .filter_map(|c| c.score.filter(|s| s.is_finite()).map(|s| (c, s)))
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(c, s)| (c.id.clone(), s));
    let best_cell: Option<String> = best_pair.as_ref().map(|(id, _)| id.clone());
    let best_score: Option<f64> = best_pair.as_ref().map(|(_, s)| round_dp(*s, 4));

    let sheet = stitch_contact_sheet(
        &cell_outputs,
        nrows,
        ncols,
        &axes,
        &prm0.name,
        seed,
        best_cell.as_deref(),
    );
    crate::img::save_rgb_image(&out_image_path, &sheet, args.quality)?;
    let t_sweep = t1.elapsed().as_secs_f64();
    let t_all = t_total.elapsed().as_secs_f64();

    let axes_json: Vec<Value> = axes
        .iter()
        .map(|(k, vals)| {
            json!({
                "param": k,
                "path": crate::model::resolve_alias(k),
                "values": vals,
            })
        })
        .collect();

    let cells_json: Vec<Value> = cell_outputs
        .iter()
        .map(|c| {
            json!({
                "id": c.id,
                "row": c.row,
                "col": c.col,
                "overrides": c.overrides,
                "image": abs_path_string(&c.image_path),
                "dpi": round_dp(c.dpi as f64, 2),
                "render_ms": round_dp(c.render_ms, 2),
                "realism": c.realism_json,
            })
        })
        .collect();

    let scoring_mode = if !do_realism {
        "none"
    } else if args.full {
        "full"
    } else {
        "partial"
    };

    let session = store::resolve_session(args.session.as_deref());
    let tag = normalize_optional_label(args.tag.as_deref());
    let json_record_path =
        resolve_sidecar_json_path(args.json.as_deref(), &default_json_path)
            .as_deref()
            .map(abs_path_string);

    let mut doc = json!({
        "tool": { "name": TOOL_NAME, "version": TOOL_VERSION },
        "command": "sweep",
        "image": abs_path_string(&out_image_path),
        "preset": prm0.name,
        "mode": layout_mode,
        "seed": seed,
        "scoring": scoring_mode,
        "axes": axes_json,
        "page": {
            "size_px": [aw, ah],
            "dpi": round_dp(gen.artwork.dpi as f64, 2),
            "slot": gen.slot,
            "ad_rect": gen.ad_rect,
        },
        "cells": cells_json,
        "best_cell": best_cell,
        "timings_s": {
            "set": round_dp(t_set, 3),
            "sweep": round_dp(t_sweep, 3),
            "total": round_dp(t_all, 3),
        },
    });

    if let Some(ref b) = bundle {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("run_id".to_string(), json!(b.run_id));
            obj.insert("run_dir".to_string(), json!(abs_path_string(&b.run_dir)));
            obj.insert("session".to_string(), json!(session));
            obj.insert("tag".to_string(), json!(tag));
            obj.insert("created_at".to_string(), json!(b.created_at));
            obj.insert("json".to_string(), json!(json_record_path));
        }
    }

    let is_stdout = write_sidecar_json(&doc, args.json.as_deref(), &default_json_path)?;

    if let Some(ref b) = bundle {
        let record = RunRecord {
            run_id: b.run_id.clone(),
            created_at: b.created_at.clone(),
            created_epoch_s: b.created_epoch_s,
            command: "sweep".to_string(),
            preset: prm0.name.clone(),
            input: args
                .spec
                .as_deref()
                .or(args.artwork.as_deref())
                .map(abs_path_string),
            session,
            tag,
            run_dir: abs_path_string(&b.run_dir),
            image: abs_path_string(&b.image_path),
            json: json_record_path,
            loupes: store::discover_loupes(&b.run_dir),
            realism_score: best_score,
            duration_ms: round_dp(t_all * 1000.0, 2),
        };
        store::append_index(&b.store_root, &record)?;
    }
    cleanup_guard.disarm();

    if !is_stdout {
        for c in &cell_outputs {
            let ov_str = c
                .overrides
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ");
            let score_str = match c.score {
                Some(s) if c.partial => format!("{s:.3} (partial)"),
                Some(s) => format!("{s:.3}"),
                None => "n/a".to_string(),
            };
            println!(
                "{:<6} {:<36} realism {:<16} ({:.0} ms)",
                c.id, ov_str, score_str, c.render_ms
            );
        }
        if let Some(best) = &best_cell {
            println!("best   {best}");
        }
        if let Some(ref b) = bundle {
            println!(
                "run_id {}  sweep  {} cells (set {:.2}s, sweep {:.2}s, total {:.2}s) -> {}",
                b.run_id,
                cell_outputs.len(),
                t_set,
                t_sweep,
                t_all,
                abs_path_string(&out_image_path)
            );
        } else {
            println!(
                "sweep  {} cells (set {:.2}s, sweep {:.2}s, total {:.2}s) -> {}",
                cell_outputs.len(),
                t_set,
                t_sweep,
                t_all,
                out_image_path.display()
            );
        }
    }

    Ok(())
}

// ================================================================================================
// 6. `runs`
// ================================================================================================

fn format_run_detail(r: &RunRecord) -> String {
    let mut lines = Vec::new();
    lines.push(format!("run_id      {}", r.run_id));
    lines.push(format!("created_at  {}", r.created_at));
    lines.push(format!("command     {}", r.command));
    lines.push(format!("preset      {}", r.preset));
    if let Some(ref sess) = r.session {
        lines.push(format!("session     {sess}"));
    }
    if let Some(ref tag) = r.tag {
        lines.push(format!("tag         {tag}"));
    }
    if let Some(ref inp) = r.input {
        lines.push(format!("input       {inp}"));
    }
    let rl_str = match r.realism_score {
        Some(s) => format!("{s:.4}"),
        None => "n/a".to_string(),
    };
    lines.push(format!("realism     {rl_str}"));
    lines.push(format!("duration    {:.2} ms", r.duration_ms));
    lines.push(format!("run_dir     {}", r.run_dir));
    lines.push(format!("image       {}", r.image));
    lines.push(format!(
        "json        {}",
        r.json.as_deref().unwrap_or("none")
    ));
    if !r.loupes.is_empty() {
        lines.push(format!("loupes      {}", r.loupes.join(", ")));
    }
    lines.join("\n")
}

fn format_run_list_entry(r: &RunRecord) -> String {
    let rl_str = match r.realism_score {
        Some(s) => format!("{s:.3}"),
        None => "n/a".to_string(),
    };
    let mut meta_parts = Vec::new();
    if let Some(ref sess) = r.session {
        meta_parts.push(format!("session={sess}"));
    }
    if let Some(ref tag) = r.tag {
        meta_parts.push(format!("tag={tag}"));
    }
    let meta_suffix = if meta_parts.is_empty() {
        String::new()
    } else {
        format!("  [{}]", meta_parts.join(" "))
    };

    let mut out = format!(
        "{}  {}  {:<6}  {:<26}  realism {:<6}  {:.0} ms{}\n  image   {}\n  json    {}\n  run_dir {}",
        r.run_id,
        r.created_at,
        r.command,
        r.preset,
        rl_str,
        r.duration_ms,
        meta_suffix,
        r.image,
        r.json.as_deref().unwrap_or("none"),
        r.run_dir,
    );
    if !r.loupes.is_empty() {
        out.push_str(&format!("\n  loupes  {}", r.loupes.join(", ")));
    }
    out
}

fn format_clean_report(rep: &CleanReport) -> String {
    let mut lines = Vec::new();
    let verb = if rep.dry_run {
        "would remove"
    } else {
        "removed"
    };
    lines.push(format!(
        "{} {} run(s), kept {} (skipped {}) in {}",
        verb,
        rep.removed.len(),
        rep.kept,
        rep.skipped.len(),
        rep.runs_dir
    ));
    for r in &rep.removed {
        lines.push(format!(
            "  {} {}  {}  {}",
            if rep.dry_run { "[dry-run]" } else { "[-]" },
            r.run_id,
            r.created_at,
            r.run_dir
        ));
    }
    for s in &rep.skipped {
        lines.push(format!(
            "  [skipped] {}  {}  ({})",
            s.run_id, s.run_dir, s.reason
        ));
    }
    lines.join("\n")
}

fn resolve_run_for_show(store_root: &Path, run_id: &str) -> Result<RunRecord> {
    let records = store::read_index(store_root)?;
    let mut rec = store::resolve_run(&records, run_id)?.clone();
    if rec.loupes.is_empty() {
        rec.loupes = store::discover_loupes(Path::new(&rec.run_dir));
    }
    Ok(rec)
}

fn cmd_runs(args: RunsArgs) -> Result<()> {
    let store_root = store::resolve_runs_dir(args.runs_dir.as_deref());
    match args.action {
        RunsAction::Path { json: as_json } => {
            if as_json {
                let doc = json!({
                    "runs_dir": store_root.display().to_string(),
                    "index": store::index_path(&store_root).display().to_string(),
                });
                println!("{}", serde_json::to_string_pretty(&doc)?);
            } else {
                println!("{}", store_root.display());
            }
            Ok(())
        }
        RunsAction::List {
            limit,
            preset,
            session,
            tag,
            json: as_json,
        } => {
            let preset = normalize_optional_label(preset.as_deref());
            let session = normalize_optional_label(session.as_deref());
            let tag = normalize_optional_label(tag.as_deref());
            let records = store::read_index(&store_root)?;
            let mut filtered = store::filter_runs(
                records,
                preset.as_deref(),
                session.as_deref(),
                tag.as_deref(),
            );
            filtered.truncate(limit);

            if as_json {
                println!("{}", serde_json::to_string_pretty(&filtered)?);
                return Ok(());
            }

            if filtered.is_empty() {
                println!("No runs found in {}", store_root.display());
                return Ok(());
            }
            for r in &filtered {
                println!("{}", format_run_list_entry(r));
            }
            Ok(())
        }
        RunsAction::Latest {
            session,
            preset,
            tag,
            json: as_json,
        } => {
            let preset = normalize_optional_label(preset.as_deref());
            let session = normalize_optional_label(session.as_deref());
            let tag = normalize_optional_label(tag.as_deref());
            let records = store::read_index(&store_root)?;
            let filtered = store::filter_runs(
                records,
                preset.as_deref(),
                session.as_deref(),
                tag.as_deref(),
            );
            let Some(latest) = filtered.first() else {
                bail!("no matching runs found in '{}'", store_root.display());
            };
            if as_json {
                println!("{}", serde_json::to_string_pretty(latest)?);
            } else {
                println!("{}", format_run_detail(latest));
            }
            Ok(())
        }
        RunsAction::Show {
            run_id,
            json: as_json,
        } => {
            let rec = resolve_run_for_show(&store_root, &run_id)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rec)?);
            } else {
                println!("{}", format_run_detail(&rec));
            }
            Ok(())
        }
        RunsAction::Clean {
            keep,
            older_than_days,
            session,
            dry_run,
            json: as_json,
        } => {
            let session = normalize_optional_label(session.as_deref());
            let opts = CleanOptions {
                keep,
                older_than_days,
                session,
                dry_run,
            };
            let report = store::clean_runs(&store_root, &opts)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_clean_report(&report));
            }
            Ok(())
        }
    }
}

// ================================================================================================
// 7. `fonts`
// ================================================================================================

fn cmd_fonts(args: FontsArgs) -> Result<()> {
    match args.action {
        FontsAction::List { json: as_json } => {
            let report = crate::fonts::list_fonts()?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Font cache: {} ({} total: {} ok, {} missing, {} mismatch)",
                    report.cache_dir.display(),
                    report.total,
                    report.ok,
                    report.missing,
                    report.mismatch
                );
                for entry in &report.fonts {
                    let short_sha = &entry.sha256[..entry.sha256.len().min(16)];
                    println!(
                        "{:<8}  {:<52}  {}  {}",
                        entry.status.as_str(),
                        entry.key,
                        short_sha,
                        entry.url
                    );
                }
            }
            Ok(())
        }
        FontsAction::Check { json: as_json } => {
            let report = crate::fonts::check_fonts()?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else if report.passed {
                println!(
                    "ok: all {} pinned fonts verified in {}",
                    report.total,
                    report.cache_dir.display()
                );
            } else {
                for p in &report.problems {
                    match &p.actual_sha256 {
                        Some(actual) => println!(
                            "{:<8}  {}  (expected {}..., got {}...)",
                            p.status.as_str(),
                            p.key,
                            &p.expected_sha256[..p.expected_sha256.len().min(16)],
                            &actual[..actual.len().min(16)]
                        ),
                        None => println!("{:<8}  {}", p.status.as_str(), p.key),
                    }
                }
                println!(
                    "failed: {} missing, {} mismatch ({}/{} ok) in {}; run 'papel fonts fetch'",
                    report.missing,
                    report.mismatch,
                    report.ok,
                    report.total,
                    report.cache_dir.display()
                );
            }
            if !report.passed {
                bail!(
                    "font check failed: {} missing, {} mismatch out of {} pinned fonts",
                    report.missing,
                    report.mismatch,
                    report.total
                );
            }
            Ok(())
        }
        FontsAction::Fetch {
            force,
            json: as_json,
        } => {
            let report = crate::fonts::fetch_fonts(force)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "fetched {} font(s), {} already ok, {} license(s) copied into {}",
                    report.downloaded.len(),
                    report.skipped.len(),
                    report.licenses_copied,
                    report.cache_dir.display()
                );
            }
            Ok(())
        }
        FontsAction::Export { dir } => {
            let report = crate::fonts::export_fonts(&dir)?;
            println!(
                "exported {} font(s), {} alias(es), {} license(s) to {} (fetched {})",
                report.fonts_exported,
                report.aliases_created,
                report.licenses_copied,
                report.dest_dir.display(),
                report.fetched
            );
            Ok(())
        }
    }
}

// ================================================================================================
// Contact Sheet Stitching & Minimal Bitmap Label Renderer
// ================================================================================================

fn stitch_contact_sheet(
    cells: &[CellOutput],
    nrows: usize,
    ncols: usize,
    axes: &[(String, Vec<String>)],
    preset: &str,
    seed: i64,
    best_cell: Option<&str>,
) -> RgbImg {
    let cell_w = cells.iter().map(|c| c.thumb.w).max().unwrap_or(64);
    let cell_h = cells.iter().map(|c| c.thumb.h).max().unwrap_or(64);

    let pad = 16usize;
    let label_h = 42usize;
    let top_h = 46usize;
    let left_w = if nrows > 1 { 156usize } else { 0usize };

    let sheet_w = left_w + pad + ncols * (cell_w + pad);
    let sheet_h = top_h + pad + nrows * (cell_h + label_h + pad);

    let bg = [244.0 / 255.0, 241.0 / 255.0, 234.0 / 255.0];
    let ink = [30.0 / 255.0, 28.0 / 255.0, 24.0 / 255.0];
    let border = [196.0 / 255.0, 191.0 / 255.0, 181.0 / 255.0];
    let good = [47.0 / 255.0, 107.0 / 255.0, 58.0 / 255.0];
    let mid = [160.0 / 255.0, 110.0 / 255.0, 20.0 / 255.0];
    let low = [163.0 / 255.0, 38.0 / 255.0, 27.0 / 255.0];

    let mut sheet = RgbImg::filled(sheet_w, sheet_h, bg);

    // Header title
    let title = if axes.len() == 2 {
        format!(
            "{} | SEED {} | {} ACROSS, {} DOWN",
            preset, seed, axes[0].0, axes[1].0
        )
    } else {
        format!("{} | SEED {} | {} ACROSS", preset, seed, axes[0].0)
    };
    draw_text(&mut sheet, pad, 14, &title, ink, 2);

    // Row labels on the left for 2D grids
    if nrows > 1 && axes.len() == 2 {
        let row_key = axes[1].0.rsplit('.').next().unwrap_or(&axes[1].0);
        for (ri, rv) in axes[1].1.iter().enumerate() {
            let y_base = top_h + ri * (cell_h + label_h + pad) + cell_h / 2;
            draw_text(&mut sheet, pad, y_base.saturating_sub(14), row_key, ink, 2);
            draw_text(&mut sheet, pad, y_base + 4, &format!("={rv}"), ink, 2);
        }
    }

    // Paste cells + borders + labels
    for c in cells {
        let x0 = left_w + pad + c.col * (cell_w + pad);
        let y0 = top_h + c.row * (cell_h + label_h + pad);

        // Center thumbnail in tile box if dimensions vary slightly
        let ox = x0 + (cell_w.saturating_sub(c.thumb.w)) / 2;
        let oy = y0 + (cell_h.saturating_sub(c.thumb.h)) / 2;
        blit_rgb(&mut sheet, &c.thumb, ox, oy);

        let is_best = best_cell.is_some_and(|b| b == c.id);
        let (bcol, bthick) = if is_best { (good, 2usize) } else { (border, 1usize) };
        draw_rect_border(&mut sheet, x0, y0, cell_w, cell_h, bcol, bthick);

        let ov_label = c
            .overrides
            .iter()
            .map(|(k, v)| {
                let leaf = k.rsplit('.').next().unwrap_or(k);
                format!("{leaf}={v}")
            })
            .collect::<Vec<_>>()
            .join(" ");
        let line1 = format!("{} {}", c.id, ov_label);
        draw_text(&mut sheet, x0, y0 + cell_h + 6, &line1, ink, 2);

        if let Some(s) = c.score {
            let scol = if s >= 0.5 {
                good
            } else if s >= 0.25 {
                mid
            } else {
                low
            };
            let line2 = if c.partial {
                format!("REALISM {s:.3} (PARTIAL)")
            } else {
                format!("REALISM {s:.3}")
            };
            draw_text(&mut sheet, x0, y0 + cell_h + 24, &line2, scol, 2);
        }
    }

    sheet
}

fn blit_rgb(dst: &mut RgbImg, src: &RgbImg, dst_x: usize, dst_y: usize) {
    if dst_x >= dst.w || dst_y >= dst.h {
        return;
    }
    let copy_w = src.w.min(dst.w - dst_x);
    let copy_h = src.h.min(dst.h - dst_y);
    for y in 0..copy_h {
        let src_start = y * src.w * 3;
        let dst_start = ((dst_y + y) * dst.w + dst_x) * 3;
        dst.data[dst_start..dst_start + copy_w * 3]
            .copy_from_slice(&src.data[src_start..src_start + copy_w * 3]);
    }
}

fn draw_rect_border(
    img: &mut RgbImg,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    color: [f32; 3],
    thickness: usize,
) {
    if w == 0 || h == 0 || thickness == 0 {
        return;
    }
    let x1 = (x0 + w).min(img.w);
    let y1 = (y0 + h).min(img.h);
    for t in 0..thickness {
        if y0 + t < y1 {
            for x in x0..x1 {
                img.set(x, y0 + t, color);
            }
        }
        if y1 > t && y1 - 1 - t >= y0 {
            let y = y1 - 1 - t;
            for x in x0..x1 {
                img.set(x, y, color);
            }
        }
        if x0 + t < x1 {
            for y in y0..y1 {
                img.set(x0 + t, y, color);
            }
        }
        if x1 > t && x1 - 1 - t >= x0 {
            let x = x1 - 1 - t;
            for y in y0..y1 {
                img.set(x, y, color);
            }
        }
    }
}

fn draw_text(img: &mut RgbImg, x: usize, y: usize, text: &str, color: [f32; 3], scale: usize) {
    let sc = scale.max(1);
    let adv = 6 * sc;
    let mut cx = x;
    for ch in text.chars() {
        if cx >= img.w {
            break;
        }
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5usize {
                if (bits & (1 << (4 - col))) != 0 {
                    for sy in 0..sc {
                        let py = y + row * sc + sy;
                        if py >= img.h {
                            continue;
                        }
                        for sx in 0..sc {
                            let px = cx + col * sc + sx;
                            if px < img.w {
                                img.set(px, py, color);
                            }
                        }
                    }
                }
            }
        }
        cx += adv;
    }
}

/// Compact 5x7 uppercase ASCII bitmap font (each byte holds 5 bits in LSB..MSB as bits 4..0).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

// ================================================================================================
// Tests
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_cli_parse_all_subcommands() {
        let c = Cli::try_parse_from(["papel", "presets", "list", "--json"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Presets(PresetsArgs {
                action: PresetsAction::List { json: true }
            })
        ));

        let c = Cli::try_parse_from(["papel", "presets", "show", "newspaper-1961"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Presets(PresetsArgs {
                action: PresetsAction::Show { .. }
            })
        ));

        let c = Cli::try_parse_from([
            "papel",
            "sim-layers",
            "--layers-dir",
            "/tmp/layers",
            "--preset",
            "newspaper-1961",
            "--block",
            "--max-px",
            "1024",
            "--seed",
            "7",
            "--set",
            "press.dot_gain=0.2",
            "--quality",
            "90",
            "-o",
            "/tmp/out.jpg",
            "--json",
            "-",
        ])
        .unwrap();
        assert!(matches!(c.command, Commands::SimLayers(_)));

        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            "newspaper-1961",
            "--spec",
            "ad.yaml",
            "--preview",
            "--max-px",
            "800",
            "--no-realism",
            "-o",
            "/tmp/out.jpg",
        ])
        .unwrap();
        assert!(matches!(c.command, Commands::Render(_)));

        // Score with bare --json flag -> defaults to "-"
        let c = Cli::try_parse_from([
            "papel",
            "score",
            "--image",
            "a.jpg",
            "--preset",
            "newspaper-1961",
            "--json",
        ])
        .unwrap();
        match c.command {
            Commands::Score(s) => assert_eq!(s.json.as_deref(), Some("-")),
            _ => panic!("expected Score"),
        }

        // Score with no --json -> None
        let c = Cli::try_parse_from([
            "papel",
            "score",
            "--image",
            "a.jpg",
            "--preset",
            "newspaper-1961",
        ])
        .unwrap();
        match c.command {
            Commands::Score(s) => assert_eq!(s.json, None),
            _ => panic!("expected Score"),
        }

        // Sweep with 2 axes
        let c = Cli::try_parse_from([
            "papel",
            "sweep",
            "--preset",
            "newspaper-1961",
            "--artwork",
            "art.png",
            "--param",
            "press.dot_gain=0.05:0.25:3",
            "--param",
            "press.lpi=65,85,100",
            "--full",
            "-o",
            "/tmp/sheet.jpg",
        ])
        .unwrap();
        match c.command {
            Commands::Sweep(sw) => {
                assert_eq!(sw.param.len(), 2);
                assert!(sw.full);
            }
            _ => panic!("expected Sweep"),
        }
    }

    #[test]
    fn test_compute_layout_dpi() {
        let mut prm = PressParams::default();
        prm.page.dpi = 278.5;
        assert_eq!(compute_layout_dpi(&prm, None, &[]), None);
        assert_eq!(compute_layout_dpi(&prm, Some(300.0), &[]), Some(300.0));
        assert_eq!(
            compute_layout_dpi(&prm, None, &["dpi=278.5".to_string()]),
            Some(278.5)
        );
        prm.meta = json!({ "refstats": ["refstats/a.json"] });
        assert_eq!(compute_layout_dpi(&prm, None, &[]), Some(278.5));
        prm.meta = json!({ "fitted": true, "refstats": ["refstats/a.json"] });
        assert_eq!(compute_layout_dpi(&prm, None, &[]), Some(278.5));
        prm.meta = json!({ "fitted": false, "refstats": ["refstats/a.json"] });
        assert_eq!(compute_layout_dpi(&prm, None, &[]), None);
    }

    #[test]
    fn test_validate_seed() {
        assert_eq!(validate_seed(0).unwrap(), 0);
        assert_eq!(validate_seed(42).unwrap(), 42);
        let err = validate_seed(-5).unwrap_err().to_string();
        assert!(err.contains("--seed must be non-negative"), "got: {err}");
    }

    #[test]
    fn test_build_stage_timings_json() {
        let mut timings = HashMap::new();
        timings.insert("paper".to_string(), 12.345);
        timings.insert("ink".to_string(), 7.655);
        let info = RenderInfo {
            size_px: (100, 100),
            scale: 1.0,
            dpi: 300.0,
            timings_ms: timings,
            notes: Vec::new(),
        };
        let v = build_stage_timings_json(&info);
        assert_eq!(v["paper"], json!(12.35));
        assert_eq!(v["ink"], json!(7.66));
        assert_eq!(v["total"], json!(20.0));
    }

    #[test]
    fn test_stitch_contact_sheet() {
        let thumb = RgbImg::filled(40, 30, [0.5, 0.5, 0.5]);
        let mut ov = BTreeMap::new();
        ov.insert("press.dot_gain".to_string(), "0.15".to_string());
        let cells = vec![CellOutput {
            id: "c0".to_string(),
            row: 0,
            col: 0,
            overrides: ov,
            image_path: PathBuf::from("c0.png"),
            thumb,
            dpi: 150.0,
            render_ms: 10.0,
            realism_json: None,
            score: Some(0.82),
            partial: true,
        }];
        let axes = vec![("press.dot_gain".to_string(), vec!["0.15".to_string()])];
        let sheet = stitch_contact_sheet(&cells, 1, 1, &axes, "test-preset", 0, Some("c0"));
        assert!(sheet.w > 40 && sheet.h > 30);
    }

    #[test]
    fn test_cli_parse_runs_and_optional_output() {
        // render with -o omitted + managed run flags
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            "newspaper-1961",
            "--artwork",
            "art.png",
            "--runs-dir",
            "/tmp/runs",
            "--session",
            "s1",
            "--tag",
            "draft",
        ])
        .unwrap();
        match c.command {
            Commands::Render(r) => {
                assert!(r.output.is_none());
                assert_eq!(r.runs_dir, Some(PathBuf::from("/tmp/runs")));
                assert_eq!(r.session.as_deref(), Some("s1"));
                assert_eq!(r.tag.as_deref(), Some("draft"));
            }
            _ => panic!("expected Render"),
        }

        // render with --out visible alias
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            "newspaper-1961",
            "--artwork",
            "art.png",
            "--out",
            "/tmp/out.jpg",
        ])
        .unwrap();
        match c.command {
            Commands::Render(r) => assert_eq!(r.output, Some(PathBuf::from("/tmp/out.jpg"))),
            _ => panic!("expected Render"),
        }

        // sweep with -o omitted + --out alias
        let c = Cli::try_parse_from([
            "papel",
            "sweep",
            "--preset",
            "newspaper-1961",
            "--artwork",
            "art.png",
            "--param",
            "press.dot_gain=0.1,0.2",
            "--runs-dir",
            "/tmp/runs",
            "--session",
            "s2",
            "--tag",
            "sw",
        ])
        .unwrap();
        match c.command {
            Commands::Sweep(sw) => {
                assert!(sw.output.is_none());
                assert_eq!(sw.runs_dir, Some(PathBuf::from("/tmp/runs")));
                assert_eq!(sw.session.as_deref(), Some("s2"));
                assert_eq!(sw.tag.as_deref(), Some("sw"));
            }
            _ => panic!("expected Sweep"),
        }

        let c = Cli::try_parse_from([
            "papel",
            "sweep",
            "--preset",
            "newspaper-1961",
            "--artwork",
            "art.png",
            "--param",
            "press.dot_gain=0.1,0.2",
            "--out",
            "/tmp/sheet.jpg",
        ])
        .unwrap();
        match c.command {
            Commands::Sweep(sw) => assert_eq!(sw.output, Some(PathBuf::from("/tmp/sheet.jpg"))),
            _ => panic!("expected Sweep"),
        }

        // runs --runs-dir BEFORE subcommand
        let c = Cli::try_parse_from([
            "papel",
            "runs",
            "--runs-dir",
            "/tmp/r1",
            "list",
            "--limit",
            "5",
            "--preset",
            "newspaper-1961",
            "--session",
            "s1",
            "--tag",
            "t1",
            "--json",
        ])
        .unwrap();
        match c.command {
            Commands::Runs(ra) => {
                assert_eq!(ra.runs_dir, Some(PathBuf::from("/tmp/r1")));
                match ra.action {
                    RunsAction::List {
                        limit,
                        preset,
                        session,
                        tag,
                        json,
                    } => {
                        assert_eq!(limit, 5);
                        assert_eq!(preset.as_deref(), Some("newspaper-1961"));
                        assert_eq!(session.as_deref(), Some("s1"));
                        assert_eq!(tag.as_deref(), Some("t1"));
                        assert!(json);
                    }
                    _ => panic!("expected List"),
                }
            }
            _ => panic!("expected Runs"),
        }

        // runs --runs-dir AFTER subcommand (global flag)
        let c = Cli::try_parse_from([
            "papel",
            "runs",
            "latest",
            "--runs-dir",
            "/tmp/r2",
            "--session",
            "s1",
            "--json",
        ])
        .unwrap();
        match c.command {
            Commands::Runs(ra) => {
                assert_eq!(ra.runs_dir, Some(PathBuf::from("/tmp/r2")));
                assert!(matches!(ra.action, RunsAction::Latest { json: true, .. }));
            }
            _ => panic!("expected Runs"),
        }

        let c = Cli::try_parse_from(["papel", "runs", "show", "deadbeef", "--json"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Runs(RunsArgs {
                action: RunsAction::Show { json: true, .. },
                ..
            })
        ));

        let c = Cli::try_parse_from(["papel", "runs", "path", "--json"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Runs(RunsArgs {
                action: RunsAction::Path { json: true },
                ..
            })
        ));

        let c = Cli::try_parse_from([
            "papel",
            "runs",
            "clean",
            "--keep",
            "3",
            "--older-than-days",
            "7",
            "--session",
            "s1",
            "--dry-run",
            "--json",
        ])
        .unwrap();
        match c.command {
            Commands::Runs(RunsArgs {
                action:
                    RunsAction::Clean {
                        keep,
                        older_than_days,
                        session,
                        dry_run,
                        json,
                    },
                ..
            }) => {
                assert_eq!(keep, Some(3));
                assert_eq!(older_than_days, Some(7.0));
                assert_eq!(session.as_deref(), Some("s1"));
                assert!(dry_run);
                assert!(json);
            }
            _ => panic!("expected Runs Clean"),
        }
    }

    fn setup_tiny_test_fixtures(prefix: &str) -> (PathBuf, PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "papel-cli-test-{prefix}-{}",
            store::generate_run_id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let art_path = dir.join("tiny_art.png");
        let img = RgbImg::filled(32, 32, [0.85, 0.82, 0.78]);
        crate::img::save_rgb_image(&art_path, &img, 92).unwrap();

        let mut prm = PressParams {
            name: "tiny-test-preset".to_string(),
            ..Default::default()
        };
        prm.page.dpi = 72.0;
        let preset_path = dir.join("tiny-test-preset.yaml");
        std::fs::write(&preset_path, prm.to_yaml().unwrap()).unwrap();

        (dir, art_path, preset_path)
    }

    #[test]
    fn test_render_managed_vs_explicit_output_end_to_end() {
        let (tmp, art_path, preset_path) = setup_tiny_test_fixtures("render");
        let runs_dir = tmp.join("runs");

        // 1. Managed render (-o omitted)
        let cli = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            preset_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--preview",
            "--max-px",
            "32",
            "--no-realism",
            "--runs-dir",
            runs_dir.to_str().unwrap(),
            "--session",
            "agent-a",
            "--tag",
            "pass-1",
        ])
        .unwrap();
        dispatch(cli).unwrap();

        let records = store::read_index(&runs_dir).unwrap();
        assert_eq!(records.len(), 1);
        let r0 = &records[0];
        assert_eq!(r0.command, "render");
        assert_eq!(r0.preset, "tiny-test-preset");
        assert_eq!(r0.session.as_deref(), Some("agent-a"));
        assert_eq!(r0.tag.as_deref(), Some("pass-1"));
        assert!(Path::new(&r0.run_dir).is_dir());
        assert!(Path::new(&r0.image).is_file());
        assert!(r0.image.ends_with("render.jpg"));
        let json_path = r0.json.as_ref().expect("result.json path recorded");
        assert!(json_path.ends_with("result.json"));
        assert!(Path::new(json_path).is_file());

        // Inspect result.json sidecar fields
        let sidecar: Value =
            serde_json::from_str(&std::fs::read_to_string(json_path).unwrap()).unwrap();
        assert_eq!(sidecar["run_id"], json!(r0.run_id));
        assert_eq!(sidecar["run_dir"], json!(r0.run_dir));
        assert_eq!(sidecar["session"], json!("agent-a"));
        assert_eq!(sidecar["tag"], json!("pass-1"));
        assert_eq!(sidecar["created_at"], json!(r0.created_at));
        assert_eq!(sidecar["json"], json!(json_path));

        // 2. Managed render with --json - (stdout -> json field is None)
        let cli_stdout = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            preset_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--preview",
            "--max-px",
            "32",
            "--no-realism",
            "--runs-dir",
            runs_dir.to_str().unwrap(),
            "--json",
            "-",
        ])
        .unwrap();
        dispatch(cli_stdout).unwrap();

        let records2 = store::read_index(&runs_dir).unwrap();
        assert_eq!(records2.len(), 2);
        assert_eq!(records2[0].json, None);
        assert!(Path::new(&records2[0].image).is_file());

        // 3. Explicit -o preserves 100% backward-compatible behavior
        let explicit_img = tmp.join("explicit.jpg");
        let explicit_json = tmp.join("explicit.json");
        let cli_explicit = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            preset_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--preview",
            "--max-px",
            "32",
            "--no-realism",
            "-o",
            explicit_img.to_str().unwrap(),
        ])
        .unwrap();
        dispatch(cli_explicit).unwrap();

        assert!(explicit_img.is_file());
        assert!(explicit_json.is_file());
        let exp_doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&explicit_json).unwrap()).unwrap();
        assert!(exp_doc.get("run_id").is_none());
        assert!(exp_doc.get("run_dir").is_none());
        assert_eq!(
            store::read_index(&runs_dir).unwrap().len(),
            2,
            "explicit -o must not append to managed index"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_sweep_managed_end_to_end() {
        let (tmp, art_path, preset_path) = setup_tiny_test_fixtures("sweep");
        let runs_dir = tmp.join("runs");

        let cli = Cli::try_parse_from([
            "papel",
            "sweep",
            "--preset",
            preset_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--param",
            "press.dot_gain=0.05,0.15",
            "--max-px",
            "32",
            "--no-realism",
            "--runs-dir",
            runs_dir.to_str().unwrap(),
            "--session",
            "sweep-sess",
            "--tag",
            "grid-1",
        ])
        .unwrap();
        dispatch(cli).unwrap();

        let records = store::read_index(&runs_dir).unwrap();
        assert_eq!(records.len(), 1);
        let r = &records[0];
        assert_eq!(r.command, "sweep");
        assert!(r.image.ends_with("sheet.jpg"));
        assert!(Path::new(&r.image).is_file());
        let run_dir = Path::new(&r.run_dir);
        assert!(run_dir.join("cells").join("c0.png").is_file());
        assert!(run_dir.join("cells").join("c1.png").is_file());
        let json_path = r.json.as_ref().unwrap();
        assert!(json_path.ends_with("result.json"));
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(json_path).unwrap()).unwrap();
        assert_eq!(doc["run_id"], json!(r.run_id));
        assert_eq!(doc["run_dir"], json!(r.run_dir));
        assert_eq!(doc["session"], json!("sweep-sess"));
        assert_eq!(doc["tag"], json!("grid-1"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_runs_subcommands_end_to_end() {
        let tmp = std::env::temp_dir().join(format!(
            "papel-cli-runs-test-{}",
            store::generate_run_id()
        ));
        let runs_dir = tmp.join("runs");
        std::fs::create_dir_all(&runs_dir).unwrap();

        let mk_run = |id: &str, epoch_s: u64, session: Option<&str>, tag: Option<&str>| {
            let dir_name = format!(
                "{}_{}_news_ad",
                store::format_utc_filename(epoch_s),
                id
            );
            let run_dir = runs_dir.join(&dir_name);
            std::fs::create_dir_all(&run_dir).unwrap();
            let img = run_dir.join("render.jpg");
            let js = run_dir.join("result.json");
            std::fs::write(&img, b"img").unwrap();
            std::fs::write(&js, b"{}").unwrap();
            let rec = RunRecord {
                run_id: id.to_string(),
                created_at: store::format_utc_iso(epoch_s),
                created_epoch_s: epoch_s,
                command: "render".to_string(),
                preset: "newspaper-1961".to_string(),
                input: None,
                session: session.map(str::to_string),
                tag: tag.map(str::to_string),
                run_dir: run_dir.display().to_string(),
                image: img.display().to_string(),
                json: Some(js.display().to_string()),
                loupes: Vec::new(),
                realism_score: Some(0.81),
                duration_ms: 42.0,
            };
            store::append_index(&runs_dir, &rec).unwrap();
        };

        let now = store::now_epoch_s();
        mk_run("ab110001", now - 20 * 86_400, Some("s1"), Some("old"));
        mk_run("ab110002", now - 60, Some("s1"), Some("new"));
        mk_run("cd220003", now - 30 * 86_400, Some("s2"), Some("other"));

        let rd = runs_dir.to_str().unwrap();

        // runs path (plain + json)
        dispatch(Cli::try_parse_from(["papel", "runs", "path", "--runs-dir", rd]).unwrap())
            .unwrap();
        dispatch(
            Cli::try_parse_from(["papel", "runs", "path", "--runs-dir", rd, "--json"])
                .unwrap(),
        )
        .unwrap();

        // runs list (plain + json + filters)
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "list",
                "--runs-dir",
                rd,
                "--limit",
                "10",
                "--session",
                "s1",
            ])
            .unwrap(),
        )
        .unwrap();
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "--runs-dir",
                rd,
                "list",
                "--json",
            ])
            .unwrap(),
        )
        .unwrap();

        // runs latest (hit + miss)
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "latest",
                "--runs-dir",
                rd,
                "--session",
                "s1",
                "--json",
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "latest",
                "--runs-dir",
                rd,
                "--session",
                "no-such-session",
            ])
            .unwrap()
        )
        .is_err());

        // runs show (exact, unique prefix, ambiguous prefix, missing)
        dispatch(
            Cli::try_parse_from(["papel", "runs", "show", "ab110002", "--runs-dir", rd])
                .unwrap(),
        )
        .unwrap();
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "show",
                "CD22",
                "--runs-dir",
                rd,
                "--json",
            ])
            .unwrap(),
        )
        .unwrap();
        let ambig_err = dispatch(
            Cli::try_parse_from(["papel", "runs", "show", "ab11", "--runs-dir", rd])
                .unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(ambig_err.contains("ambiguous"), "got: {ambig_err}");
        let miss_err = dispatch(
            Cli::try_parse_from(["papel", "runs", "show", "ffff", "--runs-dir", rd])
                .unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(miss_err.contains("no run found"), "got: {miss_err}");

        // runs clean without --keep or --older-than-days must error
        assert!(dispatch(
            Cli::try_parse_from(["papel", "runs", "clean", "--runs-dir", rd]).unwrap()
        )
        .is_err());

        // runs clean --dry-run does not delete
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "clean",
                "--runs-dir",
                rd,
                "--keep",
                "1",
                "--session",
                "s1",
                "--dry-run",
                "--json",
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(store::read_index(&runs_dir).unwrap().len(), 3);

        // runs clean --keep 1 --session s1 deletes ab110001 only
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "clean",
                "--runs-dir",
                rd,
                "--keep",
                "1",
                "--session",
                "s1",
            ])
            .unwrap(),
        )
        .unwrap();
        let remaining = store::read_index(&runs_dir).unwrap();
        assert_eq!(remaining.len(), 2);
        assert!(remaining.iter().all(|r| r.run_id != "ab110001"));
        assert!(remaining.iter().any(|r| r.run_id == "cd220003"));

        // runs clean --older-than-days 10 removes cd220003
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "clean",
                "--runs-dir",
                rd,
                "--older-than-days",
                "10",
            ])
            .unwrap(),
        )
        .unwrap();
        let final_recs = store::read_index(&runs_dir).unwrap();
        assert_eq!(final_recs.len(), 1);
        assert_eq!(final_recs[0].run_id, "ab110002");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_abs_path_string_and_json_tilde_expansion() {
        // Redundant `.` components are stripped cleanly.
        let abs = abs_path_string(Path::new("./foo/./bar.jpg"));
        assert!(
            !abs.contains("/./") && !abs.contains("\\.\\"),
            "unexpected `.` component in '{abs}'"
        );
        assert!(abs.ends_with("foo/bar.jpg") || abs.ends_with("foo\\bar.jpg"));

        // Explicit --json ~/... expands tilde using home dir.
        let expanded = resolve_sidecar_json_path_with_home(
            Some("~/reports/out.json"),
            Path::new("/default/result.json"),
            Some("/home/alice"),
        );
        assert_eq!(expanded, Some(PathBuf::from("/home/alice/reports/out.json")));
        assert_eq!(
            resolve_sidecar_json_path_with_home(
                Some("-"),
                Path::new("/default/result.json"),
                Some("/home/alice"),
            ),
            None
        );
    }

    #[test]
    fn test_sweep_invalid_param_does_not_orphan_bundle_dir() {
        let (tmp, art_path, preset_path) = setup_tiny_test_fixtures("sweep-bad-param");
        let runs_dir = tmp.join("runs");

        let cli = Cli::try_parse_from([
            "papel",
            "sweep",
            "--preset",
            preset_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--param",
            "press.nonexistent_field=0.1,0.2",
            "--max-px",
            "32",
            "--no-realism",
            "--runs-dir",
            runs_dir.to_str().unwrap(),
        ])
        .unwrap();

        assert!(dispatch(cli).is_err(), "invalid --param must fail");
        assert!(
            !runs_dir.exists()
                || std::fs::read_dir(&runs_dir)
                    .unwrap()
                    .next()
                    .is_none(),
            "failed sweep must not orphan any unindexed bundle directory"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_runs_filter_trimming_and_show_loupe_refresh() {
        let tmp = std::env::temp_dir().join(format!(
            "papel-cli-runs-trim-loupe-{}",
            store::generate_run_id()
        ));
        let runs_dir = tmp.join("runs");
        let bundle =
            store::allocate_run_bundle(&runs_dir, "render", "newspaper-1961", None, None).unwrap();
        std::fs::write(&bundle.image_path, b"img").unwrap();
        std::fs::write(&bundle.json_path, b"{}").unwrap();

        let rec = RunRecord {
            run_id: bundle.run_id.clone(),
            created_at: bundle.created_at.clone(),
            created_epoch_s: bundle.created_epoch_s,
            command: "render".to_string(),
            preset: "newspaper-1961".to_string(),
            input: None,
            session: Some("sess-trim".to_string()),
            tag: Some("tag-trim".to_string()),
            run_dir: bundle.run_dir.display().to_string(),
            image: bundle.image_path.display().to_string(),
            json: Some(bundle.json_path.display().to_string()),
            loupes: Vec::new(),
            realism_score: Some(0.9),
            duration_ms: 10.0,
        };
        store::append_index(&runs_dir, &rec).unwrap();

        let rd = runs_dir.to_str().unwrap();

        // Trimmed filters on list / latest / clean match the stored trimmed metadata.
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "latest",
                "--runs-dir",
                rd,
                "--preset",
                "  newspaper-1961  ",
                "--session",
                "  sess-trim  ",
                "--tag",
                "  tag-trim  ",
            ])
            .unwrap(),
        )
        .unwrap();
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "list",
                "--runs-dir",
                rd,
                "--session",
                "   ",
            ])
            .unwrap(),
        )
        .unwrap();

        // Add loupes to the bundle AFTER initial render / index append.
        let loupe_a = bundle.run_dir.join("loupe_01.jpg");
        let loupe_b = bundle.run_dir.join("loupe_02.jpg");
        std::fs::write(&loupe_a, b"l1").unwrap();
        std::fs::write(&loupe_b, b"l2").unwrap();

        let shown = resolve_run_for_show(&runs_dir, &bundle.run_id).unwrap();
        assert_eq!(shown.loupes.len(), 2);
        assert!(shown.loupes[0].ends_with("loupe_01.jpg"));
        assert!(shown.loupes[1].ends_with("loupe_02.jpg"));

        // Clean with whitespace-padded session trims cleanly.
        dispatch(
            Cli::try_parse_from([
                "papel",
                "runs",
                "clean",
                "--runs-dir",
                rd,
                "--keep",
                "0",
                "--session",
                "  sess-trim  ",
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(store::read_index(&runs_dir).unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_cli_parse_primitives_export_recipe_and_render_recipe_flags() {
        // primitives (text + json)
        let c = Cli::try_parse_from(["papel", "primitives"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Primitives(PrimitivesArgs { json: false })
        ));
        let c = Cli::try_parse_from(["papel", "primitives", "--json"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Primitives(PrimitivesArgs { json: true })
        ));

        // presets export-recipe (yaml + json)
        let c =
            Cli::try_parse_from(["papel", "presets", "export-recipe", "riso-pink-blue"])
                .unwrap();
        assert!(matches!(
            c.command,
            Commands::Presets(PresetsArgs {
                action: PresetsAction::ExportRecipe { json: false, .. }
            })
        ));
        let c = Cli::try_parse_from([
            "papel",
            "presets",
            "export-recipe",
            "riso-pink-blue",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            c.command,
            Commands::Presets(PresetsArgs {
                action: PresetsAction::ExportRecipe { json: true, .. }
            })
        ));

        // render --recipe with repeatable --append
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--recipe",
            "-",
            "--artwork",
            "art.png",
            "--append",
            r#"{"xerox_copy":{"generations":2}}"#,
            "--append",
            r#"{"scan":{"blur_um":10}}"#,
        ])
        .unwrap();
        match c.command {
            Commands::Render(r) => {
                assert!(r.preset.is_none());
                assert_eq!(r.recipe.as_deref(), Some("-"));
                assert_eq!(r.append.len(), 2);
            }
            _ => panic!("expected Render"),
        }

        // --preset and --recipe conflict
        assert!(Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            "riso-pink-blue",
            "--recipe",
            "foo.yaml",
            "--artwork",
            "art.png",
        ])
        .is_err());

        // Missing both --preset and --recipe errors clearly at runtime
        let (tmp, art_path, _) = setup_tiny_test_fixtures("missing-preset-recipe");
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--artwork",
            art_path.to_str().unwrap(),
        ])
        .unwrap();
        let err = dispatch(c).unwrap_err().to_string();
        assert!(
            err.contains("--preset") && err.contains("--recipe"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_primitives_json_and_text_contains_all_seven_stages() {
        let json_str = format_primitives_output(true).unwrap();
        let val: Value = serde_json::from_str(&json_str).expect("valid primitives JSON");
        let groups = val["groups"].as_array().expect("groups array");
        let stages: Vec<&str> = groups
            .iter()
            .filter_map(|g| g["stage"].as_str())
            .collect();
        for expected in [
            "substrate",
            "separate",
            "screen",
            "transfer",
            "deposit",
            "sheet_fx",
            "flatten",
        ] {
            assert!(
                stages.contains(&expected),
                "primitives --json missing stage {expected:?}; got {stages:?}"
            );
        }
        assert_eq!(stages.len(), 7);

        let text = format_primitives_output(false).unwrap();
        assert!(text.contains("[SUBSTRATE]"));
        assert!(text.contains("[FLATTEN]"));

        // Dispatch both modes cleanly
        dispatch(Cli::try_parse_from(["papel", "primitives", "--json"]).unwrap()).unwrap();
        dispatch(Cli::try_parse_from(["papel", "primitives"]).unwrap()).unwrap();
    }

    #[test]
    fn test_presets_export_recipe_riso_pink_blue() {
        let yaml_str = format_export_recipe_output("riso-pink-blue", false).unwrap();
        let recipe =
            crate::pipeline::load_recipe_from_str(&yaml_str).expect("exported YAML parses as Recipe");
        assert_eq!(recipe.name, "riso-pink-blue");
        assert!(
            recipe.steps.len() >= 5,
            "expected multi-step riso recipe, got {}",
            recipe.steps.len()
        );

        let json_str = format_export_recipe_output("riso-pink-blue", true).unwrap();
        let recipe_from_json =
            crate::pipeline::load_recipe_from_str(&json_str).expect("exported JSON parses as Recipe");
        assert_eq!(recipe_from_json.name, "riso-pink-blue");
        assert_eq!(recipe_from_json.steps.len(), recipe.steps.len());

        // Dispatch CLI subcommand
        dispatch(
            Cli::try_parse_from(["papel", "presets", "export-recipe", "riso-pink-blue"])
                .unwrap(),
        )
        .unwrap();
        dispatch(
            Cli::try_parse_from([
                "papel",
                "presets",
                "export-recipe",
                "riso-pink-blue",
                "--json",
            ])
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn test_render_recipe_file_stdin_and_preset_append() {
        let (tmp, art_path, preset_path) = setup_tiny_test_fixtures("recipe-append");
        let runs_dir = tmp.join("runs");

        // Write a small colorful test artwork
        let mut color_img = RgbImg::filled(48, 48, [0.96, 0.95, 0.92]);
        for y in 6..42 {
            for x in 6..42 {
                let col = if x < 20 {
                    [0.92, 0.18, 0.42]
                } else if x < 34 {
                    [0.05, 0.50, 0.62]
                } else {
                    [0.08, 0.08, 0.10]
                };
                color_img.set(x, y, col);
            }
        }
        crate::img::save_rgb_image(&art_path, &color_img, 92).unwrap();

        let recipe_yaml = r#"
name: test-mini-hybrid
description: Minimal hybrid recipe for CLI test
dpi: 100.0
seed: 12
steps:
  - substrate:
      color: [0.95, 0.93, 0.88]
      grain: 0.02
  - separate:
      mode: luminance
      name: ink
      color: [0.15, 0.12, 0.45]
  - deposit:
      mode: translucent
"#;
        let recipe_path = tmp.join("mini-hybrid.yaml");
        std::fs::write(&recipe_path, recipe_yaml).unwrap();

        // 1. render --recipe <file> with --set, --seed, --append, managed runs store
        let cli_file = Cli::try_parse_from([
            "papel",
            "render",
            "--recipe",
            recipe_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--set",
            "steps.0.substrate.grain=0.04",
            "--seed",
            "99",
            "--append",
            r#"{"scan":{"blur_um":10}}"#,
            "--runs-dir",
            runs_dir.to_str().unwrap(),
            "--session",
            "recipe-sess",
            "--tag",
            "v1",
        ])
        .unwrap();
        dispatch(cli_file).unwrap();

        let recs = store::read_index(&runs_dir).unwrap();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].preset, "test-mini-hybrid");
        assert!(Path::new(&recs[0].image).is_file());
        let sidecar: Value = serde_json::from_str(
            &std::fs::read_to_string(recs[0].json.as_ref().unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(sidecar["preset"], json!("test-mini-hybrid"));
        assert_eq!(sidecar["seed"], json!(99));
        assert!(sidecar["realism"].is_null());
        assert_eq!(
            sidecar["recipe_path"],
            json!(abs_path_string(&recipe_path))
        );
        assert_eq!(sidecar["appended_steps"].as_array().unwrap().len(), 1);
        let stored_recipe: crate::pipeline::Recipe =
            serde_json::from_value(sidecar["recipe"].clone()).unwrap();
        assert_eq!(stored_recipe.seed, 99);
        assert_eq!(stored_recipe.steps.len(), 4);

        // 2. render --recipe - (via stdin helper)
        let out_stdin = tmp.join("stdin_out.jpg");
        let out_stdin_json = tmp.join("stdin_out.json");
        let cli_stdin = Cli::try_parse_from([
            "papel",
            "render",
            "--recipe",
            "-",
            "--artwork",
            art_path.to_str().unwrap(),
            "--dpi",
            "90",
            "-o",
            out_stdin.to_str().unwrap(),
        ])
        .unwrap();
        match cli_stdin.command {
            Commands::Render(r) => {
                cmd_render_with_stdin(r, recipe_yaml.as_bytes()).unwrap();
            }
            _ => panic!("expected Render"),
        }
        assert!(out_stdin.is_file());
        assert!(out_stdin_json.is_file());
        let stdin_doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&out_stdin_json).unwrap()).unwrap();
        assert_eq!(stdin_doc["preset"], json!("test-mini-hybrid"));
        assert!(stdin_doc["recipe_path"].is_null());
        assert!(stdin_doc.get("appended_steps").is_none());
        assert_eq!(stdin_doc["page"]["dpi"], json!(90.0));

        // 3. render --preset ... --append '{"xerox_copy":{"generations":2}}' (without --no-realism: realism skipped automatically)
        let out_append = tmp.join("preset_append.jpg");
        let out_append_json = tmp.join("preset_append.json");
        let cli_append = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            "newspaper-1961",
            "--artwork",
            art_path.to_str().unwrap(),
            "--preview",
            "--max-px",
            "48",
            "--append",
            r#"{"xerox_copy":{"generations":2}}"#,
            "-o",
            out_append.to_str().unwrap(),
        ])
        .unwrap();
        dispatch(cli_append).unwrap();
        assert!(out_append.is_file());
        assert!(out_append_json.is_file());
        let app_doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&out_append_json).unwrap()).unwrap();
        assert_eq!(app_doc["preset"], json!("newspaper-1961"));
        assert!(
            app_doc["realism"].is_null(),
            "--preset with --append must skip automatic realism scoring"
        );
        assert_eq!(app_doc["appended_steps"].as_array().unwrap().len(), 1);
        assert!(app_doc.get("recipe_path").is_none());
        let eq_recipe: crate::pipeline::Recipe =
            serde_json::from_value(app_doc["recipe"].clone()).unwrap();
        assert!(matches!(
            eq_recipe.steps.last(),
            Some(crate::pipeline::PipelineStep::SheetFx(fx))
                if fx.xerox_copy.as_ref().is_some_and(|x| x.generations == 2)
        ));

        // 4. Normal --preset without --append keeps result.json unchanged (no recipe/appended_steps keys)
        let out_plain = tmp.join("preset_plain.jpg");
        let out_plain_json = tmp.join("preset_plain.json");
        let cli_plain = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            preset_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--no-realism",
            "-o",
            out_plain.to_str().unwrap(),
        ])
        .unwrap();
        dispatch(cli_plain).unwrap();
        let plain_doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&out_plain_json).unwrap()).unwrap();
        assert!(plain_doc.get("recipe").is_none());
        assert!(plain_doc.get("recipe_path").is_none());
        assert!(plain_doc.get("appended_steps").is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_all_showcase_recipes_load_and_render_cleanly() {
        let recipes_dir = crate::model::presets_dir().join("recipes");
        let expected = [
            "riso-then-xerox",
            "cmyk-letterpress-deboss",
            "mixed-screen-riso",
        ];

        let tmp = std::env::temp_dir().join(format!(
            "papel-showcase-recipes-test-{}",
            store::generate_run_id()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        // Build a small colorful poster-like test artwork (96x128)
        let art_path = tmp.join("poster.png");
        let mut poster = RgbImg::filled(96, 128, [0.97, 0.95, 0.90]);
        for y in 8..120 {
            for x in 8..88 {
                let col = if y < 44 && x < 48 {
                    [0.92, 0.20, 0.36]
                } else if y < 44 {
                    [0.06, 0.45, 0.62]
                } else if y < 86 && x < 48 {
                    [0.96, 0.80, 0.14]
                } else if y < 86 {
                    let g = 0.25 + 0.55 * ((x - 48) as f32 / 40.0);
                    [g, g, g]
                } else {
                    [0.06, 0.06, 0.08]
                };
                poster.set(x, y, col);
            }
        }
        crate::img::save_rgb_image(&art_path, &poster, 92).unwrap();

        for name in expected {
            let path = recipes_dir.join(format!("{name}.yaml"));
            assert!(
                path.is_file(),
                "expected showcase recipe at {}",
                path.display()
            );
            let recipe = crate::pipeline::load_recipe_from_path(&path)
                .unwrap_or_else(|e| panic!("failed to load recipe {name}: {e:#}"));
            assert_eq!(recipe.name, name);
            assert!(
                !recipe.steps.is_empty(),
                "showcase recipe {name} must have steps"
            );

            let out_img = tmp.join(format!("{name}.jpg"));
            let out_json = tmp.join(format!("{name}.json"));
            let cli = Cli::try_parse_from([
                "papel",
                "render",
                "--recipe",
                path.to_str().unwrap(),
                "--artwork",
                art_path.to_str().unwrap(),
                "--dpi",
                "120",
                "--seed",
                "7",
                "-o",
                out_img.to_str().unwrap(),
            ])
            .unwrap();
            dispatch(cli)
                .unwrap_or_else(|e| panic!("failed to render showcase recipe {name}: {e:#}"));

            assert!(out_img.is_file(), "missing rendered output for {name}");
            assert!(out_json.is_file(), "missing sidecar JSON for {name}");
            let doc: Value =
                serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
            assert_eq!(doc["preset"], json!(name));
            assert_eq!(doc["seed"], json!(7));
            assert!(doc["realism"].is_null());
            assert_eq!(doc["recipe_path"], json!(abs_path_string(&path)));
            assert!(doc["recipe"]["steps"].as_array().is_some_and(|s| !s.is_empty()));
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_cli_parse_fonts_subcommands() {
        let c = Cli::try_parse_from(["papel", "fonts", "list"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Fonts(FontsArgs {
                action: FontsAction::List { json: false }
            })
        ));

        let c = Cli::try_parse_from(["papel", "fonts", "list", "--json"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Fonts(FontsArgs {
                action: FontsAction::List { json: true }
            })
        ));

        let c = Cli::try_parse_from(["papel", "fonts", "check", "--json"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Fonts(FontsArgs {
                action: FontsAction::Check { json: true }
            })
        ));

        let c = Cli::try_parse_from(["papel", "fonts", "fetch", "--force", "--json"]).unwrap();
        assert!(matches!(
            c.command,
            Commands::Fonts(FontsArgs {
                action: FontsAction::Fetch {
                    force: true,
                    json: true
                }
            })
        ));

        let c = Cli::try_parse_from(["papel", "fonts", "export", "/tmp/my-fonts"]).unwrap();
        match c.command {
            Commands::Fonts(FontsArgs {
                action: FontsAction::Export { dir },
            }) => assert_eq!(dir, PathBuf::from("/tmp/my-fonts")),
            _ => panic!("expected Fonts Export"),
        }
    }

    #[test]
    fn test_render_fitted_spot_plate_press_end_to_end() {
        let tmp = std::env::temp_dir().join(format!(
            "papel-spot-press-e2e-{}",
            store::generate_run_id()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        // Build a 96x120 poster PNG with white background, black text block, and red graphic block.
        let art_path = tmp.join("poster.png");
        let (w, h) = (96usize, 120usize);
        let mut poster = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);
        for y in 12..52 {
            for x in 12..84 {
                poster.set(x, y, [0.0, 0.0, 0.0]);
            }
        }
        for y in 64..104 {
            for x in 12..84 {
                poster.set(x, y, [216.0 / 255.0, 40.0 / 255.0, 30.0 / 255.0]);
            }
        }
        crate::img::save_rgb_image(&art_path, &poster, 95).unwrap();

        let out_jpg = tmp.join("out.jpg");
        let out_json = tmp.join("out.json");
        let cli = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            "literary-weekly-1960-bw",
            "--artwork",
            art_path.to_str().unwrap(),
            "--inks",
            r##"{"K":"#000000","R":"#d8281e"}"##,
            "--paper",
            "#e8dcbd",
            "--kd",
            "1.6",
            "--seed",
            "7",
            "--no-realism",
            "-o",
            out_jpg.to_str().unwrap(),
            "--json",
            out_json.to_str().unwrap(),
        ])
        .unwrap();
        match cli.command {
            Commands::Render(r) => cmd_render_with_stdin(r, &[][..]).unwrap(),
            _ => panic!("expected Render"),
        }

        assert!(out_jpg.is_file(), "rendered output image missing");
        assert!(out_json.is_file(), "sidecar JSON missing");
        let rendered = crate::img::load_rgb_image(&out_jpg).unwrap();
        assert_eq!((rendered.w, rendered.h), (w, h));

        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
        assert_eq!(doc["preset"], json!("literary-weekly-1960-bw"));
        assert_eq!(doc["seed"], json!(7));
        assert_eq!(doc["page"]["size_px"], json!([w, h]));
        assert_eq!(doc["page"]["image_px"], json!([w, h]));
        assert_eq!(doc["page"]["dpi"], json!(300.0));
        assert_eq!(doc["page"]["slot"], json!("spot"));
        assert!(doc["realism"].is_null());

        let cov = doc["ink_coverage"]
            .as_object()
            .expect("ink_coverage object missing");
        let k_cov = cov["K"].as_f64().expect("K coverage missing");
        let r_cov = cov["R"].as_f64().expect("R coverage missing");
        assert!(k_cov > 0.2 && k_cov < 0.3, "unexpected K coverage: {k_cov}");
        assert!(r_cov > 0.2 && r_cov < 0.3, "unexpected R coverage: {r_cov}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_render_spot_plate_flags_validation_and_paper_standalone() {
        let (tmp, art_path, preset_path) = setup_tiny_test_fixtures("spot-flags-validation");
        let recipe_path = tmp.join("mini.yaml");
        std::fs::write(
            &recipe_path,
            "name: mini\ndpi: 100\nsteps:\n  - substrate: {}\n",
        )
        .unwrap();

        // 1. --inks without --artwork
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            "literary-weekly-1960-bw",
            "--inks",
            "K=#000,R=#d8281e",
        ])
        .unwrap();
        let err = dispatch(c).unwrap_err().to_string();
        assert!(
            err.contains("--inks requires --artwork"),
            "unexpected err: {err}"
        );

        // 2. --inks with --recipe
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--recipe",
            recipe_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--inks",
            "K=#000,R=#d8281e",
        ])
        .unwrap();
        let err = dispatch(c).unwrap_err().to_string();
        assert!(
            err.contains("--inks is for fitted publication --preset renders"),
            "unexpected err: {err}"
        );

        // 3. --inks with custom process preset (riso-pink-blue)
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            "riso-pink-blue",
            "--artwork",
            art_path.to_str().unwrap(),
            "--inks",
            "K=#000,R=#d8281e",
            "--no-realism",
        ])
        .unwrap();
        let err = dispatch(c).unwrap_err().to_string();
        assert!(
            err.contains("--inks is for fitted publication presets") && err.contains("riso"),
            "unexpected err: {err}"
        );

        // 4. --paper and --kd rejected with --recipe
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--recipe",
            recipe_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--paper",
            "#e8dcbd",
        ])
        .unwrap();
        let err = dispatch(c).unwrap_err().to_string();
        assert!(err.contains("--paper is for --preset"), "unexpected err: {err}");

        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--recipe",
            recipe_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--kd",
            "1.4",
        ])
        .unwrap();
        let err = dispatch(c).unwrap_err().to_string();
        assert!(err.contains("--kd is for --preset"), "unexpected err: {err}");

        // 5. --kd <= 0 rejected
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            preset_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--kd",
            "0",
        ])
        .unwrap();
        let err = dispatch(c).unwrap_err().to_string();
        assert!(err.contains("--kd"), "unexpected err: {err}");

        // 6. --paper without --inks works on --preset
        let out_paper = tmp.join("paper_only.jpg");
        let out_paper_json = tmp.join("paper_only.json");
        let c = Cli::try_parse_from([
            "papel",
            "render",
            "--preset",
            preset_path.to_str().unwrap(),
            "--artwork",
            art_path.to_str().unwrap(),
            "--paper",
            "#e8dcbd",
            "--kd",
            "1.25",
            "--no-realism",
            "-o",
            out_paper.to_str().unwrap(),
            "--json",
            out_paper_json.to_str().unwrap(),
        ])
        .unwrap();
        dispatch(c).unwrap();
        assert!(out_paper.is_file());
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&out_paper_json).unwrap()).unwrap();
        assert!(
            doc.get("ink_coverage").is_none(),
            "non-spot render should not include ink_coverage"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
