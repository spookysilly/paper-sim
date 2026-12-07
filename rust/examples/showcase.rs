//! Pure-Rust Swiss calibration poster generator and print-process / composable-primitives showcase.
//!
//! Zero-Python Cargo example powered directly by the `papel` library,
//! `tiny_skia`, and `ttf_parser`.
//!
//! Usage:
//!   cargo run --release --manifest-path rust/Cargo.toml --example showcase
//!   cargo run --release --manifest-path rust/Cargo.toml --example showcase -- --only poster --regenerate-poster
//!   cargo run --release --manifest-path rust/Cargo.toml --example showcase -- --only processes
//!   cargo run --release --manifest-path rust/Cargo.toml --example showcase -- --only primitives --skip-studio

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, ValueEnum};
use image::{ImageBuffer, Rgb};
use serde_json::{json, Map, Value};
use tiny_skia::{
    BlendMode, Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Rect, Stroke,
    Transform,
};
use ttf_parser::{Face, GlyphId, OutlineBuilder, Tag};

use papel::img::{load_rgb_image, save_rgb_image, RgbImg};
use papel::model::{load_preset, PressParams, RenderInfo};
use papel::pipeline::{load_recipe_from_path, render_recipe, Recipe};
use papel::simulate;
use papel::spec::{load_spec, load_type_preset, Spec};
use papel::store::{self, RunRecord};
use papel::typeset::{generate_artwork, generate_direct_artwork, GeneratedPage};

const TOOL_NAME: &str = "papel";
const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");

const POSTER_W: usize = 1200;
const POSTER_H: usize = 1600;
const POSTER_DPI: u32 = 300;
const DEFAULT_QUALITY: u8 = 92;
const LOUPE_QUALITY: u8 = 95;

// Normalized focal center for the 320x320 100% loupe crop:
// lands right at the intersection of overlapping CMY/Riso color blocks,
// bold crisp black typography + registration crosshair, and the continuous-tone 3D sphere.
const LOUPE_SIZE: usize = 320;
const LOUPE_CENTER_NORM: (f64, f64) = (760.0 / POSTER_W as f64, 595.0 / POSTER_H as f64);

const PROCESS_PRESETS: &[&str] = &[
    "cmyk-comic-1964",
    "cmyk-offset-vintage",
    "riso-pink-blue",
    "riso-3c-zine",
    "xerox-zine-1982",
    "letterpress-broadside",
    "screenprint-poster",
    "mimeograph-ditto-1968",
    "thermal-receipt",
];

const SPEC_ONE_THING_PRESETS: &[&str] = &[
    "letterpress-broadside",
    "xerox-zine-1982",
    "mimeograph-ditto-1968",
    "riso-pink-blue",
];

const SPEC_LOST_CAT_PRESETS: &[&str] = &["xerox-zine-1982", "mimeograph-ditto-1968"];

const HYBRID_RECIPES: &[(&str, &str)] = &[
    ("riso-then-xerox", "presets/recipes/riso-then-xerox.yaml"),
    (
        "cmyk-letterpress-deboss",
        "presets/recipes/cmyk-letterpress-deboss.yaml",
    ),
    (
        "mixed-screen-riso",
        "presets/recipes/mixed-screen-riso.yaml",
    ),
    (
        "silkscreen-thermal-kraft",
        "presets/recipes/silkscreen-thermal-kraft.yaml",
    ),
    ("ditto-zine-xerox", "presets/recipes/ditto-zine-xerox.yaml"),
];

const DEFAULT_STUDIO_BIN: &str = "studio/target/release/papel-studio";
const STUDIO_ACTIVE_PRESET: &str = "riso-pink-blue";
const STUDIO_ACTIVE_TAG: &str = "riso";
const STUDIO_STACK_ARGS: &[&str] = &["deboss:0.85", "roller:0.55"];
const STUDIO_WIDTH: u32 = 1360;
const STUDIO_HEIGHT: u32 = 860;
const STUDIO_SCALE: u32 = 2;
const STUDIO_THEME: &str = "dark";

// Palette matching the Swiss modernist calibration master
const INK_BLACK: [u8; 3] = [14, 14, 16];
const DEEP_NAVY: [u8; 3] = [20, 28, 48];
const OPAQUE_CREAM: [u8; 3] = [246, 224, 152];
const VERMILION: [u8; 3] = [218, 48, 32];
const CORAL_RED: [u8; 3] = [238, 56, 86];
const CYAN_TEAL: [u8; 3] = [24, 174, 204];
const SUNFLOWER: [u8; 3] = [254, 212, 28];
const WHITE: [u8; 3] = [255, 255, 255];

// ============================================================================
// CLI
// ============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum OnlyMode {
    All,
    Poster,
    Processes,
    Primitives,
}

#[derive(Parser, Debug)]
#[command(
    name = "showcase",
    about = "Generate Swiss calibration poster and render print-process & composable-primitive showcases"
)]
struct Cli {
    /// Which section(s) to run
    #[arg(long, value_enum, default_value_t = OnlyMode::All)]
    only: OnlyMode,

    /// Regenerate benchmarks/out/showcase/source_poster.png even if it already exists
    #[arg(long, default_value_t = false)]
    regenerate_poster: bool,

    /// Skip seeding scratch runs and capturing the headless Rune Studio screenshot
    #[arg(long, default_value_t = false)]
    skip_studio: bool,

    /// Path to papel-studio binary (relative to repo root unless absolute)
    #[arg(long, default_value = DEFAULT_STUDIO_BIN)]
    studio_bin: PathBuf,

    /// Deterministic render seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

// ============================================================================
// Repo & Path Utilities
// ============================================================================

fn resolve_repo_root() -> Result<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(parent) = manifest_dir.parent() {
        if parent.join("presets").is_dir() {
            return Ok(parent
                .canonicalize()
                .unwrap_or_else(|_| parent.to_path_buf()));
        }
    }
    let cwd = std::env::current_dir().context("reading current working directory")?;
    for anc in cwd.ancestors() {
        if anc.join("presets").is_dir() {
            return Ok(anc.canonicalize().unwrap_or_else(|_| anc.to_path_buf()));
        }
    }
    Ok(cwd)
}

fn rel_str(repo_root: &Path, path: &Path) -> String {
    let resolved = path
        .canonicalize()
        .unwrap_or_else(|_| store::absolutize_path(path));
    if let Ok(rel) = resolved.strip_prefix(repo_root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    if let Ok(rel) = path.strip_prefix(repo_root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    path.to_string_lossy().replace('\\', "/")
}

fn abs_str(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| store::absolutize_path(path))
        .display()
        .to_string()
}

fn round_dp(v: f64, dp: i32) -> f64 {
    let f = 10_f64.powi(dp);
    (v * f).round() / f
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating directory '{}'", parent.display()))?;
        }
    }
    Ok(())
}

// ============================================================================
// Pure-Rust Dynamic Font Loader (`ttf_parser` + variable font axes)
// ============================================================================

#[derive(Clone)]
struct LoadedFont {
    bytes: Arc<Vec<u8>>,
    face_index: u32,
    weight: Option<f32>,
    width: Option<f32>,
    ascender_ratio: f32,
    cap_height_ratio: f32,
}

impl LoadedFont {
    fn from_file(
        path: &Path,
        face_index: u32,
        weight: Option<f32>,
        width: Option<f32>,
    ) -> Option<Self> {
        if !path.is_file() {
            return None;
        }
        let bytes = fs::read(path).ok()?;
        let mut face = Face::parse(&bytes, face_index).ok()?;
        apply_variations(&mut face, weight, width);
        let upem = face.units_per_em().max(1) as f32;
        let ascender_ratio = (face.ascender() as f32 / upem).clamp(0.65, 1.05);
        let cap_height_ratio = face
            .capital_height()
            .map(|c| c as f32 / upem)
            .filter(|&v| v > 0.35 && v < 1.05)
            .unwrap_or(0.72);
        Some(Self {
            bytes: Arc::new(bytes),
            face_index,
            weight,
            width,
            ascender_ratio,
            cap_height_ratio,
        })
    }

    fn face(&self) -> Option<Face<'_>> {
        let mut face = Face::parse(&self.bytes, self.face_index).ok()?;
        apply_variations(&mut face, self.weight, self.width);
        Some(face)
    }
}

fn apply_variations(face: &mut Face<'_>, weight: Option<f32>, width: Option<f32>) {
    if !face.is_variable() {
        return;
    }
    if let Some(w) = weight {
        let _ = face.set_variation(Tag::from_bytes(b"wght"), w.clamp(100.0, 900.0));
    }
    if let Some(wd) = width {
        let _ = face.set_variation(Tag::from_bytes(b"wdth"), wd.clamp(50.0, 200.0));
    }
}

fn fonts_cache_dirs(repo_root: &Path) -> Vec<PathBuf> {
    let mut dirs = papel::fonts::read_cache_dirs();
    dirs.push(repo_root.join("fonts"));
    dirs
}

struct FontCandidate {
    path: PathBuf,
    face_index: u32,
    weight: Option<f32>,
    width: Option<f32>,
}

fn load_first_available(candidates: &[FontCandidate]) -> Option<LoadedFont> {
    for c in candidates {
        if let Some(f) = LoadedFont::from_file(&c.path, c.face_index, c.weight, c.width) {
            return Some(f);
        }
    }
    None
}

fn discover_any_font(repo_root: &Path) -> Option<LoadedFont> {
    let mut roots = fonts_cache_dirs(repo_root);
    roots.push(PathBuf::from("/System/Library/Fonts"));
    roots.push(PathBuf::from("/System/Library/Fonts/Supplemental"));
    roots.push(PathBuf::from("/usr/share/fonts"));

    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let mut stack = vec![root];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                if p.is_dir() {
                    stack.push(p);
                } else {
                    let ext = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if matches!(ext.as_str(), "ttf" | "otf" | "ttc") {
                        if let Some(f) = LoadedFont::from_file(&p, 0, None, None) {
                            return Some(f);
                        }
                    }
                }
            }
        }
    }
    None
}

struct FontPalette {
    display_bold: LoadedFont,
    condensed_bold: LoadedFont,
    mono_bold: LoadedFont,
    sans_regular: LoadedFont,
    fallback: LoadedFont,
}

impl FontPalette {
    fn load(repo_root: &Path) -> Result<Self> {
        let cache_dirs = fonts_cache_dirs(repo_root);

        let push_cached =
            |list: &mut Vec<FontCandidate>, rel: &str, w: Option<f32>, wd: Option<f32>| {
                for dir in &cache_dirs {
                    list.push(FontCandidate {
                        path: dir.join(rel),
                        face_index: 0,
                        weight: w,
                        width: wd,
                    });
                }
            };

        let push_repo_fonts = |list: &mut Vec<FontCandidate>| {
            let repo_fonts = repo_root.join("fonts");
            if let Ok(entries) = fs::read_dir(&repo_fonts) {
                let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
                files.sort();
                for fp in files {
                    let ext = fp
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if matches!(ext.as_str(), "ttf" | "otf" | "ttc") {
                        list.push(FontCandidate {
                            path: fp,
                            face_index: 0,
                            weight: None,
                            width: None,
                        });
                    }
                }
            }
        };

        // 1. Display Bold (grotesque / geometric Swiss sans)
        let mut display_cands = Vec::new();
        push_cached(
            &mut display_cands,
            "librefranklin/LibreFranklin[wght].ttf",
            Some(700.0),
            None,
        );
        push_cached(
            &mut display_cands,
            "archivo/Archivo[wdth,wght].ttf",
            Some(700.0),
            Some(100.0),
        );
        push_cached(
            &mut display_cands,
            "jost/Jost[wght].ttf",
            Some(700.0),
            None,
        );
        push_cached(
            &mut display_cands,
            "archivoblack/ArchivoBlack-Regular.ttf",
            None,
            None,
        );
        for (p, idx) in [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("/System/Library/Fonts/Helvetica.ttc", 1),
            ("/System/Library/Fonts/Avenir Next.ttc", 0),
            ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                0,
            ),
        ] {
            display_cands.push(FontCandidate {
                path: PathBuf::from(p),
                face_index: idx,
                weight: Some(700.0),
                width: None,
            });
        }
        push_repo_fonts(&mut display_cands);

        // 2. Condensed Bold (for TONAL / SPHERE)
        let mut cond_cands = Vec::new();
        push_cached(
            &mut cond_cands,
            "oswald/Oswald[wght].ttf",
            Some(600.0),
            None,
        );
        push_cached(
            &mut cond_cands,
            "archivonarrow/ArchivoNarrow[wght].ttf",
            Some(700.0),
            None,
        );
        push_cached(
            &mut cond_cands,
            "archivo/Archivo[wdth,wght].ttf",
            Some(700.0),
            Some(72.0),
        );
        for (p, idx) in [
            (
                "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
                0,
            ),
            (
                "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
                0,
            ),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            (
                "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
                0,
            ),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ] {
            cond_cands.push(FontCandidate {
                path: PathBuf::from(p),
                face_index: idx,
                weight: Some(700.0),
                width: None,
            });
        }
        push_repo_fonts(&mut cond_cands);

        // 3. Mono Bold (for micro telemetry, colophon, swatch labels)
        let mut mono_cands = Vec::new();
        push_cached(
            &mut mono_cands,
            "courierprime/CourierPrime-Bold.ttf",
            None,
            None,
        );
        push_cached(
            &mut mono_cands,
            "courierprime/CourierPrime-Regular.ttf",
            None,
            None,
        );
        for (p, idx) in [
            ("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 0),
            ("/System/Library/Fonts/Menlo.ttc", 1),
            ("/System/Library/Fonts/Courier.ttc", 1),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                0,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
                0,
            ),
        ] {
            mono_cands.push(FontCandidate {
                path: PathBuf::from(p),
                face_index: idx,
                weight: Some(700.0),
                width: None,
            });
        }
        push_repo_fonts(&mut mono_cands);

        // 4. Sans Regular (for body/specimen lines)
        let mut reg_cands = Vec::new();
        push_cached(
            &mut reg_cands,
            "librefranklin/LibreFranklin[wght].ttf",
            Some(400.0),
            None,
        );
        push_cached(
            &mut reg_cands,
            "archivo/Archivo[wdth,wght].ttf",
            Some(400.0),
            Some(100.0),
        );
        push_cached(&mut reg_cands, "jost/Jost[wght].ttf", Some(400.0), None);
        for (p, idx) in [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/System/Library/Fonts/Helvetica.ttc", 0),
            ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                0,
            ),
        ] {
            reg_cands.push(FontCandidate {
                path: PathBuf::from(p),
                face_index: idx,
                weight: Some(400.0),
                width: None,
            });
        }
        push_repo_fonts(&mut reg_cands);

        let any_fallback = load_first_available(&reg_cands)
            .or_else(|| load_first_available(&display_cands))
            .or_else(|| discover_any_font(repo_root))
            .ok_or_else(|| {
                anyhow!("could not locate any TrueType/OpenType font in cache, repo fonts/, or OS font directories")
            })?;

        let display_bold =
            load_first_available(&display_cands).unwrap_or_else(|| any_fallback.clone());
        let condensed_bold =
            load_first_available(&cond_cands).unwrap_or_else(|| display_bold.clone());
        let mono_bold =
            load_first_available(&mono_cands).unwrap_or_else(|| any_fallback.clone());
        let sans_regular =
            load_first_available(&reg_cands).unwrap_or_else(|| any_fallback.clone());

        Ok(Self {
            display_bold,
            condensed_bold,
            mono_bold,
            sans_regular,
            fallback: any_fallback,
        })
    }
}

// ============================================================================
// Vector Outliner & Tiny-Skia Drawing Helpers
// ============================================================================

struct GlyphOutliner<'a> {
    pb: &'a mut PathBuilder,
    scale: f32,
    ox: f32,
    oy: f32,
}

impl OutlineBuilder for GlyphOutliner<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.pb
            .move_to(self.ox + x * self.scale, self.oy - y * self.scale);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.pb
            .line_to(self.ox + x * self.scale, self.oy - y * self.scale);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.pb.quad_to(
            self.ox + x1 * self.scale,
            self.oy - y1 * self.scale,
            self.ox + x * self.scale,
            self.oy - y * self.scale,
        );
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.pb.cubic_to(
            self.ox + x1 * self.scale,
            self.oy - y1 * self.scale,
            self.ox + x2 * self.scale,
            self.oy - y2 * self.scale,
            self.ox + x * self.scale,
            self.oy - y * self.scale,
        );
    }

    fn close(&mut self) {
        self.pb.close();
    }
}

fn kern_advance(face: &Face<'_>, left: GlyphId, right: GlyphId) -> f32 {
    if let Some(kern) = face.tables().kern {
        for sub in kern.subtables {
            if sub.horizontal && !sub.variable {
                if let Some(k) = sub.glyphs_kerning(left, right) {
                    return k as f32;
                }
            }
        }
    }
    0.0
}

fn measure_text(
    font: &LoadedFont,
    fallback: &LoadedFont,
    text: &str,
    size_px: f32,
    letter_spacing_px: f32,
) -> f32 {
    let Some(face) = font.face() else {
        return 0.0;
    };
    let fb_face = fallback.face();
    let upem = face.units_per_em().max(1) as f32;
    let scale = size_px / upem;

    let mut width = 0.0_f32;
    let mut prev_gid: Option<GlyphId> = None;
    let mut first = true;

    for ch in text.chars() {
        if !first {
            width += letter_spacing_px;
        }
        first = false;

        if let Some(gid) = face.glyph_index(ch).filter(|g| g.0 != 0) {
            if let Some(prev) = prev_gid {
                width += kern_advance(&face, prev, gid) * scale;
            }
            width += face.glyph_hor_advance(gid).unwrap_or(0) as f32 * scale;
            prev_gid = Some(gid);
        } else if let Some(ref fb) = fb_face {
            let fb_scale = size_px / fb.units_per_em().max(1) as f32;
            if let Some(gid) = fb.glyph_index(ch) {
                width += fb.glyph_hor_advance(gid).unwrap_or(0) as f32 * fb_scale;
            }
            prev_gid = None;
        } else {
            prev_gid = None;
        }
    }
    width
}

fn paint_rgb(rgb: [u8; 3]) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color(Color::from_rgba8(rgb[0], rgb[1], rgb[2], 255));
    p.anti_alias = true;
    p.blend_mode = BlendMode::SourceOver;
    p
}

/// Draw text where `(x, top_y)` is the top-left of the ascender box (matching Pillow's `la` anchor).
#[allow(clippy::too_many_arguments)]
fn draw_text(
    pixmap: &mut Pixmap,
    font: &LoadedFont,
    fallback: &LoadedFont,
    text: &str,
    x: f32,
    top_y: f32,
    size_px: f32,
    letter_spacing_px: f32,
    color: [u8; 3],
) {
    let Some(face) = font.face() else {
        return;
    };
    let fb_face = fallback.face();
    let upem = face.units_per_em().max(1) as f32;
    let scale = size_px / upem;
    let baseline_y = top_y + font.ascender_ratio * size_px;

    let mut pb = PathBuilder::new();
    let mut pen_x = x;
    let mut prev_gid: Option<GlyphId> = None;

    for (idx, ch) in text.chars().enumerate() {
        if idx > 0 {
            pen_x += letter_spacing_px;
        }

        if let Some(gid) = face.glyph_index(ch).filter(|g| g.0 != 0) {
            if let Some(prev) = prev_gid {
                pen_x += kern_advance(&face, prev, gid) * scale;
            }
            let mut outliner = GlyphOutliner {
                pb: &mut pb,
                scale,
                ox: pen_x,
                oy: baseline_y,
            };
            face.outline_glyph(gid, &mut outliner);
            pen_x += face.glyph_hor_advance(gid).unwrap_or(0) as f32 * scale;
            prev_gid = Some(gid);
        } else if let Some(ref fb) = fb_face {
            let fb_scale = size_px / fb.units_per_em().max(1) as f32;
            if let Some(gid) = fb.glyph_index(ch) {
                let mut outliner = GlyphOutliner {
                    pb: &mut pb,
                    scale: fb_scale,
                    ox: pen_x,
                    oy: baseline_y,
                };
                fb.outline_glyph(gid, &mut outliner);
                pen_x += fb.glyph_hor_advance(gid).unwrap_or(0) as f32 * fb_scale;
            }
            prev_gid = None;
        } else {
            prev_gid = None;
        }
    }

    if let Some(path) = pb.finish() {
        let paint = paint_rgb(color);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

/// Draw text that shrinks gracefully if a fallback font would otherwise exceed `max_width`.
#[allow(clippy::too_many_arguments)]
fn draw_text_fitted(
    pixmap: &mut Pixmap,
    font: &LoadedFont,
    fallback: &LoadedFont,
    text: &str,
    x: f32,
    top_y: f32,
    size_px: f32,
    max_width: f32,
    color: [u8; 3],
) {
    let w = measure_text(font, fallback, text, size_px, 0.0);
    let eff_size = if w > max_width && w > 1.0 {
        size_px * (max_width / w)
    } else {
        size_px
    };
    let y_adj = top_y + (size_px - eff_size) * 0.35;
    draw_text(
        pixmap,
        font,
        fallback,
        text,
        x,
        y_adj,
        eff_size,
        0.0,
        color,
    );
}

fn fill_rect(pixmap: &mut Pixmap, x0: f32, y0: f32, x1: f32, y1: f32, color: [u8; 3]) {
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    if let Some(rect) = Rect::from_xywh(x0, y0, w, h) {
        let paint = paint_rgb(color);
        pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    }
}

fn stroke_rect(
    pixmap: &mut Pixmap,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [u8; 3],
    width: f32,
) {
    let inset = width * 0.5;
    let w = (x1 - x0) - width;
    let h = (y1 - y0) - width;
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    if let Some(rect) = Rect::from_xywh(x0 + inset, y0 + inset, w, h) {
        pb.push_rect(rect);
    }
    if let Some(path) = pb.finish() {
        let paint = paint_rgb(color);
        let stroke = Stroke {
            width,
            line_cap: LineCap::Square,
            line_join: LineJoin::Miter,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn draw_line(
    pixmap: &mut Pixmap,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [u8; 3],
    width: f32,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    if let Some(path) = pb.finish() {
        let paint = paint_rgb(color);
        let stroke = Stroke {
            width,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn fill_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, color: [u8; 3]) {
    if r <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.push_circle(cx, cy, r);
    if let Some(path) = pb.finish() {
        let paint = paint_rgb(color);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

fn stroke_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, color: [u8; 3], width: f32) {
    if r <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.push_circle(cx, cy, r);
    if let Some(path) = pb.finish() {
        let paint = paint_rgb(color);
        let stroke = Stroke {
            width,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn fill_polygon(pixmap: &mut Pixmap, pts: &[(f32, f32)], color: [u8; 3]) {
    if pts.len() < 3 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(pts[0].0, pts[0].1);
    for &(x, y) in &pts[1..] {
        pb.line_to(x, y);
    }
    pb.close();
    if let Some(path) = pb.finish() {
        let paint = paint_rgb(color);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

fn draw_registration_target(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    radius: f32,
    color: [u8; 3],
    width: f32,
) {
    for r in [radius, (radius * 0.62).floor(), (radius * 0.28).floor()] {
        stroke_circle(pixmap, cx, cy, r, color, width);
    }
    let ext = (radius * 1.24).floor();
    draw_line(pixmap, cx - ext, cy, cx + ext, cy, color, width);
    draw_line(pixmap, cx, cy - ext, cx, cy + ext, color, width);
    let r_dot = (radius / 11.0).floor().max(3.0);
    fill_circle(pixmap, cx, cy, r_dot, color);
}

fn draw_siemens_star(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    radius: f32,
    spokes: usize,
    color: [u8; 3],
) {
    let step = std::f32::consts::TAU / (spokes as f32 * 2.0);
    for i in 0..spokes {
        let a0 = (i as f32) * 2.0 * step;
        let a1 = a0 + step;
        let p1 = (cx + radius * a0.cos(), cy + radius * a0.sin());
        let p2 = (cx + radius * a1.cos(), cy + radius * a1.sin());
        fill_polygon(pixmap, &[(cx, cy), p1, p2], color);
    }
    stroke_circle(pixmap, cx, cy, radius, color, 3.0);
    let inner = (radius / 10.0).floor().max(6.0);
    fill_circle(pixmap, cx, cy, inner, WHITE);
    stroke_circle(pixmap, cx, cy, inner, color, 2.0);
}

// ============================================================================
// Pure-Rust Swiss Calibration Poster Generator (1200x1600)
// ============================================================================

fn multiply_blend_rect(
    canvas: &mut RgbImg,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    color_rgb: [u8; 3],
    strength: f32,
) {
    let col = [
        color_rgb[0] as f32 / 255.0,
        color_rgb[1] as f32 / 255.0,
        color_rgb[2] as f32 / 255.0,
    ];
    let x1c = x1.min(canvas.w);
    let y1c = y1.min(canvas.h);
    for y in y0..y1c {
        for x in x0..x1c {
            let px = canvas.get(x, y);
            let out = [
                (px[0] * (1.0 - strength * (1.0 - col[0]))).clamp(0.0, 1.0),
                (px[1] * (1.0 - strength * (1.0 - col[1]))).clamp(0.0, 1.0),
                (px[2] * (1.0 - strength * (1.0 - col[2]))).clamp(0.0, 1.0),
            ];
            canvas.set(x, y, out);
        }
    }
}

fn multiply_blend_circle(
    canvas: &mut RgbImg,
    cx: f32,
    cy: f32,
    radius: f32,
    color_rgb: [u8; 3],
    strength: f32,
) {
    let col = [
        color_rgb[0] as f32 / 255.0,
        color_rgb[1] as f32 / 255.0,
        color_rgb[2] as f32 / 255.0,
    ];
    let x0 = ((cx - radius - 2.0).floor().max(0.0) as usize).min(canvas.w);
    let x1 = ((cx + radius + 2.0).ceil().max(0.0) as usize).min(canvas.w);
    let y0 = ((cy - radius - 2.0).floor().max(0.0) as usize).min(canvas.h);
    let y1 = ((cy + radius + 2.0).ceil().max(0.0) as usize).min(canvas.h);

    for y in y0..y1 {
        let dy = y as f32 - cy;
        for x in x0..x1 {
            let dx = x as f32 - cx;
            let dist = (dx * dx + dy * dy).sqrt();
            let cov = ((radius - dist) + 0.5).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let alpha = cov * strength;
            let px = canvas.get(x, y);
            let out = [
                (px[0] * (1.0 - alpha * (1.0 - col[0]))).clamp(0.0, 1.0),
                (px[1] * (1.0 - alpha * (1.0 - col[1]))).clamp(0.0, 1.0),
                (px[2] * (1.0 - alpha * (1.0 - col[2]))).clamp(0.0, 1.0),
            ];
            canvas.set(x, y, out);
        }
    }
}

fn render_shaded_sphere(canvas: &mut RgbImg, cx: f32, cy: f32, radius: f32) {
    let y0 = ((cy - radius - 20.0).max(0.0) as usize).min(canvas.h);
    let y1 = ((cy + radius + 55.0).max(0.0) as usize).min(canvas.h);
    let x0 = ((cx - radius - 30.0).max(0.0) as usize).min(canvas.w);
    let x1 = ((cx + radius + 65.0).max(0.0) as usize).min(canvas.w);

    // Primary key light from upper-left-front
    let (lx, ly, lz) = (-0.48_f32, -0.52_f32, 0.706_f32);
    // Half-vector for Blinn-Phong specular
    let (mut hx, mut hy, mut hz) = (lx, ly, lz + 1.0);
    let hlen = (hx * hx + hy * hy + hz * hz).sqrt();
    hx /= hlen;
    hy /= hlen;
    hz /= hlen;
    // Cool rim bounce light on lower-right limb
    let (rx, ry, rz) = (0.65_f32, 0.55_f32, 0.524_f32);

    let lit_col = [0.99_f32, 0.86, 0.42];
    let mid_col = [0.88_f32, 0.24, 0.34];
    let shd_col = [0.11_f32, 0.16, 0.36];
    let rim_col = [0.16_f32, 0.74, 0.82];
    let shadow_tint = [0.88_f32, 0.85, 0.78];
    let spec_tint = [1.0_f32, 0.98, 0.94];
    let edge_px = 1.5 / radius;

    for y in y0..y1 {
        let yf = y as f32;
        let sy = (yf - (cy + radius * 0.94)) / (radius * 0.24);
        let dy = (yf - cy) / radius;
        for x in x0..x1 {
            let xf = x as f32;
            let mut bg = canvas.get(x, y);

            // 1. Soft elliptical cast shadow beneath and slightly right of sphere
            let sx = (xf - (cx + radius * 0.14)) / (radius * 1.06);
            let sdist2 = sx * sx + sy * sy;
            if sdist2 < 2.2 {
                let sh = (-sdist2 * 2.2).exp() * 0.42;
                bg[0] *= 1.0 - sh * shadow_tint[0];
                bg[1] *= 1.0 - sh * shadow_tint[1];
                bg[2] *= 1.0 - sh * shadow_tint[2];
            }

            // 2. Analytic 3D sphere shading (anti-aliased edge)
            let dx = (xf - cx) / radius;
            let r2 = dx * dx + dy * dy;
            let dist = r2.max(1e-8).sqrt();
            let cov = ((1.0 - dist) / edge_px + 0.5).clamp(0.0, 1.0);

            if cov <= 0.0 {
                canvas.set(x, y, bg);
                continue;
            }

            let nz = (1.0 - r2.min(1.0)).max(0.0).sqrt();
            let (nx, ny) = if r2 <= 1.0 {
                (dx, dy)
            } else {
                (dx / dist, dy / dist)
            };

            let ndotl_raw = nx * lx + ny * ly + nz * lz;
            let wrap = (0.5 * ndotl_raw + 0.5).clamp(0.0, 1.0);
            let ndoth = (nx * hx + ny * hy + nz * hz).clamp(0.0, 1.0);
            let spec = ndoth.powf(34.0) * 0.82;
            let rim = (nx * rx + ny * ry + nz * rz).clamp(0.0, 1.0) * (1.0 - nz).powf(1.8) * 0.45;

            let t_hi = ((wrap - 0.52) / 0.48).clamp(0.0, 1.0);
            let t_lo = (wrap / 0.52).clamp(0.0, 1.0);
            let shade_gain = 0.28 + 0.72 * wrap.powf(0.85);

            let mut out = [0.0_f32; 3];
            for c in 0..3 {
                let base = shd_col[c] * (1.0 - t_lo) + mid_col[c] * t_lo;
                let mut shaded = (base * (1.0 - t_hi) + lit_col[c] * t_hi) * shade_gain;
                shaded += spec * spec_tint[c] + rim * rim_col[c];
                shaded = shaded.clamp(0.0, 1.0);
                out[c] = (bg[c] * (1.0 - cov) + shaded * cov).clamp(0.0, 1.0);
            }
            canvas.set(x, y, out);
        }
    }
}

fn generate_source_poster(repo_root: &Path, out_path: &Path, seed: u64) -> Result<RgbImg> {
    ensure_parent_dir(out_path)?;
    let fonts = FontPalette::load(repo_root)?;

    // Pure white digital master canvas in float32 [0, 1] so every simulated print process
    // contributes its own authentic paper stock with 0% stray ink in empty margins.
    let mut canvas = RgbImg::filled(POSTER_W, POSTER_H, [1.0, 1.0, 1.0]);

    // ------------------------------------------------------------------
    // 1. Subtractive overlapping color geometry (Upper-Right Panel)
    // ------------------------------------------------------------------
    multiply_blend_rect(&mut canvas, 612, 308, 848, 540, CYAN_TEAL, 0.86);
    multiply_blend_rect(&mut canvas, 786, 336, 1136, 548, SUNFLOWER, 0.92);
    multiply_blend_circle(&mut canvas, 834.0, 444.0, 104.0, CORAL_RED, 0.84);

    // ------------------------------------------------------------------
    // 2. Analytic continuous-tone 3D shaded sphere (Middle-Right Panel)
    // ------------------------------------------------------------------
    render_shaded_sphere(&mut canvas, 760.0, 762.0, 124.0);

    // ------------------------------------------------------------------
    // 3. Continuous grayscale tonal ramp & smooth 8-stop spectral ramp
    // ------------------------------------------------------------------
    let (gx0, gx1) = (64usize, 1136usize);
    let (gy0, gy1) = (956usize, 1014usize);
    let ramp_w = gx1 - gx0;
    for x in gx0..gx1 {
        let t = (x - gx0) as f32 / (ramp_w - 1) as f32;
        let v = 1.0 * (1.0 - t) + 0.04 * t;
        for y in gy0..gy1 {
            canvas.set(x, y, [v, v, v]);
        }
    }

    let (sy0, sy1) = (1042usize, 1100usize);
    let stops: [[f32; 3]; 8] = [
        [0.04, 0.56, 0.78], // Cyan
        [0.03, 0.56, 0.48], // Teal-Green
        [0.98, 0.84, 0.10], // Sunflower Yellow
        [0.98, 0.42, 0.14], // Fluorescent Orange
        [0.86, 0.16, 0.24], // Vermilion Red
        [0.88, 0.16, 0.50], // Magenta / Pink
        [0.36, 0.18, 0.64], // Methyl Violet
        [0.08, 0.12, 0.24], // Deep Navy
    ];
    for x in gx0..gx1 {
        let pos = ((x - gx0) as f32 / (ramp_w - 1) as f32) * (stops.len() - 1) as f32;
        let idx0 = (pos.floor() as usize).min(stops.len() - 1);
        let idx1 = (idx0 + 1).min(stops.len() - 1);
        let frac = pos - idx0 as f32;
        let col = [
            stops[idx0][0] * (1.0 - frac) + stops[idx1][0] * frac,
            stops[idx0][1] * (1.0 - frac) + stops[idx1][1] * frac,
            stops[idx0][2] * (1.0 - frac) + stops[idx1][2] * frac,
        ];
        for y in sy0..sy1 {
            canvas.set(x, y, col);
        }
    }

    // Transfer float32 RGB canvas into tiny_skia::Pixmap (opaque RGBA) for crisp vector & glyph rendering
    let mut pixmap = Pixmap::new(POSTER_W as u32, POSTER_H as u32)
        .ok_or_else(|| anyhow!("failed to allocate {}x{} poster pixmap", POSTER_W, POSTER_H))?;
    {
        let dst = pixmap.data_mut();
        for (i, rgb) in canvas.data.chunks_exact(3).enumerate() {
            let base = i * 4;
            dst[base] = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[base + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[base + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[base + 3] = 255;
        }
    }

    let fb = &fonts.fallback;

    // ------------------------------------------------------------------
    // 4. Corner press trim / crop registration marks
    // ------------------------------------------------------------------
    for (cx_m, cy_m, dx_m, dy_m) in [
        (36.0_f32, 36.0_f32, 1.0_f32, 1.0_f32),
        (POSTER_W as f32 - 36.0, 36.0, -1.0, 1.0),
        (36.0, POSTER_H as f32 - 36.0, 1.0, -1.0),
        (POSTER_W as f32 - 36.0, POSTER_H as f32 - 36.0, -1.0, -1.0),
    ] {
        draw_line(&mut pixmap, cx_m, cy_m, cx_m + dx_m * 18.0, cy_m, INK_BLACK, 2.0);
        draw_line(&mut pixmap, cx_m, cy_m, cx_m, cy_m + dy_m * 18.0, INK_BLACK, 2.0);
    }

    // ------------------------------------------------------------------
    // 5. Header Band (y = 64..290)
    // ------------------------------------------------------------------
    fill_rect(&mut pixmap, 64.0, 64.0, 1136.0, 68.0, INK_BLACK);
    draw_text(
        &mut pixmap,
        &fonts.mono_bold,
        fb,
        "EDITION NO. 04  ·  300 DPI  ·  PROCESS CALIBRATION SHEET",
        64.0,
        78.0,
        14.0,
        0.0,
        INK_BLACK,
    );
    let right_hdr = "BASEL / PRINTMAKING WORKSHOP";
    let rw = measure_text(&fonts.mono_bold, fb, right_hdr, 14.0, 0.0);
    draw_text(
        &mut pixmap,
        &fonts.mono_bold,
        fb,
        right_hdr,
        1136.0 - rw,
        78.0,
        14.0,
        0.0,
        INK_BLACK,
    );
    draw_line(&mut pixmap, 64.0, 104.0, 1136.0, 104.0, INK_BLACK, 2.0);

    // Giant Swiss display title
    draw_text(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        "PRINT LAB",
        60.0,
        112.0,
        116.0,
        -1.5,
        INK_BLACK,
    );
    let yr_txt = "1964";
    let yr_w = measure_text(&fonts.display_bold, fb, yr_txt, 116.0, -1.5);
    draw_text(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        yr_txt,
        1136.0 - yr_w,
        112.0,
        116.0,
        -1.5,
        VERMILION,
    );

    draw_text_fitted(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        "SPECTRUM & FORM   —   HALFTONE · OVERPRINT · RELIEF · OPAQUE INK",
        64.0,
        248.0,
        22.0,
        1072.0,
        INK_BLACK,
    );
    fill_rect(&mut pixmap, 64.0, 284.0, 1136.0, 290.0, INK_BLACK);

    // ------------------------------------------------------------------
    // 6. Upper-Left Panel (x=64..588, y=308..754):
    //    Deep Navy solid with Opaque Cream sunburst + bold Opaque Cream lettering
    // ------------------------------------------------------------------
    fill_rect(&mut pixmap, 64.0, 308.0, 588.0, 754.0, DEEP_NAVY);

    // Vermilion quarter-circle accent wedge inside right edge of navy panel
    // Matches Pillow pieslice((456, 308, 720, 572), start=90, end=180):
    // center (588, 440), radius 132, bottom-left quadrant.
    {
        let (wcx, wcy, wr) = (588.0_f32, 440.0_f32, 132.0_f32);
        let mut pb = PathBuilder::new();
        pb.move_to(wcx, wcy);
        let segs = 32usize;
        for i in 0..=segs {
            let a = std::f32::consts::FRAC_PI_2
                + (i as f32 / segs as f32) * std::f32::consts::FRAC_PI_2;
            pb.line_to(wcx + wr * a.cos(), wcy + wr * a.sin());
        }
        pb.close();
        if let Some(path) = pb.finish() {
            let paint = paint_rgb(VERMILION);
            pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    // Opaque Cream 16-ray modernist sunburst printed directly on Deep Navy
    let (sun_cx, sun_cy) = (256.0_f32, 466.0_f32);
    let (r_outer, r_mid, r_inner) = (136.0_f32, 62.0_f32, 34.0_f32);
    let n_rays = 16usize;
    for i in 0..n_rays {
        let a = (i as f32) * (std::f32::consts::TAU / n_rays as f32);
        let da = 0.085_f32;
        let p0 = (sun_cx + r_mid * (a - da).cos(), sun_cy + r_mid * (a - da).sin());
        let p1 = (
            sun_cx + r_outer * (a - da * 0.35).cos(),
            sun_cy + r_outer * (a - da * 0.35).sin(),
        );
        let p2 = (
            sun_cx + r_outer * (a + da * 0.35).cos(),
            sun_cy + r_outer * (a + da * 0.35).sin(),
        );
        let p3 = (sun_cx + r_mid * (a + da).cos(), sun_cy + r_mid * (a + da).sin());
        fill_polygon(&mut pixmap, &[p0, p1, p2, p3], OPAQUE_CREAM);
    }
    fill_circle(&mut pixmap, sun_cx, sun_cy, r_mid, OPAQUE_CREAM);
    fill_circle(&mut pixmap, sun_cx, sun_cy, r_inner, DEEP_NAVY);
    fill_circle(&mut pixmap, sun_cx, sun_cy, 14.0, VERMILION);

    // Bold Opaque Cream typography directly over Deep Navy
    draw_text(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        "OPAQUE",
        92.0,
        604.0,
        54.0,
        -0.5,
        OPAQUE_CREAM,
    );
    draw_text(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        "OVER DARK",
        92.0,
        662.0,
        54.0,
        -0.5,
        OPAQUE_CREAM,
    );
    draw_text_fitted(
        &mut pixmap,
        &fonts.mono_bold,
        fb,
        "SCREEN PASS 03 · 95% OPAQUE CREAM ON DEEP NAVY",
        94.0,
        728.0,
        14.0,
        476.0,
        OPAQUE_CREAM,
    );

    // Below Navy block (x=64..588, y=774..920): Registration & Fine Linework Panel
    stroke_rect(&mut pixmap, 64.0, 774.0, 588.0, 920.0, INK_BLACK, 2.0);
    draw_registration_target(&mut pixmap, 136.0, 847.0, 48.0, INK_BLACK, 2.0);

    // Fine line width resolution bars (1, 2, 3, 5, 8 px)
    let mut bx = 212.0_f32;
    for lw in [1.0_f32, 2.0, 3.0, 5.0, 8.0] {
        fill_rect(&mut pixmap, bx, 792.0, bx + lw, 902.0, INK_BLACK);
        bx += lw + 9.0;
    }

    draw_text(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        "FINE LINE & RELIEF",
        284.0,
        792.0,
        18.0,
        0.0,
        INK_BLACK,
    );
    draw_text(
        &mut pixmap,
        &fonts.sans_regular,
        fb,
        "Aa Bb Cc Dd Ee Ff Gg",
        284.0,
        820.0,
        15.0,
        0.0,
        INK_BLACK,
    );
    draw_text(
        &mut pixmap,
        &fonts.sans_regular,
        fb,
        "0123456789  ·  § † ‡ ¶",
        284.0,
        842.0,
        15.0,
        0.0,
        INK_BLACK,
    );
    draw_text(
        &mut pixmap,
        &fonts.sans_regular,
        fb,
        "Deboss edge bite, ink halo,",
        284.0,
        868.0,
        15.0,
        0.0,
        INK_BLACK,
    );
    draw_text(
        &mut pixmap,
        &fonts.sans_regular,
        fb,
        "bleed & hairline resolution.",
        284.0,
        890.0,
        15.0,
        0.0,
        INK_BLACK,
    );

    // ------------------------------------------------------------------
    // 7. Right Panel Graphic Overlay & Loupe Focal Intersection (x=612..1136)
    //    Centered near (760, 595): overlapping colors + crosshair + FORM 64 + sphere!
    // ------------------------------------------------------------------
    stroke_circle(&mut pixmap, 834.0, 444.0, 104.0, INK_BLACK, 3.0);
    draw_registration_target(&mut pixmap, 682.0, 492.0, 32.0, INK_BLACK, 2.0);

    // Crisp Swiss label strip across y=566..616 (right through loupe center)
    draw_line(&mut pixmap, 612.0, 566.0, 1136.0, 566.0, INK_BLACK, 3.0);
    draw_text(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        "FORM 64",
        614.0,
        571.0,
        38.0,
        -0.5,
        INK_BLACK,
    );
    draw_text_fitted(
        &mut pixmap,
        &fonts.mono_bold,
        fb,
        "ROSETTE · OVERPRINT · SPHERE",
        806.0,
        585.0,
        14.0,
        328.0,
        INK_BLACK,
    );
    draw_line(&mut pixmap, 612.0, 616.0, 1136.0, 616.0, INK_BLACK, 2.0);

    // Sphere annotations in lower-right column (x=916..1136, y=636..910)
    draw_text_fitted(
        &mut pixmap,
        &fonts.condensed_bold,
        fb,
        "TONAL",
        918.0,
        632.0,
        64.0,
        214.0,
        INK_BLACK,
    );
    draw_text_fitted(
        &mut pixmap,
        &fonts.condensed_bold,
        fb,
        "SPHERE",
        918.0,
        694.0,
        64.0,
        214.0,
        VERMILION,
    );
    draw_line(&mut pixmap, 918.0, 768.0, 1132.0, 768.0, INK_BLACK, 2.0);
    draw_text_fitted(
        &mut pixmap,
        &fonts.mono_bold,
        fb,
        "CONTINUOUS SHADING",
        918.0,
        778.0,
        14.0,
        214.0,
        INK_BLACK,
    );
    for (idx, line) in [
        "Halftone dot ramp,",
        "stochastic Riso grain,",
        "Xerox crush & thermal",
        "Atkinson dithering.",
    ]
    .iter()
    .enumerate()
    {
        draw_text(
            &mut pixmap,
            &fonts.sans_regular,
            fb,
            line,
            918.0,
            800.0 + idx as f32 * 22.0,
            15.0,
            0.0,
            INK_BLACK,
        );
    }
    // Tonal tick pointer to sphere
    draw_line(&mut pixmap, 884.0, 762.0, 912.0, 762.0, INK_BLACK, 2.0);
    fill_circle(&mut pixmap, 884.0, 762.0, 4.0, INK_BLACK);

    // ------------------------------------------------------------------
    // 8. Calibration Strips Frame & Stepped Tint Swatches (y=936..1160)
    // ------------------------------------------------------------------
    draw_line(&mut pixmap, 64.0, 936.0, 1136.0, 936.0, INK_BLACK, 2.0);
    stroke_rect(
        &mut pixmap,
        gx0 as f32,
        gy0 as f32,
        gx1 as f32,
        gy1 as f32,
        INK_BLACK,
        2.0,
    );
    for pct in (0..=100).step_by(10) {
        let tx = gx0 as f32 + ((gx1 - gx0) as f32 * (pct as f32 / 100.0)).round();
        draw_line(
            &mut pixmap,
            tx,
            gy1 as f32,
            tx,
            gy1 as f32 + 7.0,
            INK_BLACK,
            2.0,
        );
        let lbl = format!("{pct}%");
        let lw = measure_text(&fonts.mono_bold, fb, &lbl, 14.0, 0.0);
        let lx_pos = (tx - lw * 0.5).clamp(gx0 as f32, gx1 as f32 - lw);
        draw_text(
            &mut pixmap,
            &fonts.mono_bold,
            fb,
            &lbl,
            lx_pos,
            gy1 as f32 + 9.0,
            14.0,
            0.0,
            INK_BLACK,
        );
    }

    stroke_rect(
        &mut pixmap,
        gx0 as f32,
        sy0 as f32,
        gx1 as f32,
        sy1 as f32,
        INK_BLACK,
        2.0,
    );

    // 10 flat stepped tint swatches (Ben-Day / Riso / Screenprint quantization check)
    let swatches: [([u8; 3], &str); 10] = [
        ([10, 145, 198], "C100"),
        ([130, 200, 226], "C50"),
        ([216, 36, 104], "M100"),
        ([236, 146, 178], "M50"),
        ([250, 210, 24], "Y100"),
        ([252, 232, 138], "Y50"),
        ([20, 20, 22], "K100"),
        ([82, 82, 84], "K70"),
        ([152, 152, 154], "K40"),
        ([216, 216, 218], "K15"),
    ];
    let (sw_y0, sw_y1) = (1114.0_f32, 1152.0_f32);
    let sw_gap = 8.0_f32;
    let sw_w = ((gx1 - gx0) as f32 - sw_gap * (swatches.len() - 1) as f32) / swatches.len() as f32;
    for (i, (col, tag)) in swatches.iter().enumerate() {
        let sx0 = (gx0 as f32 + i as f32 * (sw_w + sw_gap)).round();
        let sx1 = (sx0 + sw_w).round();
        fill_rect(&mut pixmap, sx0, sw_y0, sx1, sw_y1, *col);
        stroke_rect(&mut pixmap, sx0, sw_y0, sx1, sw_y1, INK_BLACK, 2.0);
        let lum = 0.299 * col[0] as f32 + 0.587 * col[1] as f32 + 0.114 * col[2] as f32;
        let tcol = if lum < 115.0 { WHITE } else { INK_BLACK };
        let tw = measure_text(&fonts.mono_bold, fb, tag, 14.0, 0.0);
        let th_cap = fonts.mono_bold.cap_height_ratio * 14.0;
        let ty = sw_y0 + (sw_y1 - sw_y0 - th_cap) * 0.5
            - (fonts.mono_bold.ascender_ratio - fonts.mono_bold.cap_height_ratio) * 14.0;
        draw_text(
            &mut pixmap,
            &fonts.mono_bold,
            fb,
            tag,
            sx0 + (sx1 - sx0 - tw) * 0.5,
            ty,
            14.0,
            0.0,
            tcol,
        );
    }

    // ------------------------------------------------------------------
    // 9. Footer Typography, Process Legend & Siemens Star (y=1172..1536)
    // ------------------------------------------------------------------
    fill_rect(&mut pixmap, 64.0, 1172.0, 1136.0, 1177.0, INK_BLACK);

    draw_text(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        "TYPE & INK",
        60.0,
        1188.0,
        84.0,
        -1.0,
        INK_BLACK,
    );
    draw_text(
        &mut pixmap,
        &fonts.display_bold,
        fb,
        "PRESS PROOF · WOODBLOCK & RELIEF",
        64.0,
        1284.0,
        22.0,
        0.0,
        VERMILION,
    );
    draw_line(&mut pixmap, 64.0, 1322.0, 696.0, 1322.0, INK_BLACK, 2.0);

    let col1_lines = [
        "01  CMYK BEN-DAY ROSETTE",
        "02  VINTAGE OFFSET LITHO",
        "03  RISOGRAPH SOY DRUMS",
        "04  XEROX GEN-3 PHOTOCOPY",
    ];
    let col2_lines = [
        "05  LETTERPRESS DEBOSS",
        "06  OPAQUE SILKSCREEN",
        "07  DITTO SPIRIT VIOLET",
        "08  THERMAL ATKINSON POS",
    ];
    for (idx, line) in col1_lines.iter().enumerate() {
        draw_text_fitted(
            &mut pixmap,
            &fonts.display_bold,
            fb,
            line,
            64.0,
            1338.0 + idx as f32 * 36.0,
            18.0,
            312.0,
            INK_BLACK,
        );
    }
    for (idx, line) in col2_lines.iter().enumerate() {
        draw_text_fitted(
            &mut pixmap,
            &fonts.display_bold,
            fb,
            line,
            388.0,
            1338.0 + idx as f32 * 36.0,
            18.0,
            312.0,
            INK_BLACK,
        );
    }

    // Right column: Framed Siemens Star resolution target
    stroke_rect(&mut pixmap, 724.0, 1194.0, 1136.0, 1486.0, INK_BLACK, 3.0);
    draw_siemens_star(&mut pixmap, 930.0, 1322.0, 110.0, 24, INK_BLACK);
    let star_cap = "SIEMENS STAR · DOT GAIN & BLEED";
    let scw = measure_text(&fonts.mono_bold, fb, star_cap, 14.0, 0.0);
    draw_text(
        &mut pixmap,
        &fonts.mono_bold,
        fb,
        star_cap,
        930.0 - scw * 0.5,
        1452.0,
        14.0,
        0.0,
        INK_BLACK,
    );

    // Bottom colophon bar
    draw_line(&mut pixmap, 64.0, 1506.0, 1136.0, 1506.0, INK_BLACK, 2.0);
    let colophon = format!(
        "PAPEL PRINT ENGINE SHOWCASE  ·  SEED {seed}  ·  4.0 × 5.33 IN  ·  1200 × 1600 PX"
    );
    draw_text_fitted(
        &mut pixmap,
        &fonts.mono_bold,
        fb,
        &colophon,
        64.0,
        1516.0,
        14.0,
        960.0,
        INK_BLACK,
    );
    let end_mark = "FIG. 01";
    let ew = measure_text(&fonts.mono_bold, fb, end_mark, 14.0, 0.0);
    draw_text(
        &mut pixmap,
        &fonts.mono_bold,
        fb,
        end_mark,
        1136.0 - ew,
        1516.0,
        14.0,
        0.0,
        INK_BLACK,
    );

    // Save PNG via `image::RgbImage` and return RgbImg for loupe extraction
    let mut rgb_u8 = vec![0u8; POSTER_W * POSTER_H * 3];
    let mut rgb_f32 = vec![0.0_f32; POSTER_W * POSTER_H * 3];
    for (i, px) in pixmap.data().chunks_exact(4).enumerate() {
        let base = i * 3;
        rgb_u8[base] = px[0];
        rgb_u8[base + 1] = px[1];
        rgb_u8[base + 2] = px[2];
        rgb_f32[base] = px[0] as f32 / 255.0;
        rgb_f32[base + 1] = px[1] as f32 / 255.0;
        rgb_f32[base + 2] = px[2] as f32 / 255.0;
    }

    let img_buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(POSTER_W as u32, POSTER_H as u32, rgb_u8)
            .ok_or_else(|| anyhow!("failed to build RgbImage buffer for source_poster.png"))?;
    img_buf
        .save(out_path)
        .with_context(|| format!("saving '{}'", out_path.display()))?;

    Ok(RgbImg {
        w: POSTER_W,
        h: POSTER_H,
        data: rgb_f32,
    })
}

// ============================================================================
// Loupe Crop Extraction
// ============================================================================

fn extract_loupe_from_rgb(img: &RgbImg, loupe_path: &Path) -> Result<[usize; 4]> {
    let w = img.w;
    let h = img.h;
    let crop_w = LOUPE_SIZE.min(w);
    let crop_h = LOUPE_SIZE.min(h);
    let cx = (LOUPE_CENTER_NORM.0 * w as f64).round() as isize;
    let cy = (LOUPE_CENTER_NORM.1 * h as f64).round() as isize;
    let x0 = (cx - (crop_w as isize) / 2).clamp(0, (w - crop_w) as isize) as usize;
    let y0 = (cy - (crop_h as isize) / 2).clamp(0, (h - crop_h) as isize) as usize;

    let mut cropped = vec![0.0_f32; crop_w * crop_h * 3];
    let row_floats = crop_w * 3;
    for y in 0..crop_h {
        let src_start = ((y0 + y) * w + x0) * 3;
        let dst_start = y * row_floats;
        cropped[dst_start..dst_start + row_floats]
            .copy_from_slice(&img.data[src_start..src_start + row_floats]);
    }
    let crop_img = RgbImg {
        w: crop_w,
        h: crop_h,
        data: cropped,
    };
    ensure_parent_dir(loupe_path)?;
    save_rgb_image(loupe_path, &crop_img, LOUPE_QUALITY)?;
    Ok([x0, y0, x0 + crop_w, y0 + crop_h])
}

// ============================================================================
// Direct `papel` Rendering Helpers (Presets, Specs, Recipes, Managed Runs)
// ============================================================================

fn compute_layout_dpi(prm: &PressParams) -> Option<f32> {
    let is_fitted = prm.meta.get("fitted") != Some(&Value::Bool(false));
    let has_refstats = prm
        .meta
        .get("refstats")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| !arr.is_empty());
    if is_fitted && has_refstats {
        Some(prm.page.dpi)
    } else {
        None
    }
}

fn generate_for_preset(
    prm: &PressParams,
    spec: Option<&Spec>,
    artwork_path: Option<&Path>,
    layout_mode: &str,
    seed: i64,
    layout_dpi: Option<f32>,
) -> Result<GeneratedPage> {
    if load_type_preset(&prm.name).is_err() {
        if let Some(art_path) = artwork_path {
            let dpi = layout_dpi.unwrap_or(prm.page.dpi);
            return generate_direct_artwork(art_path, dpi, &prm.name, seed);
        }
        let fallback_type = prm
            .meta
            .get("type_preset")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("literary-weekly-1960-bw");
        return generate_artwork(
            fallback_type,
            spec,
            artwork_path,
            layout_mode,
            seed,
            layout_dpi,
            None,
        );
    }
    generate_artwork(
        &prm.name,
        spec,
        artwork_path,
        layout_mode,
        seed,
        layout_dpi,
        None,
    )
}

fn build_timings_map(info: &RenderInfo) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    let mut sum_without_total = 0.0_f64;
    for (k, &v) in &info.timings_ms {
        if k != "total" {
            sum_without_total += v;
        }
        map.insert(k.clone(), round_dp(v, 2));
    }
    map.entry("total".to_string())
        .or_insert_with(|| round_dp(sum_without_total, 2));
    map
}

#[allow(clippy::too_many_arguments)]
fn build_sidecar_doc(
    out_image_path: &Path,
    run_name: &str,
    mode: &str,
    seed: i64,
    gen: &GeneratedPage,
    rgb: &RgbImg,
    info: &RenderInfo,
    t_set: f64,
    t_print: f64,
    t_all: f64,
    recipe_meta: Option<(&Recipe, &Path)>,
    bundle_meta: Option<(&store::RunBundle, Option<&str>)>,
) -> Result<Value> {
    let (aw, ah) = gen.artwork.size_px;
    let timings_map = build_timings_map(info);
    let mut timings_obj = Map::new();
    for (k, v) in timings_map {
        timings_obj.insert(k, json!(v));
    }

    let mut doc = json!({
        "tool": { "name": TOOL_NAME, "version": TOOL_VERSION },
        "command": "render",
        "image": abs_str(out_image_path),
        "preset": run_name,
        "mode": mode,
        "seed": seed,
        "page": {
            "size_px": [aw, ah],
            "dpi": round_dp(gen.artwork.dpi as f64, 2),
            "image_px": [rgb.w, rgb.h],
            "slot": gen.slot,
            "ad_rect": gen.ad_rect,
        },
        "timings_ms": Value::Object(timings_obj),
        "timings_s": {
            "set": round_dp(t_set, 3),
            "print": round_dp(t_print, 3),
            "realism": 0.0,
            "total": round_dp(t_all, 3),
        },
        "realism": Value::Null,
    });

    if let Some(obj) = doc.as_object_mut() {
        if let Some((recipe, recipe_path)) = recipe_meta {
            obj.insert(
                "recipe".to_string(),
                serde_json::to_value(recipe).context("serializing recipe metadata")?,
            );
            obj.insert("recipe_path".to_string(), json!(abs_str(recipe_path)));
        }
        if let Some((b, tag)) = bundle_meta {
            obj.insert("run_id".to_string(), json!(b.run_id));
            obj.insert("run_dir".to_string(), json!(abs_str(&b.run_dir)));
            obj.insert("session".to_string(), Value::Null);
            obj.insert("tag".to_string(), json!(tag));
            obj.insert("created_at".to_string(), json!(b.created_at));
            obj.insert("json".to_string(), json!(abs_str(&b.json_path)));
        }
    }
    Ok(doc)
}

fn write_json_file(path: &Path, doc: &Value) -> Result<()> {
    ensure_parent_dir(path)?;
    let pretty = serde_json::to_string_pretty(doc).context("serializing JSON")?;
    fs::write(path, format!("{pretty}\n"))
        .with_context(|| format!("writing '{}'", path.display()))?;
    Ok(())
}

struct ProcessRenderRecord {
    preset: String,
    output: String,
    sidecar: String,
    dimensions_px: [usize; 2],
    timings_ms: BTreeMap<String, f64>,
    wall_ms: f64,
    loupe: Option<String>,
    loupe_box: Option<[usize; 4]>,
    spec: Option<String>,
}

impl ProcessRenderRecord {
    fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("preset".to_string(), json!(self.preset));
        map.insert("output".to_string(), json!(self.output));
        map.insert("sidecar".to_string(), json!(self.sidecar));
        map.insert("dimensions_px".to_string(), json!(self.dimensions_px));
        map.insert("timings_ms".to_string(), json!(self.timings_ms));
        map.insert("wall_ms".to_string(), json!(self.wall_ms));
        if let Some(ref l) = self.loupe {
            map.insert("loupe".to_string(), json!(l));
        }
        if let Some(b) = self.loupe_box {
            map.insert("loupe_box".to_string(), json!(b));
        }
        if let Some(ref s) = self.spec {
            map.insert("spec".to_string(), json!(s));
        }
        Value::Object(map)
    }
}

#[allow(clippy::too_many_arguments)]
fn render_preset_case(
    repo_root: &Path,
    preset_name: &str,
    out_jpg: &Path,
    artwork_path: Option<&Path>,
    spec_path: Option<&Path>,
    block: bool,
    seed: u64,
    loupe_path: Option<&Path>,
) -> Result<ProcessRenderRecord> {
    let t_total = Instant::now();

    let mut prm = load_preset(preset_name)
        .with_context(|| format!("loading preset {preset_name:?}"))?;
    prm.page.seed = seed;
    let seed_i64 = seed as i64;
    let layout_dpi = compute_layout_dpi(&prm);
    let layout_mode = if block { "block" } else { "page" };

    let loaded_spec = match spec_path {
        Some(p) => Some(load_spec(p)?),
        None => None,
    };

    let t0 = Instant::now();
    let gen = generate_for_preset(
        &prm,
        loaded_spec.as_ref(),
        artwork_path,
        layout_mode,
        seed_i64,
        layout_dpi,
    )?;
    let t_set = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let (rgb, info) = simulate::render(&gen.artwork, &prm, 1.0, block)?;
    ensure_parent_dir(out_jpg)?;
    save_rgb_image(out_jpg, &rgb, DEFAULT_QUALITY)?;
    let t_print = t1.elapsed().as_secs_f64();
    let t_all = t_total.elapsed().as_secs_f64();

    let sidecar_path = out_jpg.with_extension("json");
    let sidecar_doc = build_sidecar_doc(
        out_jpg,
        &prm.name,
        layout_mode,
        seed_i64,
        &gen,
        &rgb,
        &info,
        t_set,
        t_print,
        t_all,
        None,
        None,
    )?;
    write_json_file(&sidecar_path, &sidecar_doc)?;

    let (loupe_rel, loupe_box) = match loupe_path {
        Some(lp) => {
            let b = extract_loupe_from_rgb(&rgb, lp)?;
            (Some(rel_str(repo_root, lp)), Some(b))
        }
        None => (None, None),
    };

    let wall_ms = round_dp(t_total.elapsed().as_secs_f64() * 1000.0, 2);
    Ok(ProcessRenderRecord {
        preset: preset_name.to_string(),
        output: rel_str(repo_root, out_jpg),
        sidecar: rel_str(repo_root, &sidecar_path),
        dimensions_px: [rgb.w, rgb.h],
        timings_ms: build_timings_map(&info),
        wall_ms,
        loupe: loupe_rel,
        loupe_box,
        spec: spec_path.map(|p| rel_str(repo_root, p)),
    })
}

struct RecipeRenderRecord {
    slug: String,
    recipe: String,
    output: String,
    sidecar: String,
    loupe: String,
    loupe_box: [usize; 4],
    dimensions_px: [usize; 2],
    timings_ms: BTreeMap<String, f64>,
    elapsed_ms: f64,
}

impl RecipeRenderRecord {
    fn to_json(&self) -> Value {
        json!({
            "slug": self.slug,
            "recipe": self.recipe,
            "output": self.output,
            "sidecar": self.sidecar,
            "loupe": self.loupe,
            "loupe_box": self.loupe_box,
            "dimensions_px": self.dimensions_px,
            "timings_ms": self.timings_ms,
            "elapsed_ms": self.elapsed_ms,
        })
    }
}

fn render_recipe_case(
    repo_root: &Path,
    slug: &str,
    recipe_path: &Path,
    poster_path: &Path,
    out_jpg: &Path,
    seed: u64,
) -> Result<RecipeRenderRecord> {
    let t_total = Instant::now();

    let mut recipe = load_recipe_from_path(recipe_path)?;
    recipe.seed = seed;
    let seed_i64 = seed as i64;

    let t0 = Instant::now();
    let gen = generate_direct_artwork(poster_path, recipe.dpi, &recipe.name, seed_i64)?;
    let t_set = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let (rgb, info) = render_recipe(&gen.artwork, &recipe, 1.0, false)?;
    ensure_parent_dir(out_jpg)?;
    save_rgb_image(out_jpg, &rgb, DEFAULT_QUALITY)?;
    let t_print = t1.elapsed().as_secs_f64();
    let t_all = t_total.elapsed().as_secs_f64();

    let sidecar_path = out_jpg.with_extension("json");
    let sidecar_doc = build_sidecar_doc(
        out_jpg,
        &recipe.name,
        "page",
        seed_i64,
        &gen,
        &rgb,
        &info,
        t_set,
        t_print,
        t_all,
        Some((&recipe, recipe_path)),
        None,
    )?;
    write_json_file(&sidecar_path, &sidecar_doc)?;

    let loupe_jpg = out_jpg.with_file_name(format!("{slug}_loupe.jpg"));
    let loupe_box = extract_loupe_from_rgb(&rgb, &loupe_jpg)?;
    let elapsed_ms = round_dp(t_total.elapsed().as_secs_f64() * 1000.0, 2);

    Ok(RecipeRenderRecord {
        slug: slug.to_string(),
        recipe: rel_str(repo_root, recipe_path),
        output: rel_str(repo_root, out_jpg),
        sidecar: rel_str(repo_root, &sidecar_path),
        loupe: rel_str(repo_root, &loupe_jpg),
        loupe_box,
        dimensions_px: [rgb.w, rgb.h],
        timings_ms: build_timings_map(&info),
        elapsed_ms,
    })
}

enum SeedTarget<'a> {
    Preset(&'a str),
    Recipe(&'a Path),
}

fn seed_managed_run(
    runs_dir: &Path,
    poster_path: &Path,
    target: SeedTarget<'_>,
    tag: &str,
    seed: u64,
) -> Result<(String, f64)> {
    let t_total = Instant::now();
    let seed_i64 = seed as i64;

    let (run_name, gen, rgb, info, t_set, t_print, recipe_meta) = match target {
        SeedTarget::Preset(preset_name) => {
            let mut prm = load_preset(preset_name)?;
            prm.page.seed = seed;
            let layout_dpi = compute_layout_dpi(&prm);
            let t0 = Instant::now();
            let gen = generate_for_preset(&prm, None, Some(poster_path), "page", seed_i64, layout_dpi)?;
            let t_set = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let (rgb, info) = simulate::render(&gen.artwork, &prm, 1.0, false)?;
            let t_print = t1.elapsed().as_secs_f64();
            (prm.name, gen, rgb, info, t_set, t_print, None)
        }
        SeedTarget::Recipe(recipe_path) => {
            let mut recipe = load_recipe_from_path(recipe_path)?;
            recipe.seed = seed;
            let t0 = Instant::now();
            let gen = generate_direct_artwork(poster_path, recipe.dpi, &recipe.name, seed_i64)?;
            let t_set = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let (rgb, info) = render_recipe(&gen.artwork, &recipe, 1.0, false)?;
            let t_print = t1.elapsed().as_secs_f64();
            let name = recipe.name.clone();
            (
                name,
                gen,
                rgb,
                info,
                t_set,
                t_print,
                Some((recipe, recipe_path.to_path_buf())),
            )
        }
    };

    let bundle =
        store::allocate_run_bundle(runs_dir, "render", &run_name, None, Some(poster_path))?;
    save_rgb_image(&bundle.image_path, &rgb, DEFAULT_QUALITY)?;

    let t_all = t_total.elapsed().as_secs_f64();
    let sidecar_doc = build_sidecar_doc(
        &bundle.image_path,
        &run_name,
        "page",
        seed_i64,
        &gen,
        &rgb,
        &info,
        t_set,
        t_print,
        t_all,
        recipe_meta.as_ref().map(|(r, p)| (r, p.as_path())),
        Some((&bundle, Some(tag))),
    )?;
    write_json_file(&bundle.json_path, &sidecar_doc)?;

    let elapsed_ms = round_dp(t_all * 1000.0, 2);
    let record = RunRecord {
        run_id: bundle.run_id.clone(),
        created_at: bundle.created_at.clone(),
        created_epoch_s: bundle.created_epoch_s,
        command: "render".to_string(),
        preset: run_name,
        input: Some(abs_str(poster_path)),
        session: None,
        tag: Some(tag.to_string()),
        run_dir: abs_str(&bundle.run_dir),
        image: abs_str(&bundle.image_path),
        json: Some(abs_str(&bundle.json_path)),
        loupes: store::discover_loupes(&bundle.run_dir),
        realism_score: None,
        duration_ms: elapsed_ms,
    };
    store::append_index(&bundle.store_root, &record)?;
    Ok((bundle.run_id, elapsed_ms))
}

fn capture_studio_screenshot(
    repo_root: &Path,
    studio_bin: &Path,
    poster_path: &Path,
    runs_dir: &Path,
    screenshot_path: &Path,
    seed: u64,
) -> Result<Value> {
    if runs_dir.exists() {
        fs::remove_dir_all(runs_dir)
            .with_context(|| format!("clearing scratch runs dir '{}'", runs_dir.display()))?;
    }
    fs::create_dir_all(runs_dir)
        .with_context(|| format!("creating scratch runs dir '{}'", runs_dir.display()))?;

    let mixed_recipe = repo_root.join("presets/recipes/mixed-screen-riso.yaml");
    let mut seed_records = Vec::new();
    let mut selected_run_id: Option<String> = None;

    for (name, kind, target, tag) in [
        (
            "riso-pink-blue",
            "preset",
            SeedTarget::Preset("riso-pink-blue"),
            "riso",
        ),
        (
            "cmyk-comic-1964",
            "preset",
            SeedTarget::Preset("cmyk-comic-1964"),
            "comic",
        ),
        (
            "mixed-screen-riso",
            "recipe",
            SeedTarget::Recipe(&mixed_recipe),
            "hybrid",
        ),
    ] {
        let (run_id, elapsed_ms) = seed_managed_run(runs_dir, poster_path, target, tag, seed)?;
        if tag == STUDIO_ACTIVE_TAG {
            selected_run_id = Some(run_id);
        }
        seed_records.push(json!({
            "name": name,
            "kind": kind,
            "tag": tag,
            "elapsed_ms": elapsed_ms,
        }));
    }

    ensure_parent_dir(screenshot_path)?;
    let mut cmd = Command::new(studio_bin);
    cmd.current_dir(repo_root)
        .arg("--runs-dir")
        .arg(rel_str(repo_root, runs_dir));
    if let Some(ref rid) = selected_run_id {
        cmd.arg("--run").arg(rid);
    }
    cmd.arg("--preset").arg(STUDIO_ACTIVE_PRESET);
    for stack_spec in STUDIO_STACK_ARGS {
        cmd.arg("--stack").arg(stack_spec);
    }
    cmd.arg("--screenshot")
        .arg(rel_str(repo_root, screenshot_path))
        .arg("--width")
        .arg(STUDIO_WIDTH.to_string())
        .arg("--height")
        .arg(STUDIO_HEIGHT.to_string())
        .arg("--scale")
        .arg(STUDIO_SCALE.to_string())
        .arg("--theme")
        .arg(STUDIO_THEME);

    let t0 = Instant::now();
    let output = cmd
        .output()
        .with_context(|| format!("invoking '{}'", studio_bin.display()))?;
    let studio_elapsed_ms = round_dp(t0.elapsed().as_secs_f64() * 1000.0, 2);

    if !output.status.success() {
        bail!(
            "Headless Rune Studio screenshot failed (exit {:?}):\nSTDOUT: {}\nSTDERR: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    if !screenshot_path.is_file() {
        bail!(
            "papel-studio exited 0 but '{}' was not created",
            rel_str(repo_root, screenshot_path)
        );
    }

    let (sw, sh) = image::image_dimensions(screenshot_path)
        .with_context(|| format!("reading dimensions of '{}'", screenshot_path.display()))?;

    Ok(json!({
        "path": rel_str(repo_root, screenshot_path),
        "runs_dir": rel_str(repo_root, runs_dir),
        "selected_run_id": selected_run_id,
        "preset": STUDIO_ACTIVE_PRESET,
        "stack": STUDIO_STACK_ARGS,
        "width": STUDIO_WIDTH,
        "height": STUDIO_HEIGHT,
        "scale": STUDIO_SCALE,
        "theme": STUDIO_THEME,
        "dimensions_px": [sw, sh],
        "elapsed_ms": studio_elapsed_ms,
        "seed_runs": seed_records,
    }))
}

// ============================================================================
// Summary Table Printers
// ============================================================================

fn print_processes_table(entries: &[ProcessRenderRecord]) {
    println!();
    println!(
        "{:<38} {:<12} {:>11} {:>10}",
        "Render", "Dimensions", "Rust Total", "Wall"
    );
    println!("{}", "-".repeat(75));
    for e in entries {
        let label = Path::new(&e.output)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&e.preset);
        let dims = format!("{}x{}", e.dimensions_px[0], e.dimensions_px[1]);
        let rt_s = e
            .timings_ms
            .get("total")
            .map(|v| format!("{v:.1} ms"))
            .unwrap_or_else(|| "n/a".to_string());
        let wall_s = format!("{:.1} ms", e.wall_ms);
        println!("{label:<38} {dims:<12} {rt_s:>11} {wall_s:>10}");
    }
    println!();
}

fn print_primitives_table(recipes: &[RecipeRenderRecord], studio: Option<&Value>) {
    println!();
    println!(
        "{:<28} {:<11} {:>11} {:>10}  Output",
        "Recipe", "Dimensions", "Rust Total", "Wall"
    );
    println!("{}", "-".repeat(102));
    for rec in recipes {
        let dims = format!("{}x{}", rec.dimensions_px[0], rec.dimensions_px[1]);
        let rt_s = rec
            .timings_ms
            .get("total")
            .map(|v| format!("{v:.1} ms"))
            .unwrap_or_else(|| "n/a".to_string());
        let wall_s = format!("{:.1} ms", rec.elapsed_ms);
        println!(
            "{:<28} {:<11} {:>11} {:>10}  {}",
            rec.slug, dims, rt_s, wall_s, rec.output
        );
        println!("{:<28} {:<11} {:>11} {:>10}  {}", "", "loupe", "", "", rec.loupe);
    }
    if let Some(st) = studio {
        let sw = st["dimensions_px"][0].as_u64().unwrap_or(0);
        let sh = st["dimensions_px"][1].as_u64().unwrap_or(0);
        let sdims = format!("{sw}x{sh}");
        let swall = format!("{:.1} ms", st["elapsed_ms"].as_f64().unwrap_or(0.0));
        let spath = st["path"].as_str().unwrap_or("");
        println!("{}", "-".repeat(102));
        println!(
            "{:<28} {:<11} {:>11} {:>10}  {}",
            "studio_stack", sdims, "headless", swall, spath
        );
    }
    println!();
}

// ============================================================================
// Main Orchestration
// ============================================================================

fn ensure_poster(
    repo_root: &Path,
    poster_path: &Path,
    loupe_path: &Path,
    regenerate: bool,
    seed: u64,
) -> Result<[usize; 2]> {
    if regenerate || !poster_path.is_file() {
        let poster_rgb = generate_source_poster(repo_root, poster_path, seed)?;
        let crop_box = extract_loupe_from_rgb(&poster_rgb, loupe_path)?;
        println!(
            "Generated {} ({POSTER_W}x{POSTER_H}, {POSTER_DPI} DPI) and reference loupe {} box={crop_box:?}",
            rel_str(repo_root, poster_path),
            rel_str(repo_root, loupe_path)
        );
        Ok([poster_rgb.w, poster_rgb.h])
    } else {
        if !loupe_path.is_file() {
            let poster_rgb = load_rgb_image(poster_path)?;
            let crop_box = extract_loupe_from_rgb(&poster_rgb, loupe_path)?;
            println!(
                "Extracted reference loupe {} box={crop_box:?}",
                rel_str(repo_root, loupe_path)
            );
            return Ok([poster_rgb.w, poster_rgb.h]);
        }
        let (w, h) = image::image_dimensions(poster_path)
            .with_context(|| format!("reading dimensions of '{}'", poster_path.display()))?;
        Ok([w as usize, h as usize])
    }
}

fn run_processes(
    repo_root: &Path,
    showcase_dir: &Path,
    poster_path: &Path,
    poster_loupe: &Path,
    poster_dims: [usize; 2],
    seed: u64,
) -> Result<()> {
    let mut poster_records = Vec::with_capacity(PROCESS_PRESETS.len());
    for &preset in PROCESS_PRESETS {
        let out_jpg = showcase_dir.join(format!("{preset}.jpg"));
        let loupe_jpg = showcase_dir.join(format!("{preset}_loupe.jpg"));
        let rec = render_preset_case(
            repo_root,
            preset,
            &out_jpg,
            Some(poster_path),
            None,
            false,
            seed,
            Some(&loupe_jpg),
        )?;
        poster_records.push(rec);
    }

    let mut spec_records = Vec::new();
    let spec_one_thing = repo_root.join("examples/specs/one-thing.yaml");
    if spec_one_thing.is_file() {
        for &preset in SPEC_ONE_THING_PRESETS {
            let out_jpg = showcase_dir.join(format!("spec_{preset}.jpg"));
            let rec = render_preset_case(
                repo_root,
                preset,
                &out_jpg,
                None,
                Some(&spec_one_thing),
                true,
                seed,
                None,
            )?;
            spec_records.push(rec);
        }
    }

    let spec_lost_cat = repo_root.join("examples/specs/lost-cat.yaml");
    if spec_lost_cat.is_file() {
        for &preset in SPEC_LOST_CAT_PRESETS {
            let out_jpg = showcase_dir.join(format!("lost_cat_{preset}.jpg"));
            let rec = render_preset_case(
                repo_root,
                preset,
                &out_jpg,
                None,
                Some(&spec_lost_cat),
                true,
                seed,
                None,
            )?;
            spec_records.push(rec);
        }
    }

    let summary = json!({
        "seed": seed,
        "source_poster": {
            "path": rel_str(repo_root, poster_path),
            "loupe": rel_str(repo_root, poster_loupe),
            "dimensions_px": poster_dims,
            "dpi": POSTER_DPI,
        },
        "poster_renders": poster_records.iter().map(ProcessRenderRecord::to_json).collect::<Vec<_>>(),
        "spec_renders": spec_records.iter().map(ProcessRenderRecord::to_json).collect::<Vec<_>>(),
    });

    let timings_path = showcase_dir.join("timings.json");
    write_json_file(&timings_path, &summary)?;

    let mut all_entries = Vec::with_capacity(poster_records.len() + spec_records.len());
    all_entries.extend(poster_records);
    all_entries.extend(spec_records);
    print_processes_table(&all_entries);
    println!("Wrote timing summary to {}", rel_str(repo_root, &timings_path));
    Ok(())
}

fn run_primitives(
    repo_root: &Path,
    primitives_dir: &Path,
    poster_path: &Path,
    poster_dims: [usize; 2],
    args: &Cli,
) -> Result<()> {
    fs::create_dir_all(primitives_dir)
        .with_context(|| format!("creating '{}'", primitives_dir.display()))?;

    // Verify all recipe YAML files exist upfront
    for &(_, rel_recipe) in HYBRID_RECIPES {
        let p = repo_root.join(rel_recipe);
        if !p.is_file() {
            bail!("missing hybrid recipe YAML file: '{}'", p.display());
        }
    }

    let mut recipe_records = Vec::with_capacity(HYBRID_RECIPES.len());
    for &(slug, rel_recipe) in HYBRID_RECIPES {
        let recipe_path = repo_root.join(rel_recipe);
        let out_jpg = primitives_dir.join(format!("{slug}.jpg"));
        let rec = render_recipe_case(
            repo_root,
            slug,
            &recipe_path,
            poster_path,
            &out_jpg,
            args.seed,
        )?;
        recipe_records.push(rec);
    }

    let studio_record = if args.skip_studio {
        None
    } else {
        let studio_bin = if args.studio_bin.is_absolute() {
            args.studio_bin.clone()
        } else {
            repo_root.join(&args.studio_bin)
        };
        if !studio_bin.is_file() {
            let is_custom = args.studio_bin != Path::new(DEFAULT_STUDIO_BIN);
            if is_custom {
                bail!(
                    "Rune Studio binary not found at '{}'. Build it with `cargo build --release --manifest-path studio/Cargo.toml` or pass --skip-studio.",
                    studio_bin.display()
                );
            }
            eprintln!(
                "Note: Rune Studio binary not found at {}; skipping headless studio screenshot (build with `cargo build --release --manifest-path studio/Cargo.toml`).",
                rel_str(repo_root, &studio_bin)
            );
            None
        } else {
            let runs_dir = primitives_dir.join("_studio_runs");
            let screenshot_path = primitives_dir.join("studio_stack.png");
            Some(capture_studio_screenshot(
                repo_root,
                &studio_bin,
                poster_path,
                &runs_dir,
                &screenshot_path,
                args.seed,
            )?)
        }
    };

    let summary = json!({
        "seed": args.seed,
        "source_poster": {
            "path": rel_str(repo_root, poster_path),
            "dimensions_px": poster_dims,
        },
        "recipes": recipe_records.iter().map(RecipeRenderRecord::to_json).collect::<Vec<_>>(),
        "studio_screenshot": studio_record,
    });

    let timings_path = primitives_dir.join("timings.json");
    write_json_file(&timings_path, &summary)?;

    print_primitives_table(&recipe_records, studio_record.as_ref());
    println!("Wrote timing summary to {}", rel_str(repo_root, &timings_path));
    Ok(())
}

fn main() -> Result<()> {
    let args = Cli::parse();
    let repo_root = resolve_repo_root()?;

    let showcase_dir = repo_root.join("benchmarks/out/showcase");
    let primitives_dir = repo_root.join("benchmarks/out/primitives");
    let poster_path = showcase_dir.join("source_poster.png");
    let poster_loupe = showcase_dir.join("source_poster_loupe.jpg");

    fs::create_dir_all(&showcase_dir)
        .with_context(|| format!("creating '{}'", showcase_dir.display()))?;

    let force_poster = args.regenerate_poster || args.only == OnlyMode::Poster;
    let poster_dims = ensure_poster(&repo_root, &poster_path, &poster_loupe, force_poster, args.seed)?;

    if args.only == OnlyMode::Poster {
        return Ok(());
    }

    if matches!(args.only, OnlyMode::All | OnlyMode::Processes) {
        run_processes(
            &repo_root,
            &showcase_dir,
            &poster_path,
            &poster_loupe,
            poster_dims,
            args.seed,
        )?;
    }

    if matches!(args.only, OnlyMode::All | OnlyMode::Primitives) {
        run_primitives(
            &repo_root,
            &primitives_dir,
            &poster_path,
            poster_dims,
            &args,
        )?;
    }

    Ok(())
}
