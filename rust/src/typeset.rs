//! Pure-Rust typesetter and vintage page composer (`ttf-parser` + `tiny-skia`).
//!
//! Zero Chromium, zero Python: loads cached SIL OFL / GUST OpenType & TrueType fonts
//! (including variable `wght`/`wdth` axes), renders crisp anti-aliased glyph outlines
//! and vector rules into ink coverage layers, separates continuous-tone photos & cutouts
//! into `PhotoItem`s for halftoning, and composes both single ad blocks (`mode == "block"`)
//! and full multi-column 1960s publication pages (`mode == "page"`) with seeded period filler.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, bail, Context, Result};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use tiny_skia::{
    BlendMode, Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Rect, Stroke,
    StrokeDash, Transform,
};
use ttf_parser::{Face, OutlineBuilder, Tag};

use crate::img::{
    gaussian_filter_gray, load_rgba_image, percentile, resize_bilinear_gray, resize_cov,
    resize_rgb, rng_for, GrayImg, RgbImg,
};
use crate::model::{data_dir, load_preset, PageArtwork, PhotoItem};
use crate::spec::{load_type_preset, smarten, ImageSpec, Spec, TypePreset};

// ============================================================================
// Public Interface Contract
// ============================================================================

#[derive(Clone, Debug)]
pub struct GeneratedPage {
    pub artwork: PageArtwork,
    pub slot: String,
    pub ad_rect: Option<[i32; 4]>,
}

pub fn generate_direct_artwork(
    art_path: &Path,
    dpi: f32,
    preset_name: &str,
    seed: i64,
) -> Result<GeneratedPage> {
    let (rgb, alpha) = load_rgba_image(art_path)
        .with_context(|| format!("loading artwork {}", art_path.display()))?;
    let aw = rgb.w;
    let ah = rgb.h;
    let mut out = PageArtwork::from_color_image(&rgb, &alpha, dpi);
    out.name = format!("{preset_name}:artwork:{seed}");
    Ok(GeneratedPage {
        artwork: out,
        slot: "artwork".to_string(),
        ad_rect: Some([0, 0, aw as i32, ah as i32]),
    })
}

pub fn generate_artwork(
    preset_name: &str,
    spec: Option<&Spec>,
    artwork_path: Option<&Path>,
    mode: &str, // "page" or "block"
    seed: i64,
    dpi_override: Option<f32>,
    slot_override: Option<&str>,
) -> Result<GeneratedPage> {
    let tp = load_type_preset(preset_name)?;
    let dpi = resolve_dpi(preset_name, &tp, dpi_override);
    let mode_norm = mode.trim().to_ascii_lowercase();
    if mode_norm != "page" && mode_norm != "block" {
        bail!("unknown mode {:?} (expected \"page\" or \"block\")", mode);
    }

    // Resolve external finished artwork path (CLI arg wins, else spec.artwork).
    let resolved_artwork_path: Option<PathBuf> = if let Some(p) = artwork_path {
        Some(p.to_path_buf())
    } else if let Some(sp) = spec {
        sp.artwork.as_ref().map(|rel| sp.resolve(rel))
    } else {
        None
    };

    let geo = Geometry::from_preset(&tp, dpi, true);
    let arche = spec.map(|s| s.archetype.as_str()).unwrap_or("manual");
    let slot = resolve_slot(slot_override, spec, &tp, arche);

    // Block mode with direct external artwork file: load RGBA, split via PageArtwork::from_rgba,
    // and pad all 4 sides by pt2px(18.0, dpi).
    if mode_norm == "block" {
        if let Some(art_path) = resolved_artwork_path.as_deref() {
            return generate_external_artwork_block(&tp, art_path, dpi, &slot, seed);
        }
        let sp = spec.ok_or_else(|| anyhow!("block mode needs a spec or artwork"))?;
        return generate_spec_block(&tp, &geo, sp, &slot, seed);
    }

    // Full page mode.
    generate_full_page(
        &tp,
        &geo,
        spec,
        resolved_artwork_path.as_deref(),
        &slot,
        seed,
    )
}

// ============================================================================
// Units, DPI, Geometry & Slot Resolution
// ============================================================================

#[inline]
fn pt2px(pt: f32, dpi: f32) -> f32 {
    pt * dpi / 72.0
}

fn resolve_dpi(preset_name: &str, tp: &TypePreset, dpi_override: Option<f32>) -> f32 {
    if let Some(d) = dpi_override {
        if d.is_finite() && d > 0.0 {
            return d;
        }
    }
    if let Ok(prm) = load_preset(preset_name) {
        let fitted = prm
            .meta
            .get("fitted")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let has_refs = prm
            .meta
            .get("refstats")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty());
        if fitted && has_refs && prm.page.dpi.is_finite() && prm.page.dpi > 0.0 {
            return prm.page.dpi;
        }
    }
    tp.page.dpi.filter(|&d| d.is_finite() && d > 0.0).unwrap_or(200.0)
}

#[derive(Clone, Debug)]
struct Geometry {
    w: usize,
    h: usize,
    dpi: f32,
    content: [f32; 4], // x0, y0, x1, y1
    cols: usize,
    gutter: f32,
    column_rule_px: f32,
    head_band: Option<[f32; 4]>,
    folio_band: Option<[f32; 4]>,
}

impl Geometry {
    fn from_preset(tp: &TypePreset, dpi: f32, with_furniture: bool) -> Self {
        let w = (tp.page.width_in * dpi).round().max(64.0) as usize;
        let h = (tp.page.height_in * dpi).round().max(64.0) as usize;
        let m = &tp.page.margins_in;
        let x0 = m.left * dpi;
        let mut y0 = m.top * dpi;
        let x1 = (w as f32) - m.right * dpi;
        let mut y1 = (h as f32) - m.bottom * dpi;

        let mut head_band = None;
        let mut folio_band = None;

        if with_furniture {
            if let Some(rh) = tp.typography.get("running_head").and_then(|v| v.as_object()) {
                let sz = json_f32(rh.get("size_pt"), 7.0);
                let bh = pt2px(sz * 2.2, dpi);
                head_band = Some([x0, y0, x1, y0 + bh]);
                y0 += bh + pt2px(6.0, dpi);
            }
            if let Some(fo) = tp.typography.get("folio").and_then(|v| v.as_object()) {
                let sz = json_f32(fo.get("size_pt"), 7.0);
                let bh = pt2px(sz * 2.2, dpi);
                folio_band = Some([x0, y1 - bh, x1, y1]);
                y1 -= bh + pt2px(6.0, dpi);
            }
        }

        let cols = tp.grid.columns.max(1);
        let gutter = pt2px(tp.grid.gutter_pt, dpi);
        let column_rule_px = pt2px(tp.grid.column_rule_pt.max(0.0), dpi);

        Self {
            w,
            h,
            dpi,
            content: [x0, y0, x1.max(x0 + 32.0), y1.max(y0 + 32.0)],
            cols,
            gutter,
            column_rule_px,
            head_band,
            folio_band,
        }
    }

    fn col_w(&self) -> f32 {
        let [x0, _, x1, _] = self.content;
        (x1 - x0 - (self.cols.saturating_sub(1) as f32) * self.gutter) / (self.cols as f32)
    }

    fn col_x(&self, i: usize) -> (f32, f32) {
        let [x0, _, _, _] = self.content;
        let cw = self.col_w();
        let a = x0 + (i as f32) * (cw + self.gutter);
        (a, a + cw)
    }
}

fn slot_default(archetype: &str) -> &'static str {
    match archetype {
        "think-small" | "long-copy" | "headline-only" => "full",
        "small-space" => "small-space",
        "coupon" => "quarter",
        "catalog" => "cell",
        "manual" => "half",
        _ => "half",
    }
}

fn resolve_slot(
    slot_override: Option<&str>,
    spec: Option<&Spec>,
    tp: &TypePreset,
    arche: &str,
) -> String {
    if let Some(s) = slot_override {
        let t = s.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    if let Some(sp) = spec {
        if let Some(s) = sp
            .extra
            .get("slot")
            .or_else(|| sp.typography.get("slot"))
            .and_then(|v| v.as_str())
        {
            if !s.trim().is_empty() {
                return s.trim().to_string();
            }
        }
    }
    if let Some(s) = tp
        .layout
        .get("slots")
        .and_then(|v| v.get(arche))
        .and_then(|v| v.as_str())
    {
        if !s.trim().is_empty() {
            return s.trim().to_string();
        }
    }
    slot_default(arche).to_string()
}

fn slot_rect(
    slot: &str,
    geo: &Geometry,
    tp: &TypePreset,
    rng: &mut ChaCha8Rng,
    height_px: Option<f32>,
) -> Result<[f32; 4]> {
    let [x0, y0, x1, y1] = geo.content;
    let n = geo.cols;
    let outer_right = rng.gen::<f32>() < 0.6;
    match slot {
        "full" => Ok([x0, y0, x1, y1]),
        "half" => Ok([x0, (y0 + y1) * 0.5 + geo.gutter * 0.5, x1, y1]),
        "vertical-half" | "two-thirds" => {
            let frac = if slot == "two-thirds" { 2.0 / 3.0 } else { 0.5 };
            let k = ((n as f32) * frac).round().max(1.0) as usize;
            let k = k.min(n);
            let a = if outer_right { n - k } else { 0 };
            Ok([geo.col_x(a).0, y0, geo.col_x(a + k - 1).1, y1])
        }
        "column" | "third" => {
            let k = if slot == "third" { (n / 3).max(1) } else { 1 };
            let k = k.min(n);
            let a = if outer_right { n - k } else { 0 };
            Ok([geo.col_x(a).0, y0, geo.col_x(a + k - 1).1, y1])
        }
        "quarter" => {
            let k = if n >= 4 { (n / 2).max(1) } else { 1 };
            let k = k.min(n);
            let a = n - k;
            Ok([
                geo.col_x(a).0,
                (y0 + y1) * 0.5 + geo.gutter * 0.5,
                geo.col_x(a + k - 1).1,
                y1,
            ])
        }
        "small-space" => {
            let k = if n >= 6 { (n / 4).max(1) } else { 1 };
            let k = k.min(n);
            let a = if outer_right { n - k } else { 0 };
            let h = height_px.unwrap_or((y1 - y0) * 0.28).min(y1 - y0);
            Ok([geo.col_x(a).0, y1 - h, geo.col_x(a + k - 1).1, y1])
        }
        "cell" => {
            let (gx, gy) = catalog_grid(tp);
            let cw = (x1 - x0 - ((gx - 1) as f32) * geo.gutter) / (gx as f32);
            let ch = (y1 - y0 - ((gy - 1) as f32) * geo.gutter) / (gy as f32);
            let i = rng.gen_range(0..gx);
            let j = rng.gen_range(0..gy);
            let cx0 = x0 + (i as f32) * (cw + geo.gutter);
            let cy0 = y0 + (j as f32) * (ch + geo.gutter);
            Ok([cx0, cy0, cx0 + cw, cy0 + ch])
        }
        other => bail!(
            "unknown slot {:?} (expected full, half, vertical-half, two-thirds, column, third, quarter, small-space, cell)",
            other
        ),
    }
}

fn catalog_grid(tp: &TypePreset) -> (usize, usize) {
    if let Some(arr) = tp.layout.get("catalog_grid").and_then(|v| v.as_array()) {
        if arr.len() >= 2 {
            let gx = arr[0].as_u64().unwrap_or(3).max(1) as usize;
            let gy = arr[1].as_u64().unwrap_or(3).max(1) as usize;
            return (gx, gy);
        }
    }
    (3, 3)
}

// ============================================================================
// Font Registry, Loading & Caching
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct FaceDef {
    family: &'static str,
    repo_dir: &'static str,
    regular: &'static str,
    italic: Option<&'static str>,
    bold: Option<&'static str>,
    bold_italic: Option<&'static str>,
    default_wdth: Option<f32>,
}

const FACES: &[FaceDef] = &[
    FaceDef {
        family: "Libre Caslon Text",
        repo_dir: "librecaslontext",
        regular: "LibreCaslonText[wght].ttf",
        italic: Some("LibreCaslonText-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Libre Caslon Display",
        repo_dir: "librecaslondisplay",
        regular: "LibreCaslonDisplay-Regular.ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "EB Garamond",
        repo_dir: "ebgaramond",
        regular: "EBGaramond[wght].ttf",
        italic: Some("EBGaramond-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Libre Baskerville",
        repo_dir: "librebaskerville",
        regular: "LibreBaskerville[wght].ttf",
        italic: Some("LibreBaskerville-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Libre Bodoni",
        repo_dir: "librebodoni",
        regular: "LibreBodoni[wght].ttf",
        italic: Some("LibreBodoni-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Old Standard",
        repo_dir: "oldstandardtt",
        regular: "OldStandard-Regular.ttf",
        italic: Some("OldStandard-Italic.ttf"),
        bold: Some("OldStandard-Bold.ttf"),
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Besley",
        repo_dir: "besley",
        regular: "Besley[wght].ttf",
        italic: Some("Besley-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Libre Franklin",
        repo_dir: "librefranklin",
        regular: "LibreFranklin[wght].ttf",
        italic: Some("LibreFranklin-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Archivo Narrow",
        repo_dir: "archivonarrow",
        regular: "ArchivoNarrow[wght].ttf",
        italic: Some("ArchivoNarrow-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "League Gothic",
        repo_dir: "leaguegothic",
        regular: "LeagueGothic[wdth].ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Oswald",
        repo_dir: "oswald",
        regular: "Oswald[wght].ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Jost",
        repo_dir: "jost",
        regular: "Jost[wght].ttf",
        italic: Some("Jost-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Courier Prime",
        repo_dir: "courierprime",
        regular: "CourierPrime-Regular.ttf",
        italic: Some("CourierPrime-Italic.ttf"),
        bold: Some("CourierPrime-Bold.ttf"),
        bold_italic: Some("CourierPrime-BoldItalic.ttf"),
        default_wdth: None,
    },
    FaceDef {
        family: "Pinyon Script",
        repo_dir: "pinyonscript",
        regular: "PinyonScript-Regular.ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "News Cycle",
        repo_dir: "newscycle",
        regular: "NewsCycle-Regular.ttf",
        italic: None,
        bold: Some("NewsCycle-Bold.ttf"),
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Merriweather",
        repo_dir: "merriweather",
        regular: "Merriweather[opsz,wdth,wght].ttf",
        italic: Some("Merriweather-Italic[opsz,wdth,wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "PT Serif",
        repo_dir: "ptserif",
        regular: "PT_Serif-Web-Regular.ttf",
        italic: Some("PT_Serif-Web-Italic.ttf"),
        bold: Some("PT_Serif-Web-Bold.ttf"),
        bold_italic: Some("PT_Serif-Web-BoldItalic.ttf"),
        default_wdth: None,
    },
    FaceDef {
        family: "Charis SIL",
        repo_dir: "charissil",
        regular: "CharisSIL-Regular.ttf",
        italic: Some("CharisSIL-Italic.ttf"),
        bold: Some("CharisSIL-Bold.ttf"),
        bold_italic: Some("CharisSIL-BoldItalic.ttf"),
        default_wdth: None,
    },
    FaceDef {
        family: "Source Serif 4",
        repo_dir: "sourceserif4",
        regular: "SourceSerif4[opsz,wght].ttf",
        italic: Some("SourceSerif4-Italic[opsz,wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Domine",
        repo_dir: "domine",
        regular: "Domine[wght].ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Gelasio",
        repo_dir: "gelasio",
        regular: "Gelasio[wght].ttf",
        italic: Some("Gelasio-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "League Spartan",
        repo_dir: "leaguespartan",
        regular: "LeagueSpartan[wght].ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Public Sans",
        repo_dir: "publicsans",
        regular: "PublicSans[wght].ttf",
        italic: Some("PublicSans-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Work Sans",
        repo_dir: "worksans",
        regular: "WorkSans[wght].ttf",
        italic: Some("WorkSans-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Archivo",
        repo_dir: "archivo",
        regular: "Archivo[wdth,wght].ttf",
        italic: Some("Archivo-Italic[wdth,wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Arvo",
        repo_dir: "arvo",
        regular: "Arvo-Regular.ttf",
        italic: Some("Arvo-Italic.ttf"),
        bold: Some("Arvo-Bold.ttf"),
        bold_italic: Some("Arvo-BoldItalic.ttf"),
        default_wdth: None,
    },
    FaceDef {
        family: "Bree Serif",
        repo_dir: "breeserif",
        regular: "BreeSerif-Regular.ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Kameron",
        repo_dir: "kameron",
        regular: "Kameron[wght].ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Josefin Slab",
        repo_dir: "josefinslab",
        regular: "JosefinSlab[wght].ttf",
        italic: Some("JosefinSlab-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Rokkitt",
        repo_dir: "rokkitt",
        regular: "Rokkitt[wght].ttf",
        italic: Some("Rokkitt-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Podkova",
        repo_dir: "podkova",
        regular: "Podkova[wght].ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Bitter",
        repo_dir: "bitter",
        regular: "Bitter[wght].ttf",
        italic: Some("Bitter-Italic[wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "TeX Gyre Schola",
        repo_dir: "texgyreschola",
        regular: "texgyreschola-regular.otf",
        italic: Some("texgyreschola-italic.otf"),
        bold: Some("texgyreschola-bold.otf"),
        bold_italic: Some("texgyreschola-bolditalic.otf"),
        default_wdth: None,
    },
    FaceDef {
        family: "TeX Gyre Bonum",
        repo_dir: "texgyrebonum",
        regular: "texgyrebonum-regular.otf",
        italic: Some("texgyrebonum-italic.otf"),
        bold: Some("texgyrebonum-bold.otf"),
        bold_italic: Some("texgyrebonum-bolditalic.otf"),
        default_wdth: None,
    },
    FaceDef {
        family: "Archivo Gothic",
        repo_dir: "archivo",
        regular: "Archivo[wdth,wght].ttf",
        italic: Some("Archivo-Italic[wdth,wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: Some(88.0),
    },
    FaceDef {
        family: "TeX Gyre Termes",
        repo_dir: "texgyretermes",
        regular: "texgyretermes-regular.otf",
        italic: Some("texgyretermes-italic.otf"),
        bold: Some("texgyretermes-bold.otf"),
        bold_italic: Some("texgyretermes-bolditalic.otf"),
        default_wdth: None,
    },
    FaceDef {
        family: "Archivo Wide",
        repo_dir: "archivo",
        regular: "Archivo[wdth,wght].ttf",
        italic: Some("Archivo-Italic[wdth,wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: Some(112.0),
    },
    FaceDef {
        family: "Anton",
        repo_dir: "anton",
        regular: "Anton-Regular.ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Special Elite",
        repo_dir: "specialelite",
        regular: "SpecialElite-Regular.ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Archivo Condensed",
        repo_dir: "archivo",
        regular: "Archivo[wdth,wght].ttf",
        italic: Some("Archivo-Italic[wdth,wght].ttf"),
        bold: None,
        bold_italic: None,
        default_wdth: Some(78.0),
    },
    FaceDef {
        family: "Archivo Black",
        repo_dir: "archivoblack",
        regular: "ArchivoBlack-Regular.ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
    FaceDef {
        family: "Pathway Gothic One",
        repo_dir: "pathwaygothicone",
        regular: "PathwayGothicOne-Regular.ttf",
        italic: None,
        bold: None,
        bold_italic: None,
        default_wdth: None,
    },
];

fn category_faces(cat: &str) -> (&'static str, &'static str) {
    match cat {
        "oldstyle" => ("Libre Caslon Text", "Libre Caslon Display"),
        "transitional" => ("Libre Baskerville", "Libre Baskerville"),
        "modern" => ("Libre Bodoni", "Libre Bodoni"),
        "clarendon" => ("Besley", "Besley"),
        "grotesque" => ("Libre Franklin", "Libre Franklin"),
        "condensed-gothic" => ("Archivo Narrow", "League Gothic"),
        "geometric" => ("Jost", "Jost"),
        "typewriter" => ("Courier Prime", "Courier Prime"),
        "script" => ("Pinyon Script", "Pinyon Script"),
        _ => ("TeX Gyre Schola", "Libre Caslon Display"),
    }
}

fn find_face_def(family: &str) -> Option<&'static FaceDef> {
    let f = family.trim();
    FACES
        .iter()
        .find(|d| d.family.eq_ignore_ascii_case(f))
}

fn fonts_cache_dirs() -> Vec<PathBuf> {
    crate::fonts::read_cache_dirs()
}

static FONT_BYTES_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Vec<u8>>>>> = OnceLock::new();
static FALLBACK_FONT_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();

fn read_font_bytes_cached(path: &Path) -> Option<Arc<Vec<u8>>> {
    let cache = FONT_BYTES_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(b) = guard.get(path) {
            return Some(Arc::clone(b));
        }
    }
    if !path.is_file() {
        return None;
    }
    let data = std::fs::read(path).ok()?;
    // Validate parseable font face before caching.
    if Face::parse(&data, 0).is_err() {
        return None;
    }
    let arc = Arc::new(data);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(path.to_path_buf(), Arc::clone(&arc));
    }
    Some(arc)
}

fn discover_fallback_font() -> Option<PathBuf> {
    FALLBACK_FONT_PATH
        .get_or_init(|| {
            let cache_roots = fonts_cache_dirs();
            // Prefer TeX Gyre Schola if available in any cache dir (primary first, then legacy).
            for cache_root in &cache_roots {
                let schola = cache_root
                    .join("texgyreschola")
                    .join("texgyreschola-regular.otf");
                if schola.is_file() && read_font_bytes_cached(&schola).is_some() {
                    return Some(schola);
                }
            }
            // Scan any .ttf / .otf in cache dirs (primary first, then legacy).
            for cache_root in &cache_roots {
                if let Ok(dirs) = std::fs::read_dir(cache_root) {
                    let mut subdirs: Vec<PathBuf> = dirs
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.is_dir())
                        .collect();
                    subdirs.sort();
                    for sub in subdirs {
                        if let Ok(files) = std::fs::read_dir(sub) {
                            let mut fs: Vec<PathBuf> = files.flatten().map(|e| e.path()).collect();
                            fs.sort();
                            for f in fs {
                                let ext = f
                                    .extension()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("")
                                    .to_ascii_lowercase();
                                if (ext == "ttf" || ext == "otf")
                                    && f.is_file()
                                    && read_font_bytes_cached(&f).is_some()
                                {
                                    return Some(f);
                                }
                            }
                        }
                    }
                }
            }
            // System fonts fallback (macOS / Linux).
            let sys_candidates = [
                "/System/Library/Fonts/Supplemental/Georgia.ttf",
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/SFNS.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            ];
            for c in sys_candidates {
                let p = PathBuf::from(c);
                if p.is_file() && read_font_bytes_cached(&p).is_some() {
                    return Some(p);
                }
            }
            None
        })
        .clone()
}

#[derive(Clone)]
struct ResolvedFont {
    bytes: Arc<Vec<u8>>,
    weight: f32,
    wdth: Option<f32>,
    synth_italic: bool,
    ascent_ratio: f32,
    cap_height_ratio: f32,
    x_height_ratio: f32,
}

impl ResolvedFont {
    fn load(family: &str, weight: u16, italic: bool) -> Result<Self> {
        let caches = fonts_cache_dirs();
        let def = find_face_def(family).or_else(|| find_face_def("TeX Gyre Schola"));
        let mut chosen_bytes: Option<Arc<Vec<u8>>> = None;
        let mut wdth: Option<f32> = None;
        let mut synth_italic = false;

        if let Some(d) = def {
            wdth = d.default_wdth;
            let want_bold = weight >= 600;
            let mut candidates: Vec<(&str, bool)> = Vec::new();
            if want_bold && italic {
                if let Some(bi) = d.bold_italic {
                    candidates.push((bi, false));
                }
                if let Some(it) = d.italic {
                    candidates.push((it, false));
                }
                if let Some(b) = d.bold {
                    candidates.push((b, true));
                }
                candidates.push((d.regular, true));
            } else if italic {
                if let Some(it) = d.italic {
                    candidates.push((it, false));
                }
                candidates.push((d.regular, true));
            } else if want_bold {
                if let Some(b) = d.bold {
                    candidates.push((b, false));
                }
                candidates.push((d.regular, false));
            } else {
                candidates.push((d.regular, false));
            }

            'outer: for (fname, need_synth_it) in candidates {
                for cache in &caches {
                    let p = cache.join(d.repo_dir).join(fname);
                    if let Some(bytes) = read_font_bytes_cached(&p) {
                        chosen_bytes = Some(bytes);
                        synth_italic = need_synth_it;
                        break 'outer;
                    }
                }
            }
        }

        if chosen_bytes.is_none() {
            // Try TeX Gyre Schola fallback matching style, then generic fallback.
            if let Some(sch) = find_face_def("TeX Gyre Schola") {
                let fname = match (weight >= 600, italic) {
                    (true, true) => sch.bold_italic.unwrap_or(sch.regular),
                    (true, false) => sch.bold.unwrap_or(sch.regular),
                    (false, true) => sch.italic.unwrap_or(sch.regular),
                    (false, false) => sch.regular,
                };
                for cache in &caches {
                    let p = cache.join(sch.repo_dir).join(fname);
                    if let Some(bytes) = read_font_bytes_cached(&p) {
                        chosen_bytes = Some(bytes);
                        wdth = None;
                        synth_italic = false;
                        break;
                    }
                }
            }
        }

        if chosen_bytes.is_none() {
            if let Some(fb) = discover_fallback_font() {
                chosen_bytes = read_font_bytes_cached(&fb);
                wdth = None;
                synth_italic = italic;
            }
        }

        let bytes = chosen_bytes.ok_or_else(|| {
            let searched = caches
                .iter()
                .map(|c| c.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            anyhow!(
                "could not locate font {:?} or any fallback font in {}",
                family,
                searched
            )
        })?;

        let (ascent_ratio, cap_height_ratio, x_height_ratio) = {
            let mut face = Face::parse(&bytes, 0)
                .map_err(|e| anyhow!("failed to parse font {:?}: {:?}", family, e))?;
            apply_variations(&mut face, weight as f32, wdth);
            let upem = face.units_per_em().max(1) as f32;
            let asc = (face.ascender() as f32 / upem).clamp(0.65, 1.05);
            let cap = face
                .capital_height()
                .map(|c| c as f32 / upem)
                .filter(|&v| v > 0.3 && v < 1.1)
                .unwrap_or(0.72);
            let xh = face
                .x_height()
                .map(|x| x as f32 / upem)
                .filter(|&v| v > 0.25 && v < 0.9)
                .unwrap_or(0.48);
            (asc, cap, xh)
        };

        Ok(Self {
            bytes,
            weight: weight as f32,
            wdth,
            synth_italic,
            ascent_ratio,
            cap_height_ratio,
            x_height_ratio,
        })
    }

    fn face(&self) -> Result<Face<'_>> {
        let mut face =
            Face::parse(&self.bytes, 0).map_err(|e| anyhow!("font parse error: {:?}", e))?;
        apply_variations(&mut face, self.weight, self.wdth);
        Ok(face)
    }
}

fn apply_variations(face: &mut Face<'_>, weight: f32, wdth: Option<f32>) {
    if !face.is_variable() {
        return;
    }
    let _ = face.set_variation(Tag::from_bytes(b"wght"), weight.clamp(100.0, 900.0));
    if let Some(w) = wdth {
        let _ = face.set_variation(Tag::from_bytes(b"wdth"), w);
    }
}

struct FontSet {
    regular: ResolvedFont,
    italic: ResolvedFont,
    bold: ResolvedFont,
    bold_italic: ResolvedFont,
}

impl FontSet {
    fn load(
        family: &str,
        weight: u16,
        bold_family: Option<&str>,
        bold_weight: u16,
    ) -> Result<Self> {
        let bf = bold_family
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(family);
        let regular = ResolvedFont::load(family, weight, false)?;
        let italic = ResolvedFont::load(family, weight, true)?;
        let bold = ResolvedFont::load(bf, bold_weight, false)?;
        let bold_italic = ResolvedFont::load(bf, bold_weight, true)?;
        Ok(Self {
            regular,
            italic,
            bold,
            bold_italic,
        })
    }

    fn pick(&self, bold: bool, italic: bool) -> &ResolvedFont {
        match (bold, italic) {
            (false, false) => &self.regular,
            (false, true) => &self.italic,
            (true, false) => &self.bold,
            (true, true) => &self.bold_italic,
        }
    }
}

// ============================================================================
// Vector Glyph Outliner & Canvas
// ============================================================================

struct GlyphOutliner<'a> {
    pb: &'a mut PathBuilder,
    scale: f32,
    ox: f32,
    oy: f32,
    slant: f32,
}

impl GlyphOutliner<'_> {
    #[inline]
    fn pt(&self, x: f32, y: f32) -> (f32, f32) {
        (
            self.ox + (x + y * self.slant) * self.scale,
            self.oy - y * self.scale,
        )
    }
}

impl OutlineBuilder for GlyphOutliner<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        let (px, py) = self.pt(x, y);
        self.pb.move_to(px, py);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let (px, py) = self.pt(x, y);
        self.pb.line_to(px, py);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (qx1, qy1) = self.pt(x1, y1);
        let (qx, qy) = self.pt(x, y);
        self.pb.quad_to(qx1, qy1, qx, qy);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (cx1, cy1) = self.pt(x1, y1);
        let (cx2, cy2) = self.pt(x2, y2);
        let (cx, cy) = self.pt(x, y);
        self.pb.cubic_to(cx1, cy1, cx2, cy2, cx, cy);
    }

    fn close(&mut self) {
        self.pb.close();
    }
}

struct PageCanvas {
    w: usize,
    h: usize,
    pixmap: Pixmap,
    photos: Vec<PhotoItem>,
}

impl PageCanvas {
    fn new(w: usize, h: usize) -> Result<Self> {
        let w = w.max(1);
        let h = h.max(1);
        let pixmap =
            Pixmap::new(w as u32, h as u32).ok_or_else(|| anyhow!("failed to allocate {}x{} pixmap", w, h))?;
        Ok(Self {
            w,
            h,
            pixmap,
            photos: Vec::new(),
        })
    }

    fn ink_paint(knockout: bool) -> Paint<'static> {
        let mut p = Paint::default();
        p.set_color(Color::BLACK);
        p.anti_alias = true;
        p.blend_mode = if knockout {
            BlendMode::DestinationOut
        } else {
            BlendMode::SourceOver
        };
        p
    }

    fn fill_rect(&mut self, x: f32, y: f32, w: f32, h: f32, knockout: bool) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let Some(rect) = Rect::from_xywh(x, y, w, h) else {
            return;
        };
        let paint = Self::ink_paint(knockout);
        if w < 2.0 || h < 2.0 {
            // Avoid tiny-skia 0.11 hairline_aa::fill_dot8 debug_assert!(false) on thin subpixel rects.
            let path = PathBuilder::from_rect(rect);
            self.pixmap
                .fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        } else {
            self.pixmap
                .fill_rect(rect, &paint, Transform::identity(), None);
        }
    }

    fn draw_hline(&mut self, x0: f32, x1: f32, y: f32, thickness: f32) {
        let t = thickness.max(0.75);
        self.fill_rect(x0.min(x1), y - t * 0.5, (x1 - x0).abs(), t, false);
    }

    fn draw_vline(&mut self, x: f32, y0: f32, y1: f32, thickness: f32) {
        let t = thickness.max(0.75);
        self.fill_rect(x - t * 0.5, y0.min(y1), t, (y1 - y0).abs(), false);
    }

    fn stroke_rect(
        &mut self,
        rect: [f32; 4],
        stroke_w: f32,
        radius: f32,
        dash: Option<(f32, f32)>,
    ) {
        let [x, y, w, h] = rect;
        if w <= 1.0 || h <= 1.0 || stroke_w <= 0.0 {
            return;
        }
        let inset = stroke_w * 0.5;
        let rx0 = x + inset;
        let ry0 = y + inset;
        let rw = (w - stroke_w).max(1.0);
        let rh = (h - stroke_w).max(1.0);
        let r = radius.clamp(0.0, (rw.min(rh)) * 0.45);

        let mut pb = PathBuilder::new();
        if r > 0.5 {
            let k = r * 0.552_284_8;
            pb.move_to(rx0 + r, ry0);
            pb.line_to(rx0 + rw - r, ry0);
            pb.cubic_to(rx0 + rw - r + k, ry0, rx0 + rw, ry0 + r - k, rx0 + rw, ry0 + r);
            pb.line_to(rx0 + rw, ry0 + rh - r);
            pb.cubic_to(
                rx0 + rw,
                ry0 + rh - r + k,
                rx0 + rw - r + k,
                ry0 + rh,
                rx0 + rw - r,
                ry0 + rh,
            );
            pb.line_to(rx0 + r, ry0 + rh);
            pb.cubic_to(
                rx0 + r - k,
                ry0 + rh,
                rx0,
                ry0 + rh - r + k,
                rx0,
                ry0 + rh - r,
            );
            pb.line_to(rx0, ry0 + r);
            pb.cubic_to(rx0, ry0 + r - k, rx0 + r - k, ry0, rx0 + r, ry0);
            pb.close();
        } else if let Some(rect) = Rect::from_xywh(rx0, ry0, rw, rh) {
            pb.push_rect(rect);
        }

        let Some(path) = pb.finish() else {
            return;
        };
        let mut stroke = Stroke {
            width: stroke_w.max(0.75),
            line_cap: LineCap::Square,
            line_join: LineJoin::Miter,
            ..Stroke::default()
        };
        if let Some((d, g)) = dash {
            if d > 0.5 && g > 0.5 {
                stroke.dash = StrokeDash::new(vec![d, g], 0.0);
                stroke.line_cap = LineCap::Butt;
            }
        }
        let paint = Self::ink_paint(false);
        self.pixmap
            .stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }

    fn draw_double_rect(&mut self, x: f32, y: f32, w: f32, h: f32, base_w: f32) {
        let outer = (base_w * 1.15).max(1.0);
        let gap = (base_w * 1.4).max(1.5);
        let inner = (base_w * 0.85).max(0.8);
        self.stroke_rect([x, y, w, h], outer, 0.0, None);
        let off = outer + gap;
        if w > 2.0 * off + 4.0 && h > 2.0 * off + 4.0 {
            self.stroke_rect(
                [x + off, y + off, w - 2.0 * off, h - 2.0 * off],
                inner,
                0.0,
                None,
            );
        }
    }

    fn draw_rule_box_with_play(
        &mut self,
        rect: [f32; 4],
        stroke_w: f32,
        play_px: f32,
        rng: &mut ChaCha8Rng,
    ) {
        let [x, y, w, h] = rect;
        let mut j = || (rng.gen::<f32>() * 2.0 - 1.0) * play_px;
        let b = stroke_w.max(0.8);
        self.fill_rect(x + j(), y + j() * 0.3, w - j(), b, false);
        self.fill_rect(x + j(), y + h - b + j() * 0.3, w - j(), b, false);
        self.fill_rect(x + j() * 0.3, y + j(), b, h - j(), false);
        self.fill_rect(x + w - b + j() * 0.3, y + j(), b, h - j(), false);
    }

    fn draw_ornament(&mut self, x: f32, y: f32, w: f32, h: f32, rule_w: f32) {
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let k = (h * 0.42).max(2.0);
        let rw = rule_w.max(0.8);
        let x_left_end = cx - k * 1.8;
        let x_right_start = cx + k * 1.8;
        if x_left_end > x + w * 0.08 {
            self.draw_hline(x + w * 0.08, x_left_end, cy, rw);
            self.draw_hline(x_right_start, x + w * 0.92, cy, rw);
        }
        let mut pb = PathBuilder::new();
        pb.move_to(cx - k, cy);
        pb.line_to(cx, cy - k);
        pb.line_to(cx + k, cy);
        pb.line_to(cx, cy + k);
        pb.close();
        let dot_r = (k * 0.24).max(1.0);
        pb.push_circle(cx - k * 1.45, cy, dot_r);
        pb.push_circle(cx + k * 1.45, cy, dot_r);
        if let Some(path) = pb.finish() {
            let paint = Self::ink_paint(false);
            self.pixmap
                .fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }

    fn draw_starburst(&mut self, cx: f32, cy: f32, diam: f32, label: &str, font: &ResolvedFont) {
        let n = 18usize;
        let r1 = diam * 0.5;
        let r0 = r1 * 0.78;
        let mut pb = PathBuilder::new();
        for i in 0..(2 * n) {
            let ang = std::f32::consts::PI * (i as f32) / (n as f32);
            let r = if i % 2 == 0 { r1 } else { r0 };
            let px = cx + r * ang.cos();
            let py = cy + r * ang.sin();
            if i == 0 {
                pb.move_to(px, py);
            } else {
                pb.line_to(px, py);
            }
        }
        pb.close();
        if let Some(path) = pb.finish() {
            let paint = Self::ink_paint(false);
            self.pixmap
                .fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
        if !label.is_empty() {
            let fs = diam
                * if label.len() <= 4 {
                    0.30
                } else if label.len() <= 6 {
                    0.24
                } else {
                    0.19
                };
            let w = measure_plain_text(font, label, fs, 0.0);
            let tx = cx - w * 0.5;
            let ty = cy + fs * font.cap_height_ratio * 0.5;
            self.draw_plain_text_rotated(font, label, tx, ty, fs, 0.0, true, cx, cy, -8.0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_plain_text_rotated(
        &mut self,
        font: &ResolvedFont,
        text: &str,
        x: f32,
        baseline_y: f32,
        size_px: f32,
        letter_spacing_px: f32,
        knockout: bool,
        pivot_x: f32,
        pivot_y: f32,
        angle_deg: f32,
    ) {
        let Ok(face) = font.face() else {
            return;
        };
        let upem = face.units_per_em().max(1) as f32;
        let scale = size_px / upem;
        let slant = if font.synth_italic { 0.21 } else { 0.0 };
        let mut pb = PathBuilder::new();
        let mut pen_x = x;
        for ch in text.chars() {
            if let Some(gid) = face.glyph_index(ch) {
                let mut outliner = GlyphOutliner {
                    pb: &mut pb,
                    scale,
                    ox: pen_x,
                    oy: baseline_y,
                    slant,
                };
                face.outline_glyph(gid, &mut outliner);
                let adv = face.glyph_hor_advance(gid).unwrap_or(0) as f32 * scale;
                pen_x += adv + letter_spacing_px;
            }
        }
        if let Some(path) = pb.finish() {
            let paint = Self::ink_paint(knockout);
            let xform = if angle_deg.abs() > 1e-3 {
                Transform::from_rotate_at(angle_deg, pivot_x, pivot_y)
            } else {
                Transform::identity()
            };
            self.pixmap
                .fill_path(&path, &paint, FillRule::Winding, xform, None);
        }
    }

    fn blit_line_cut(&mut self, ink: &GrayImg, dx: i32, dy: i32) {
        let data = self.pixmap.data_mut();
        let cw = self.w as i32;
        let ch = self.h as i32;
        for sy in 0..ink.h {
            let py = dy + sy as i32;
            if py < 0 || py >= ch {
                continue;
            }
            let src_row = ink.row(sy);
            let dst_row_off = (py as usize) * self.w;
            for (sx, &v) in src_row.iter().enumerate().take(ink.w) {
                let px = dx + sx as i32;
                if px < 0 || px >= cw {
                    continue;
                }
                if v <= 0.002 {
                    continue;
                }
                let a = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let idx = (dst_row_off + px as usize) * 4;
                if a > data[idx + 3] {
                    data[idx] = 0;
                    data[idx + 1] = 0;
                    data[idx + 2] = 0;
                    data[idx + 3] = a;
                }
            }
        }
    }

    fn to_coverage(&self) -> GrayImg {
        let raw = self.pixmap.data();
        let n = self.w * self.h;
        let mut cov = vec![0.0f32; n];
        const INV255: f32 = 1.0 / 255.0;
        for i in 0..n {
            cov[i] = (raw[i * 4 + 3] as f32) * INV255;
        }
        GrayImg {
            w: self.w,
            h: self.h,
            data: cov,
        }
    }

    fn into_artwork(self, dpi: f32, name: String, reverse: Option<GrayImg>) -> PageArtwork {
        let cov = self.to_coverage();
        let mut art = PageArtwork::blank(self.w, self.h, dpi);
        art.line.insert("K".to_string(), cov);
        art.photo = self.photos;
        art.reverse = reverse;
        art.name = name;
        art
    }
}

// ============================================================================
// Rich Text Layout & Rendering Engine
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Align {
    Left,
    Center,
    Right,
    Justify,
}

#[derive(Clone, Debug)]
struct StyledPiece {
    text: String,
    bold: bool,
    italic: bool,
    small_caps: bool,
}

#[derive(Clone, Debug)]
struct StyledWord {
    pieces: Vec<StyledPiece>,
    width: f32,
}

#[derive(Clone, Debug)]
struct LaidLine {
    words: Vec<StyledWord>,
    width: f32,
    space_w: f32,
    align: Align,
    indent_x: f32,
    gap_before: f32,
    leading: f32,
    size_px: f32,
    letter_spacing_px: f32,
    is_last_of_para: bool,
    is_subhead: bool,
    hanging_prefix: Option<String>,
}

fn parse_inline_segments(raw: &str) -> Vec<Vec<StyledPiece>> {
    // Split on explicit line breaks (`\n` or literal `\\n`).
    let normalized = raw.replace("\\n", "\n");
    normalized
        .split('\n')
        .map(parse_inline_single)
        .collect()
}

fn parse_inline_single(s: &str) -> Vec<StyledPiece> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let len = s.len();
    let mut i = 0usize;
    let mut bold = false;
    let mut italic = false;
    let mut buf = String::new();

    let flush = |out: &mut Vec<StyledPiece>, buf: &mut String, bold: bool, italic: bool| {
        if !buf.is_empty() {
            out.push(StyledPiece {
                text: std::mem::take(buf),
                bold,
                italic,
                small_caps: false,
            });
        }
    };

    while i < len {
        if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'*' {
            flush(&mut out, &mut buf, bold, italic);
            bold = !bold;
            i += 2;
            continue;
        }
        if bytes[i] == b'*' {
            flush(&mut out, &mut buf, bold, italic);
            italic = !italic;
            i += 1;
            continue;
        }
        if s[i..].starts_with("{sc:") {
            if let Some(close_rel) = s[i + 4..].find('}') {
                flush(&mut out, &mut buf, bold, italic);
                let inner = &s[i + 4..i + 4 + close_rel];
                if !inner.is_empty() {
                    out.push(StyledPiece {
                        text: inner.to_string(),
                        bold,
                        italic,
                        small_caps: true,
                    });
                }
                i += 4 + close_rel + 1;
                continue;
            }
        }
        if let Some(ch) = s[i..].chars().next() {
            buf.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    flush(&mut out, &mut buf, bold, italic);
    out
}

fn measure_text_with_face(face: &Face<'_>, text: &str, size_px: f32, ls_px: f32) -> f32 {
    let scale = size_px / (face.units_per_em().max(1) as f32);
    let mut w = 0.0f32;
    let mut count = 0usize;
    for ch in text.chars() {
        if let Some(gid) = face.glyph_index(ch) {
            w += face.glyph_hor_advance(gid).unwrap_or(0) as f32 * scale;
        } else {
            w += size_px * 0.3;
        }
        count += 1;
    }
    if count > 1 {
        w += ls_px * ((count - 1) as f32);
    }
    w
}

fn measure_plain_text(font: &ResolvedFont, text: &str, size_px: f32, ls_px: f32) -> f32 {
    let Ok(face) = font.face() else {
        return text.chars().count() as f32 * size_px * 0.5;
    };
    measure_text_with_face(&face, text, size_px, ls_px)
}

fn space_advance(font: &ResolvedFont, size_px: f32) -> f32 {
    if let Ok(face) = font.face() {
        let scale = size_px / (face.units_per_em().max(1) as f32);
        if let Some(gid) = face.glyph_index(' ') {
            let adv = face.glyph_hor_advance(gid).unwrap_or(0) as f32 * scale;
            if adv > 0.05 * size_px {
                return adv;
            }
        }
    }
    size_px * 0.27
}

fn measure_piece(
    fonts: &FontSet,
    piece: &StyledPiece,
    size_px: f32,
    ls_px: f32,
    force_caps: bool,
) -> f32 {
    let f = fonts.pick(piece.bold, piece.italic);
    if piece.small_caps {
        let sc_size = size_px * 0.78;
        let sc_ls = ls_px + sc_size * 0.05;
        let up = piece.text.to_uppercase();
        measure_plain_text(f, &up, sc_size, sc_ls)
    } else if force_caps {
        let up = piece.text.to_uppercase();
        measure_plain_text(f, &up, size_px, ls_px)
    } else {
        measure_plain_text(f, &piece.text, size_px, ls_px)
    }
}

fn tokenize_styled_words(
    pieces: &[StyledPiece],
    fonts: &FontSet,
    size_px: f32,
    ls_px: f32,
    force_caps: bool,
) -> Vec<StyledWord> {
    let reg_face = fonts.regular.face().ok();
    let it_face = fonts.italic.face().ok();
    let bd_face = fonts.bold.face().ok();
    let bi_face = fonts.bold_italic.face().ok();

    let mut words: Vec<StyledWord> = Vec::new();
    let mut cur: Vec<StyledPiece> = Vec::new();

    let push_word = |words: &mut Vec<StyledWord>, cur: &mut Vec<StyledPiece>| {
        if cur.is_empty() {
            return;
        }
        let mut w = 0.0f32;
        for p in cur.iter() {
            let face_opt = match (p.bold, p.italic) {
                (false, false) => reg_face.as_ref(),
                (false, true) => it_face.as_ref(),
                (true, false) => bd_face.as_ref(),
                (true, true) => bi_face.as_ref(),
            };
            let (eff_sz, eff_ls, txt_cow): (f32, f32, std::borrow::Cow<'_, str>) = if p.small_caps {
                let sc_sz = size_px * 0.78;
                (sc_sz, ls_px + sc_sz * 0.05, std::borrow::Cow::Owned(p.text.to_uppercase()))
            } else if force_caps {
                (size_px, ls_px, std::borrow::Cow::Owned(p.text.to_uppercase()))
            } else {
                (size_px, ls_px, std::borrow::Cow::Borrowed(&p.text))
            };
            w += match face_opt {
                Some(face) => measure_text_with_face(face, &txt_cow, eff_sz, eff_ls),
                None => txt_cow.chars().count() as f32 * eff_sz * 0.5,
            };
        }
        words.push(StyledWord {
            pieces: std::mem::take(cur),
            width: w,
        });
    };

    for piece in pieces {
        let mut seg_buf = String::new();
        for ch in piece.text.chars() {
            if ch.is_whitespace() {
                if !seg_buf.is_empty() {
                    cur.push(StyledPiece {
                        text: std::mem::take(&mut seg_buf),
                        bold: piece.bold,
                        italic: piece.italic,
                        small_caps: piece.small_caps,
                    });
                }
                push_word(&mut words, &mut cur);
            } else {
                seg_buf.push(ch);
            }
        }
        if !seg_buf.is_empty() {
            cur.push(StyledPiece {
                text: seg_buf,
                bold: piece.bold,
                italic: piece.italic,
                small_caps: piece.small_caps,
            });
        }
    }
    push_word(&mut words, &mut cur);
    words
}

fn split_overlong_word(
    word: StyledWord,
    max_w: f32,
    fonts: &FontSet,
    size_px: f32,
    ls_px: f32,
    force_caps: bool,
) -> Vec<StyledWord> {
    if word.width <= max_w || max_w <= size_px * 1.5 {
        return vec![word];
    }
    // Flatten to single style of first piece and break with a hyphen if really wider than column.
    let style = word.pieces.first().cloned().unwrap_or(StyledPiece {
        text: String::new(),
        bold: false,
        italic: false,
        small_caps: false,
    });
    let full: String = word.pieces.iter().map(|p| p.text.as_str()).collect();
    let chars: Vec<char> = full.chars().collect();
    if chars.len() < 4 {
        return vec![word];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = start + 1;
        let mut best_end = end;
        while end <= chars.len() {
            let mut sub: String = chars[start..end].iter().collect();
            if end < chars.len() {
                sub.push('-');
            }
            let sp = StyledPiece {
                text: sub,
                bold: style.bold,
                italic: style.italic,
                small_caps: style.small_caps,
            };
            let w = measure_piece(fonts, &sp, size_px, ls_px, force_caps);
            if w <= max_w || end == start + 1 {
                best_end = end;
                end += 1;
            } else {
                break;
            }
        }
        let mut sub: String = chars[start..best_end].iter().collect();
        if best_end < chars.len() {
            sub.push('-');
        }
        let sp = StyledPiece {
            text: sub,
            bold: style.bold,
            italic: style.italic,
            small_caps: style.small_caps,
        };
        let w = measure_piece(fonts, &sp, size_px, ls_px, force_caps);
        out.push(StyledWord {
            pieces: vec![sp],
            width: w,
        });
        start = best_end;
    }
    out
}

#[derive(Clone, Copy)]
struct WrapParams {
    col_w: f32,
    size_px: f32,
    leading_px: f32,
    letter_spacing_px: f32,
    align: Align,
    indent_px: f32,
    para_gap_px: f32,
    force_caps: bool,
}

#[allow(clippy::too_many_arguments)]
fn wrap_paragraph_into_lines(
    raw: &str,
    fonts: &FontSet,
    p: WrapParams,
    first_line_indent: f32,
    gap_before: f32,
    hanging_prefix: Option<&str>,
    hanging_width: f32,
    is_subhead: bool,
) -> Vec<LaidLine> {
    let segments = parse_inline_segments(raw);
    let sp_w = space_advance(&fonts.regular, p.size_px) + p.letter_spacing_px * 0.5;
    let mut lines: Vec<LaidLine> = Vec::new();
    let mut is_first_line = true;

    for (seg_idx, seg) in segments.iter().enumerate() {
        let raw_words = tokenize_styled_words(seg, fonts, p.size_px, p.letter_spacing_px, p.force_caps);
        if raw_words.is_empty() {
            if seg_idx > 0 {
                lines.push(LaidLine {
                    words: Vec::new(),
                    width: 0.0,
                    space_w: sp_w,
                    align: p.align,
                    indent_x: hanging_width,
                    gap_before: if is_first_line { gap_before } else { 0.0 },
                    leading: p.leading_px,
                    size_px: p.size_px,
                    letter_spacing_px: p.letter_spacing_px,
                    is_last_of_para: true,
                    is_subhead,
                    hanging_prefix: None,
                });
                is_first_line = false;
            }
            continue;
        }

        let mut words: Vec<StyledWord> = Vec::with_capacity(raw_words.len());
        let usable_max = (p.col_w - hanging_width).max(p.size_px * 2.0);
        for w in raw_words {
            if w.width > usable_max {
                words.extend(split_overlong_word(
                    w,
                    usable_max,
                    fonts,
                    p.size_px,
                    p.letter_spacing_px,
                    p.force_caps,
                ));
            } else {
                words.push(w);
            }
        }

        let mut cur_words: Vec<StyledWord> = Vec::new();
        let mut cur_w = 0.0f32;

        for word in words {
            let line_indent = if is_first_line {
                first_line_indent + hanging_width
            } else {
                hanging_width
            };
            let avail = (p.col_w - line_indent).max(p.size_px * 2.0);
            let next_w = if cur_words.is_empty() {
                word.width
            } else {
                cur_w + sp_w + word.width
            };
            if !cur_words.is_empty() && next_w > avail {
                lines.push(LaidLine {
                    words: std::mem::take(&mut cur_words),
                    width: cur_w,
                    space_w: sp_w,
                    align: p.align,
                    indent_x: line_indent,
                    gap_before: if is_first_line { gap_before } else { 0.0 },
                    leading: p.leading_px,
                    size_px: p.size_px,
                    letter_spacing_px: p.letter_spacing_px,
                    is_last_of_para: false,
                    is_subhead,
                    hanging_prefix: if is_first_line {
                        hanging_prefix.map(|s| s.to_string())
                    } else {
                        None
                    },
                });
                is_first_line = false;
                cur_w = word.width;
                cur_words.push(word);
            } else {
                cur_w = next_w;
                cur_words.push(word);
            }
        }

        if !cur_words.is_empty() {
            let line_indent = if is_first_line {
                first_line_indent + hanging_width
            } else {
                hanging_width
            };
            lines.push(LaidLine {
                words: cur_words,
                width: cur_w,
                space_w: sp_w,
                align: p.align,
                indent_x: line_indent,
                gap_before: if is_first_line { gap_before } else { 0.0 },
                leading: p.leading_px,
                size_px: p.size_px,
                letter_spacing_px: p.letter_spacing_px,
                is_last_of_para: true,
                is_subhead,
                hanging_prefix: if is_first_line {
                    hanging_prefix.map(|s| s.to_string())
                } else {
                    None
                },
            });
            is_first_line = false;
        }
    }

    lines
}

fn layout_prose_and_points(
    paragraphs: &[String],
    points: &[String],
    fonts: &FontSet,
    p: WrapParams,
    points_first: bool,
    hanging_em: f32,
) -> Vec<LaidLine> {
    let mut out = Vec::new();
    let mut prev_was_subhead = false;
    let mut had_any = false;

    let add_paras = |out: &mut Vec<LaidLine>,
                     prev_was_subhead: &mut bool,
                     had_any: &mut bool| {
        for para in paragraphs {
            let trimmed = para.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(sub) = trimmed.strip_prefix("## ") {
                let mut sp = p;
                sp.align = Align::Center;
                sp.force_caps = true;
                let sub_text = format!("**{}**", sub.trim());
                let sub_lines = wrap_paragraph_into_lines(
                    &sub_text,
                    fonts,
                    sp,
                    0.0,
                    if *had_any { p.leading_px * 0.5 } else { 0.0 },
                    None,
                    0.0,
                    true,
                );
                out.extend(sub_lines);
                *prev_was_subhead = true;
                *had_any = true;
            } else {
                let indent = if *had_any && !*prev_was_subhead && p.indent_px > 0.0 {
                    p.indent_px
                } else {
                    0.0
                };
                let gap = if !*had_any {
                    0.0
                } else if *prev_was_subhead {
                    p.leading_px * 0.2
                } else if p.indent_px > 0.0 {
                    0.0
                } else {
                    p.para_gap_px.max(p.leading_px * 0.42)
                };
                let ls = wrap_paragraph_into_lines(trimmed, fonts, p, indent, gap, None, 0.0, false);
                out.extend(ls);
                *prev_was_subhead = false;
                *had_any = true;
            }
        }
    };

    let add_points = |out: &mut Vec<LaidLine>,
                      prev_was_subhead: &mut bool,
                      had_any: &mut bool| {
        let hw = if hanging_em > 0.0 {
            p.size_px * hanging_em
        } else {
            0.0
        };
        for (idx, pt) in points.iter().enumerate() {
            let trimmed = pt.trim();
            if trimmed.is_empty() {
                continue;
            }
            let prefix = format!("{}.", idx + 1);
            let gap = if *had_any { p.leading_px * 0.3 } else { 0.0 };
            let ls = if hw > 0.0 {
                wrap_paragraph_into_lines(trimmed, fonts, p, 0.0, gap, Some(&prefix), hw, false)
            } else {
                let combined = format!("**{}** {}", prefix, trimmed);
                wrap_paragraph_into_lines(&combined, fonts, p, 0.0, gap, None, 0.0, false)
            };
            out.extend(ls);
            *prev_was_subhead = false;
            *had_any = true;
        }
    };

    if points_first {
        add_points(&mut out, &mut prev_was_subhead, &mut had_any);
        add_paras(&mut out, &mut prev_was_subhead, &mut had_any);
    } else {
        add_paras(&mut out, &mut prev_was_subhead, &mut had_any);
        add_points(&mut out, &mut prev_was_subhead, &mut had_any);
    }

    out
}

fn lines_total_height(lines: &[LaidLine]) -> f32 {
    let mut h = 0.0f32;
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            h += l.gap_before;
        }
        h += l.leading;
    }
    h
}

/// Partition `lines` into `k` balanced columns minimizing maximum column height via DP.
fn balance_lines_into_columns(lines: &[LaidLine], k: usize) -> Vec<std::ops::Range<usize>> {
    let n = lines.len();
    if k <= 1 || n == 0 {
        return std::iter::once(0..n).collect();
    }
    let k = k.min(n);

    // Prefix heights (gap_before on first line of a column is 0).
    let col_h = |a: usize, b: usize| -> f32 {
        if a >= b {
            return 0.0;
        }
        let mut h = lines[a].leading;
        for line in &lines[(a + 1)..b] {
            h += line.gap_before + line.leading;
        }
        // Slight penalty for ending a column on a subhead.
        if b > a && lines[b - 1].is_subhead {
            h += lines[b - 1].leading * 1.8;
        }
        h
    };

    let inf = f32::INFINITY;
    let mut dp = vec![vec![inf; n + 1]; k + 1];
    let mut split = vec![vec![0usize; n + 1]; k + 1];
    dp[0][0] = 0.0;

    for c in 1..=k {
        for j in 1..=n {
            let mut best = inf;
            let mut best_i = 0usize;
            for (i, &prev) in dp[c - 1].iter().enumerate().take(j).skip(c - 1) {
                if !prev.is_finite() {
                    continue;
                }
                let ch = col_h(i, j);
                let cost = prev.max(ch);
                if cost < best {
                    best = cost;
                    best_i = i;
                }
            }
            dp[c][j] = best;
            split[c][j] = best_i;
        }
    }

    let mut ranges = Vec::with_capacity(k);
    let mut cur = n;
    for c in (1..=k).rev() {
        let prev = split[c][cur];
        ranges.push(prev..cur);
        cur = prev;
    }
    ranges.reverse();
    ranges
}

#[allow(clippy::too_many_arguments)]
fn render_lines(
    canvas: &mut PageCanvas,
    lines: &[LaidLine],
    fonts: &FontSet,
    x: f32,
    y: f32,
    col_w: f32,
    max_y: Option<f32>,
    knockout: bool,
    force_caps: bool,
    jitter_dx: f32,
    jitter_dy: f32,
    mut rng: Option<&mut ChaCha8Rng>,
) -> (f32, usize) {
    let mut cur_y = y;
    let mut drawn = 0usize;

    let reg_face = fonts.regular.face().ok();
    let it_face = fonts.italic.face().ok();
    let bd_face = fonts.bold.face().ok();
    let bi_face = fonts.bold_italic.face().ok();

    for (idx, line) in lines.iter().enumerate() {
        let gap = if idx == 0 { 0.0 } else { line.gap_before };
        if let Some(my) = max_y {
            if cur_y + gap + line.leading * 0.85 > my {
                break;
            }
        }
        cur_y += gap;
        let jx = if jitter_dx > 0.0 {
            if let Some(r) = rng.as_deref_mut() {
                (r.gen::<f32>() * 2.0 - 1.0) * jitter_dx
            } else {
                0.0
            }
        } else {
            0.0
        };
        let jy = if jitter_dy > 0.0 {
            if let Some(r) = rng.as_deref_mut() {
                (r.gen::<f32>() * 2.0 - 1.0) * jitter_dy
            } else {
                0.0
            }
        } else {
            0.0
        };

        let baseline_y = cur_y + line.size_px * fonts.regular.ascent_ratio + jy;
        let mut pb = PathBuilder::new();

        // Optional hanging prefix (e.g., "1." in manual/long-copy).
        if let Some(ref pref) = line.hanging_prefix {
            if let Some(face) = bd_face.as_ref().or(reg_face.as_ref()) {
                let f = &fonts.bold;
                let scale = line.size_px / (face.units_per_em().max(1) as f32);
                let slant = if f.synth_italic { 0.21 } else { 0.0 };
                let mut px = x + jx;
                for ch in pref.chars() {
                    if let Some(gid) = face.glyph_index(ch) {
                        let mut outliner = GlyphOutliner {
                            pb: &mut pb,
                            scale,
                            ox: px,
                            oy: baseline_y,
                            slant,
                        };
                        face.outline_glyph(gid, &mut outliner);
                        px += face.glyph_hor_advance(gid).unwrap_or(0) as f32 * scale;
                    }
                }
            }
        }

        let avail = (col_w - line.indent_x).max(1.0);
        let (start_x, word_gap) = match line.align {
            Align::Left => (x + line.indent_x + jx, line.space_w),
            Align::Center => (
                x + line.indent_x + (avail - line.width).max(0.0) * 0.5 + jx,
                line.space_w,
            ),
            Align::Right => (
                x + line.indent_x + (avail - line.width).max(0.0) + jx,
                line.space_w,
            ),
            Align::Justify => {
                if !line.is_last_of_para && line.words.len() >= 2 {
                    let extra = avail - line.width;
                    let gaps = (line.words.len() - 1) as f32;
                    let add = extra / gaps;
                    if extra > 0.0 && extra < avail * 0.40 && add <= line.space_w * 2.4 {
                        (x + line.indent_x + jx, line.space_w + add)
                    } else {
                        (x + line.indent_x + jx, line.space_w)
                    }
                } else {
                    (x + line.indent_x + jx, line.space_w)
                }
            }
        };

        let mut pen_x = start_x;
        for (wi, word) in line.words.iter().enumerate() {
            if wi > 0 {
                pen_x += word_gap;
            }
            for piece in &word.pieces {
                let (face_opt, fmeta) = match (piece.bold, piece.italic) {
                    (false, false) => (reg_face.as_ref(), &fonts.regular),
                    (false, true) => (it_face.as_ref(), &fonts.italic),
                    (true, false) => (bd_face.as_ref(), &fonts.bold),
                    (true, true) => (bi_face.as_ref(), &fonts.bold_italic),
                };
                let Some(face) = face_opt else {
                    continue;
                };
                let eff_size = if piece.small_caps {
                    line.size_px * 0.78
                } else {
                    line.size_px
                };
                let eff_ls = if piece.small_caps {
                    line.letter_spacing_px + eff_size * 0.05
                } else {
                    line.letter_spacing_px
                };
                let scale = eff_size / (face.units_per_em().max(1) as f32);
                let slant = if fmeta.synth_italic { 0.21 } else { 0.0 };
                let text_cow: std::borrow::Cow<'_, str> =
                    if piece.small_caps || force_caps || line.is_subhead {
                        std::borrow::Cow::Owned(piece.text.to_uppercase())
                    } else {
                        std::borrow::Cow::Borrowed(&piece.text)
                    };
                for ch in text_cow.chars() {
                    if let Some(gid) = face.glyph_index(ch) {
                        let mut outliner = GlyphOutliner {
                            pb: &mut pb,
                            scale,
                            ox: pen_x,
                            oy: baseline_y,
                            slant,
                        };
                        face.outline_glyph(gid, &mut outliner);
                        pen_x += face.glyph_hor_advance(gid).unwrap_or(0) as f32 * scale + eff_ls;
                    } else {
                        pen_x += eff_size * 0.3;
                    }
                }
            }
        }

        if let Some(path) = pb.finish() {
            let paint = PageCanvas::ink_paint(knockout);
            canvas
                .pixmap
                .fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }

        cur_y += line.leading;
        drawn += 1;
    }

    (cur_y, drawn)
}

/// Binary-search headline font size so `text` fits within `max_w` and at most `max_lines`.
#[allow(clippy::too_many_arguments)]
fn fit_headline_size(
    text: &str,
    fonts: &FontSet,
    max_w: f32,
    base_size: f32,
    min_mult: f32,
    max_mult: f32,
    max_lines: usize,
    ls_em: f32,
    caps: bool,
) -> f32 {
    if text.trim().is_empty() || max_w <= 8.0 {
        return base_size;
    }
    let mut lo = (base_size * min_mult).max(6.0);
    let mut hi = (base_size * max_mult).max(lo + 1.0);
    let mut best = lo;
    let segments = parse_inline_segments(text);
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        let ls = mid * ls_em;
        let wp = WrapParams {
            col_w: max_w,
            size_px: mid,
            leading_px: mid * 1.04,
            letter_spacing_px: ls,
            align: Align::Left,
            indent_px: 0.0,
            para_gap_px: 0.0,
            force_caps: caps,
        };
        let lines = wrap_paragraph_into_lines(text, fonts, wp, 0.0, 0.0, None, 0.0, false);
        // Also ensure no single word had to be hyphen-split (unless forced).
        let max_word_w = segments
            .iter()
            .flat_map(|seg| tokenize_styled_words(seg, fonts, mid, ls, caps))
            .map(|w| w.width)
            .fold(0.0f32, f32::max);
        let ok = lines.len() <= max_lines && max_word_w <= max_w + 1.0;
        if ok {
            best = mid;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

// ============================================================================
// Image Preparation (Cutout, Photo, Line Cut)
// ============================================================================

struct PreparedImage {
    is_line: bool,
    rgb: RgbImg,
    alpha: Option<GrayImg>,
    line_ink: Option<GrayImg>,
    aspect: f32,
}

fn prepare_image(
    path: &Path,
    treatment: &str,
    cutout_opt: Option<bool>,
    picture_tone: Option<(f32, f32)>,
) -> Option<PreparedImage> {
    let (rgb, alpha) = load_rgba_image(path).ok()?;
    if rgb.w == 0 || rgb.h == 0 {
        return None;
    }
    let w = rgb.w;
    let h = rgb.h;
    let n = w * h;

    let has_alpha = alpha.min() < 0.98;
    let mut lum = GrayImg::zeros(w, h);
    for i in 0..n {
        let r = rgb.data[i * 3];
        let g = rgb.data[i * 3 + 1];
        let b = rgb.data[i * 3 + 2];
        lum.data[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    }

    if treatment == "line" {
        // Compute crisp black ink coverage for line cuts.
        let mut opaque_lums = Vec::with_capacity(n / 4);
        for i in 0..n {
            if alpha.data[i] > 0.5 {
                opaque_lums.push(lum.data[i]);
            }
        }
        let thr = if !opaque_lums.is_empty() {
            percentile(&opaque_lums, 50.0).clamp(0.35, 0.70)
        } else {
            0.55
        };
        let mut ink = GrayImg::zeros(w, h);
        for i in 0..n {
            ink.data[i] = (((thr + 0.06 - lum.data[i]) / 0.12).clamp(0.0, 1.0)) * alpha.data[i];
        }
        let (x0, y0, x1, y1) = trim_bbox_gray(&ink, 0.02, 2);
        let cropped = crop_gray(&ink, x0, y0, x1, y1);
        let aspect = (cropped.w as f32) / (cropped.h.max(1) as f32);
        return Some(PreparedImage {
            is_line: true,
            rgb: RgbImg::zeros(1, 1),
            alpha: None,
            line_ink: Some(cropped),
            aspect,
        });
    }

    // Continuous-tone photo or cutout.
    let want_cutout = cutout_opt.unwrap_or(treatment == "cutout" || has_alpha);
    let (matte_alpha, auto_matted) = if has_alpha {
        (Some(alpha), false)
    } else if want_cutout {
        match white_border_matte(&lum) {
            Some(ma) => (Some(ma), true),
            None => (None, false),
        }
    } else {
        (None, false)
    };

    // Crop to active matte only when auto-matted (not when input already carried an alpha channel).
    let (mut out_rgb, mut out_alpha) = if auto_matted {
        if let Some(ref ma) = matte_alpha {
            let (x0, y0, x1, y1) =
                trim_bbox_gray(ma, 0.015, ((w.max(h) as f32) * 0.025) as usize + 2);
            (
                crop_rgb(&rgb, x0, y0, x1, y1),
                Some(crop_gray(ma, x0, y0, x1, y1)),
            )
        } else {
            (rgb, None)
        }
    } else {
        (rgb, matte_alpha)
    };

    // Grade contrast subtly (1%..99.5% on opaque pixels) and apply optional picture_tone.
    let ow = out_rgb.w;
    let oh = out_rgb.h;
    let on = ow * oh;
    let mut sample_lums = Vec::with_capacity((on / 4).max(16));
    for i in 0..on {
        let a_ok = out_alpha.as_ref().is_none_or(|a| a.data[i] > 0.85);
        if a_ok {
            let l = 0.299 * out_rgb.data[i * 3]
                + 0.587 * out_rgb.data[i * 3 + 1]
                + 0.114 * out_rgb.data[i * 3 + 2];
            sample_lums.push(l);
        }
    }
    if sample_lums.len() > 64 {
        let lo = percentile(&sample_lums, 1.0);
        let hi = percentile(&sample_lums, 99.5);
        let span = (hi - lo).max(0.05);
        for i in 0..on {
            for c in 0..3 {
                let v = out_rgb.data[i * 3 + c];
                let mut g = (0.05 + ((v - lo) / span) * 0.90).clamp(0.0, 1.0);
                if let Some((gam, lift)) = picture_tone {
                    g = (lift + (1.0 - lift) * g.powf(gam)).clamp(0.0, 1.0);
                }
                out_rgb.data[i * 3 + c] = g;
            }
        }
    } else if let Some((gam, lift)) = picture_tone {
        for v in &mut out_rgb.data {
            *v = (lift + (1.0 - lift) * v.clamp(0.0, 1.0).powf(gam)).clamp(0.0, 1.0);
        }
    }

    // If out_alpha is completely opaque everywhere, drop it to None for efficiency.
    if let Some(ref a) = out_alpha {
        if a.min() > 0.99 {
            out_alpha = None;
        }
    }

    let aspect = (ow as f32) / (oh.max(1) as f32);
    Some(PreparedImage {
        is_line: false,
        rgb: out_rgb,
        alpha: out_alpha,
        line_ink: None,
        aspect,
    })
}

/// Flood-fill near-white background connected to image borders to create a smooth cutout matte.
fn white_border_matte(lum: &GrayImg) -> Option<GrayImg> {
    let w = lum.w;
    let h = lum.h;
    if w < 4 || h < 4 {
        return None;
    }
    // Check if corners are light enough to be a white sweep.
    let k = (w.min(h) / 12).max(2);
    let corner_mean = |x0: usize, y0: usize| -> f32 {
        let mut s = 0.0f32;
        let mut cnt = 0usize;
        for y in y0..(y0 + k).min(h) {
            for x in x0..(x0 + k).min(w) {
                s += lum.get(x, y);
                cnt += 1;
            }
        }
        s / (cnt.max(1) as f32)
    };
    let mut corners = [
        corner_mean(0, 0),
        corner_mean(w - k, 0),
        corner_mean(0, h - k),
        corner_mean(w - k, h - k),
    ];
    corners.sort_by(|a, b| a.total_cmp(b));
    if corners[2] < 0.88 {
        return None;
    }

    let thr = 0.90f32;
    let mut visited = vec![false; w * h];
    let mut q = VecDeque::new();
    for x in 0..w {
        for &y in &[0, h - 1] {
            let idx = y * w + x;
            if lum.data[idx] >= thr && !visited[idx] {
                visited[idx] = true;
                q.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for &x in &[0, w - 1] {
            let idx = y * w + x;
            if lum.data[idx] >= thr && !visited[idx] {
                visited[idx] = true;
                q.push_back((x, y));
            }
        }
    }
    while let Some((cx, cy)) = q.pop_front() {
        let nbrs = [
            (cx.wrapping_sub(1), cy),
            (cx + 1, cy),
            (cx, cy.wrapping_sub(1)),
            (cx, cy + 1),
        ];
        for (nx, ny) in nbrs {
            if nx < w && ny < h {
                let ni = ny * w + nx;
                if !visited[ni] && lum.data[ni] >= thr {
                    visited[ni] = true;
                    q.push_back((nx, ny));
                }
            }
        }
    }

    let mut matte = GrayImg::zeros(w, h);
    let mut fg_count = 0usize;
    for (m, &v) in matte.data.iter_mut().zip(visited.iter()) {
        if !v {
            *m = 1.0;
            fg_count += 1;
        }
    }
    if fg_count < 16 || fg_count == w * h {
        return None;
    }
    Some(gaussian_filter_gray(&matte, 0.7, 0.7, crate::img::BorderMode::Nearest))
}

fn trim_bbox_gray(img: &GrayImg, thr: f32, pad: usize) -> (usize, usize, usize, usize) {
    let mut x0 = img.w;
    let mut y0 = img.h;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    for y in 0..img.h {
        let row = img.row(y);
        for (x, &v) in row.iter().enumerate() {
            if v > thr {
                if x < x0 {
                    x0 = x;
                }
                if y < y0 {
                    y0 = y;
                }
                if x + 1 > x1 {
                    x1 = x + 1;
                }
                if y + 1 > y1 {
                    y1 = y + 1;
                }
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return (0, 0, img.w, img.h);
    }
    (
        x0.saturating_sub(pad),
        y0.saturating_sub(pad),
        (x1 + pad).min(img.w),
        (y1 + pad).min(img.h),
    )
}

fn crop_gray(img: &GrayImg, x0: usize, y0: usize, x1: usize, y1: usize) -> GrayImg {
    let nw = x1.saturating_sub(x0).max(1);
    let nh = y1.saturating_sub(y0).max(1);
    let mut out = GrayImg::zeros(nw, nh);
    for y in 0..nh {
        let sy = (y0 + y).min(img.h - 1);
        let src = img.row(sy);
        let dst = out.row_mut(y);
        for (x, d) in dst.iter_mut().enumerate().take(nw) {
            let sx = (x0 + x).min(img.w - 1);
            *d = src[sx];
        }
    }
    out
}

fn crop_rgb(img: &RgbImg, x0: usize, y0: usize, x1: usize, y1: usize) -> RgbImg {
    let nw = x1.saturating_sub(x0).max(1);
    let nh = y1.saturating_sub(y0).max(1);
    let mut out = RgbImg::zeros(nw, nh);
    for y in 0..nh {
        let sy = (y0 + y).min(img.h - 1);
        for x in 0..nw {
            let sx = (x0 + x).min(img.w - 1);
            out.set(x, y, img.get(sx, sy));
        }
    }
    out
}

fn place_prepared_image(
    canvas: &mut PageCanvas,
    img: &PreparedImage,
    bx: f32,
    by: f32,
    bw: f32,
    bh: f32,
    cover: bool,
) {
    let tw = bw.round().max(1.0) as usize;
    let th = bh.round().max(1.0) as usize;
    if tw < 2 || th < 2 {
        return;
    }

    if img.is_line {
        if let Some(ref ink) = img.line_ink {
            let scale = (bw / ink.w as f32).min(bh / ink.h as f32);
            let rw = (ink.w as f32 * scale).round().max(1.0) as usize;
            let rh = (ink.h as f32 * scale).round().max(1.0) as usize;
            let resized = resize_cov(ink, rw, rh);
            let ox = (bx + (bw - rw as f32) * 0.5).round() as i32;
            let oy = (by + (bh - rh as f32) * 0.5).round() as i32;
            canvas.blit_line_cut(&resized, ox, oy);
        }
        return;
    }

    if cover && img.alpha.is_none() {
        // Center-crop to match target aspect ratio cleanly.
        let src_ar = img.rgb.w as f32 / img.rgb.h.max(1) as f32;
        let dst_ar = tw as f32 / th as f32;
        let (cx0, cy0, cx1, cy1) = if src_ar > dst_ar {
            let cw = ((img.rgb.h as f32) * dst_ar).round().max(1.0) as usize;
            let x0 = img.rgb.w.saturating_sub(cw) / 2;
            (x0, 0, (x0 + cw).min(img.rgb.w), img.rgb.h)
        } else {
            let ch = ((img.rgb.w as f32) / dst_ar).round().max(1.0) as usize;
            let y0 = img.rgb.h.saturating_sub(ch) / 2;
            (0, y0, img.rgb.w, (y0 + ch).min(img.rgb.h))
        };
        let cropped = crop_rgb(&img.rgb, cx0, cy0, cx1, cy1);
        let resized = resize_rgb(&cropped, tw, th);
        canvas.photos.push(PhotoItem {
            image: resized,
            box_px: [bx.round(), by.round(), tw as f32, th as f32],
            ink: None,
            alpha: None,
        });
    } else {
        // Contain proportionally inside (bx, by, bw, bh), centered.
        let scale = (bw / img.rgb.w as f32).min(bh / img.rgb.h as f32);
        let rw = (img.rgb.w as f32 * scale).round().max(1.0) as usize;
        let rh = (img.rgb.h as f32 * scale).round().max(1.0) as usize;
        let resized_rgb = resize_rgb(&img.rgb, rw, rh);
        let resized_alpha = img.alpha.as_ref().map(|a| resize_cov(a, rw, rh));
        let ox = (bx + (bw - rw as f32) * 0.5).round();
        let oy = (by + (bh - rh as f32) * 0.5).round();
        canvas.photos.push(PhotoItem {
            image: resized_rgb,
            box_px: [ox, oy, rw as f32, rh as f32],
            ink: None,
            alpha: resized_alpha,
        });
    }
}

// ============================================================================
// Role Typography Extraction
// ============================================================================

#[derive(Clone, Debug)]
struct RoleTypo {
    body_font: String,
    display_font: String,
    bold_font: Option<String>,
    caption_font: String,
    caption_weight: u16,
    caption_italic: bool,
    body_size: f32,
    leading: f32,
    body_weight: u16,
    head_weight: u16,
    bold_weight: u16,
    head_sizes_px: Vec<f32>,
    head_caps: bool,
    justify: bool,
    indent_px: f32,
    letter_spacing_em: f32,
    rule_px: f32,
    box_rule_px: f32,
    box_rounded: bool,
    dash_px: (f32, f32),
    rule_play_px: f32,
    line_dx_px: f32,
    line_dy_px: f32,
    picture_tone: Option<(f32, f32)>,
}

fn json_f32(v: Option<&serde_json::Value>, default: f32) -> f32 {
    v.and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(default)
}

fn json_u16(v: Option<&serde_json::Value>, default: u16) -> u16 {
    v.and_then(|x| x.as_u64()).map(|x| x as u16).unwrap_or(default)
}

fn json_str(v: Option<&serde_json::Value>) -> Option<&str> {
    v.and_then(|x| x.as_str()).filter(|s| !s.trim().is_empty())
}

fn parse_em_value(v: Option<&serde_json::Value>) -> f32 {
    match v {
        Some(serde_json::Value::Number(n)) => n.as_f64().unwrap_or(0.0) as f32,
        Some(serde_json::Value::String(s)) => s
            .trim()
            .trim_end_matches("em")
            .trim()
            .parse::<f32>()
            .unwrap_or(0.0),
        _ => 0.0,
    }
}

fn role_typo(tp: &TypePreset, role: &str, dpi: f32) -> RoleTypo {
    let ty = &tp.typography;
    let body = ty.get("body");
    let r = ty.get(role).filter(|v| v.is_object()).or(body);
    let head = ty.get("headline");
    let rules = ty.get("rules");
    let cap = ty.get("caption");
    let irreg = ty.get("irregularity");

    let cat = json_str(r.and_then(|o| o.get("category")))
        .or_else(|| json_str(body.and_then(|o| o.get("category"))))
        .unwrap_or("oldstyle");
    let (cat_body, cat_disp) = category_faces(cat);

    let body_font = json_str(r.and_then(|o| o.get("font")))
        .or_else(|| json_str(r.and_then(|o| o.get("body_font"))))
        .or_else(|| json_str(body.and_then(|o| o.get("font"))))
        .unwrap_or(cat_body)
        .to_string();
    let display_font = json_str(r.and_then(|o| o.get("display_font")))
        .or_else(|| json_str(head.and_then(|o| o.get("font"))))
        .unwrap_or(cat_disp)
        .to_string();

    let size_pt = json_f32(
        r.and_then(|o| o.get("size_pt"))
            .or_else(|| body.and_then(|o| o.get("size_pt"))),
        9.0,
    );
    let leading_pt = json_f32(
        r.and_then(|o| o.get("leading_pt"))
            .or_else(|| body.and_then(|o| o.get("leading_pt"))),
        size_pt * 1.2,
    );
    let body_size = pt2px(size_pt, dpi);
    let leading = pt2px(leading_pt, dpi).max(body_size * 1.03);

    let body_weight = json_u16(
        r.and_then(|o| o.get("weight"))
            .or_else(|| body.and_then(|o| o.get("weight"))),
        400,
    );
    let head_weight = json_u16(
        r.and_then(|o| o.get("head_weight"))
            .or_else(|| head.and_then(|o| o.get("weight"))),
        700,
    );

    let head_sizes_px: Vec<f32> = r
        .and_then(|o| o.get("head_sizes_pt"))
        .or_else(|| head.and_then(|o| o.get("sizes_pt")))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_f64())
                .map(|pt| pt2px(pt as f32, dpi))
                .collect()
        })
        .unwrap_or_default();

    let head_caps = r
        .and_then(|o| o.get("head_caps"))
        .or_else(|| head.and_then(|o| o.get("caps")))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let just_str = json_str(r.and_then(|o| o.get("justification")))
        .or_else(|| json_str(body.and_then(|o| o.get("justification"))))
        .unwrap_or("justified");
    let justify = matches!(just_str, "justified" | "justify");

    let indent_em = json_f32(
        r.and_then(|o| o.get("indent_em"))
            .or_else(|| body.and_then(|o| o.get("indent_em"))),
        1.0,
    );
    let indent_px = pt2px(indent_em * size_pt, dpi);

    let letter_spacing_em = parse_em_value(
        r.and_then(|o| o.get("letter_spacing"))
            .or_else(|| body.and_then(|o| o.get("letter_spacing"))),
    );

    let rule_px = pt2px(json_f32(rules.and_then(|o| o.get("weight_pt")), 0.5), dpi).max(0.8);
    let box_rule_px = pt2px(
        json_f32(
            r.and_then(|o| o.get("box_rule_pt"))
                .or_else(|| rules.and_then(|o| o.get("box_pt"))),
            0.8,
        ),
        dpi,
    )
    .max(1.0);
    let corner_str = json_str(r.and_then(|o| o.get("corner")))
        .or_else(|| json_str(rules.and_then(|o| o.get("corner"))))
        .unwrap_or("square");
    let box_rounded = corner_str.eq_ignore_ascii_case("rounded");

    let dash_px = rules
        .and_then(|o| o.get("dash_pt"))
        .and_then(|v| v.as_array())
        .filter(|a| a.len() >= 2)
        .map(|a| {
            (
                pt2px(a[0].as_f64().unwrap_or(3.0) as f32, dpi).max(2.0),
                pt2px(a[1].as_f64().unwrap_or(2.0) as f32, dpi).max(1.5),
            )
        })
        .unwrap_or((pt2px(3.0, dpi).max(2.5), pt2px(2.0, dpi).max(2.0)));

    let rule_play_px = pt2px(json_f32(irreg.and_then(|o| o.get("rule_play_pt")), 0.0), dpi);
    let line_dx_px = pt2px(json_f32(irreg.and_then(|o| o.get("line_dx_pt")), 0.0), dpi);
    let line_dy_px = pt2px(json_f32(irreg.and_then(|o| o.get("line_dy_pt")), 0.0), dpi);

    let caption_font = json_str(cap.and_then(|o| o.get("font")))
        .unwrap_or(&body_font)
        .to_string();
    let caption_weight = json_u16(cap.and_then(|o| o.get("weight")), 400);
    let caption_italic = cap
        .and_then(|o| o.get("italic"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let picture_tone = ty
        .get("picture_tone")
        .and_then(|v| v.as_object())
        .map(|o| (json_f32(o.get("gamma"), 1.0), json_f32(o.get("lift"), 0.0)));

    RoleTypo {
        body_font,
        display_font,
        bold_font: None,
        caption_font,
        caption_weight,
        caption_italic,
        body_size,
        leading,
        body_weight,
        head_weight,
        bold_weight: 700,
        head_sizes_px,
        head_caps,
        justify,
        indent_px,
        letter_spacing_em,
        rule_px,
        box_rule_px,
        box_rounded,
        dash_px,
        rule_play_px,
        line_dx_px,
        line_dy_px,
        picture_tone,
    }
}

fn apply_spec_typography(base: &RoleTypo, tp: &TypePreset, spec: &Spec) -> RoleTypo {
    let mut rt = base.clone();
    // Apply preset's by_archetype overrides first (spec overrides win on top).
    let by_arch = tp
        .typography
        .get("by_archetype")
        .and_then(|v| v.get(&spec.archetype))
        .and_then(|v| v.as_object());
    let spec_ty = spec.typography.as_object();

    let get_val = |k: &str| -> Option<&serde_json::Value> {
        spec_ty
            .and_then(|o| o.get(k))
            .filter(|v| !v.is_null())
            .or_else(|| by_arch.and_then(|o| o.get(k)).filter(|v| !v.is_null()))
    };

    if let Some(bf) = json_str(get_val("body_font").or_else(|| get_val("font"))) {
        rt.body_font = bf.to_string();
    }
    if let Some(df) = json_str(get_val("display_font")) {
        rt.display_font = df.to_string();
    }
    if let Some(bof) = json_str(get_val("bold_font")) {
        rt.bold_font = Some(bof.to_string());
    }
    if let Some(bw) = get_val("body_weight").and_then(|v| v.as_u64()) {
        rt.body_weight = bw as u16;
    }
    if let Some(hw) = get_val("head_weight").and_then(|v| v.as_u64()) {
        rt.head_weight = hw as u16;
    }
    if let Some(bw) = get_val("bold_weight").and_then(|v| v.as_u64()) {
        rt.bold_weight = bw as u16;
    }
    if let Some(hc) = get_val("head_caps").and_then(|v| v.as_bool()) {
        rt.head_caps = hc;
    }
    if let Some(bsc) = get_val("body_scale").and_then(|v| v.as_f64()) {
        let s = (bsc as f32).clamp(0.65, 1.5);
        rt.body_size *= s;
        rt.leading *= s;
    }
    if let Some(jus) = json_str(get_val("justification")) {
        rt.justify = matches!(jus, "justified" | "justify");
    }
    if let Some(ls) = get_val("letter_spacing") {
        rt.letter_spacing_em = parse_em_value(Some(ls));
    }
    rt
}

// ============================================================================
// Ad & Block Renderers
// ============================================================================

/// Render a `Spec` inside `(x, y, w, h)` on `canvas`.
/// If `measure_only` is true, renders nothing (or computes exact content height) and returns
/// the natural content height needed.
fn render_ad_spec(
    canvas: &mut PageCanvas,
    spec: &Spec,
    tp: &TypePreset,
    geo: &Geometry,
    role: &str,
    rect: [f32; 4],
    rng: &mut ChaCha8Rng,
) -> Result<f32> {
    let base_rt = role_typo(tp, role, geo.dpi);
    let rt = apply_spec_typography(&base_rt, tp, spec);
    let [x, y, x1, y1] = rect;
    let w = (x1 - x).max(16.0);
    let h = (y1 - y).max(16.0);

    match spec.archetype.as_str() {
        "think-small" => render_think_small(canvas, spec, &rt, geo, [x, y, w, h], rng),
        "small-space" => render_small_space(canvas, spec, &rt, [x, y, w, h], rng, false),
        "long-copy" => render_long_copy(canvas, spec, &rt, geo, [x, y, w, h], rng),
        "headline-only" => render_headline_only(canvas, spec, &rt, x, y, w, h),
        "coupon" => render_coupon(canvas, spec, &rt, x, y, w, h),
        "manual" => render_manual(canvas, spec, &rt, geo, [x, y, w, h], rng),
        "catalog" => render_catalog_cell(canvas, spec, &rt, x, y, w, h),
        _ => render_long_copy(canvas, spec, &rt, geo, [x, y, w, h], rng),
    }
}

fn measure_small_space_height(
    spec: &Spec,
    tp: &TypePreset,
    geo: &Geometry,
    role: &str,
    w: f32,
    max_h: f32,
    rng: &mut ChaCha8Rng,
) -> Result<f32> {
    let base_rt = role_typo(tp, role, geo.dpi);
    let rt = apply_spec_typography(&base_rt, tp, spec);
    let mut dummy = PageCanvas::new(1, 1)?;
    render_small_space(&mut dummy, spec, &rt, [0.0, 0.0, w, max_h], rng, true)
}

// ----------------------------------------------------------------------------
// 1. think-small (product high in generous white, flush head, 3 cols, markbox)
// ----------------------------------------------------------------------------
fn render_think_small(
    canvas: &mut PageCanvas,
    spec: &Spec,
    rt: &RoleTypo,
    geo: &Geometry,
    rect: [f32; 4],
    rng: &mut ChaCha8Rng,
) -> Result<f32> {
    let [x, y, w, h] = rect;
    let body_fonts = FontSet::load(
        &rt.body_font,
        rt.body_weight,
        rt.bold_font.as_deref(),
        rt.bold_weight,
    )?;
    let disp_fonts = FontSet::load(&rt.display_font, rt.head_weight, None, rt.head_weight)?;

    let side = w * 0.085;
    let top_pad = h * 0.06;
    let bot_pad = h * 0.075;
    let inner_x = x + side;
    let inner_w = (w - 2.0 * side).max(32.0);
    let inner_top = y + top_pad;
    let inner_bot = y + h - bot_pad;

    let head_scale = spec
        .typography
        .get("head_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let body_cap = rt.body_size * body_fonts.regular.cap_height_ratio;
    let mut head_size = (body_cap * 3.0 / disp_fonts.regular.cap_height_ratio) * head_scale;
    if let Some(first_hs) = rt.head_sizes_px.first() {
        let ratio = (*first_hs * disp_fonts.regular.cap_height_ratio) / body_cap.max(1.0);
        if (1.8..=6.0).contains(&ratio) {
            head_size = *first_hs * head_scale;
        }
    }
    head_size = fit_headline_size(
        &spec.headline,
        &disp_fonts,
        inner_w,
        head_size,
        0.7,
        1.0,
        2,
        0.0,
        rt.head_caps,
    );

    // Determine column count (3 balanced columns by default for think-small).
    let gutter = geo.gutter.clamp(rt.body_size * 0.8, rt.body_size * 2.4);
    let req_cols = spec
        .typography
        .get("columns")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .or_else(|| spec.columns.as_ref().map(Vec::len))
        .unwrap_or(3);
    let mut ncols = req_cols.clamp(1, 4);
    let body_xh = rt.body_size * body_fonts.regular.x_height_ratio;
    while ncols > 1 && (inner_w - ((ncols - 1) as f32) * gutter) / (ncols as f32) < 11.5 * body_xh {
        ncols -= 1;
    }
    let col_w = (inner_w - ((ncols - 1) as f32) * gutter) / (ncols as f32);

    // Pre-lay out kicker, headline, subhead, body columns, signoff, mark to measure exact foot height.
    let kicker_size = rt.body_size * 0.95;
    let kicker_lines = if !spec.kicker.is_empty() {
        wrap_paragraph_into_lines(
            &spec.kicker,
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: kicker_size,
                leading_px: kicker_size * 1.2,
                letter_spacing_px: kicker_size * 0.14,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: true,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        )
    } else {
        Vec::new()
    };

    let head_lines = if !spec.headline.is_empty() {
        wrap_paragraph_into_lines(
            &spec.headline,
            &disp_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: head_size,
                leading_px: head_size * 1.04,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: rt.head_caps,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        )
    } else {
        Vec::new()
    };

    let sub_size = rt.body_size * 1.3;
    let sub_lines = if !spec.subhead.is_empty() {
        wrap_paragraph_into_lines(
            &format!("*{}*", spec.subhead),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: sub_size,
                leading_px: sub_size * 1.18,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        )
    } else {
        Vec::new()
    };

    let body_align = if spec
        .typography
        .get("justification")
        .and_then(|v| v.as_str())
        .is_some_and(|s| matches!(s, "justified" | "justify"))
    {
        Align::Justify
    } else {
        Align::Left
    };
    let body_wp = WrapParams {
        col_w,
        size_px: rt.body_size,
        leading_px: rt.leading,
        letter_spacing_px: rt.body_size * rt.letter_spacing_em,
        align: body_align,
        indent_px: 0.0,
        para_gap_px: rt.leading * 0.45,
        force_caps: false,
    };

    let col_blocks: Vec<Vec<LaidLine>> = if let Some(ref explicit_cols) = spec.columns {
        explicit_cols
            .iter()
            .take(ncols)
            .map(|c| layout_prose_and_points(c, &[], &body_fonts, body_wp, false, 0.0))
            .collect()
    } else {
        let all_lines =
            layout_prose_and_points(&spec.paragraphs, &spec.points, &body_fonts, body_wp, false, 0.0);
        let ranges = balance_lines_into_columns(&all_lines, ncols);
        ranges.into_iter().map(|r| all_lines[r].to_vec()).collect()
    };

    let body_h = col_blocks
        .iter()
        .map(|ls| lines_total_height(ls))
        .fold(0.0f32, f32::max);

    let sign_lines = if !spec.signoff.is_empty() {
        wrap_paragraph_into_lines(
            &format!("*{}*", spec.signoff),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Right,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        )
    } else {
        Vec::new()
    };

    let mark_size = rt.body_size * 0.95;
    let mark_h = if !spec.mark.is_empty() {
        mark_size * 2.05
    } else {
        0.0
    };

    let mut foot_h = 0.0f32;
    if !kicker_lines.is_empty() {
        foot_h += lines_total_height(&kicker_lines) + rt.leading * 0.3;
    }
    if !head_lines.is_empty() {
        foot_h += lines_total_height(&head_lines) + rt.leading * 1.15;
    }
    if !sub_lines.is_empty() {
        foot_h += lines_total_height(&sub_lines) + rt.leading * 0.9;
    }
    foot_h += body_h;
    if !sign_lines.is_empty() {
        foot_h += rt.leading * 0.6 + lines_total_height(&sign_lines);
    }
    if mark_h > 0.0 {
        foot_h += rt.leading * 1.1 + mark_h;
    }

    let foot_top = (inner_bot - foot_h).max(inner_top + h * 0.22);

    // Upper white region: product image centered cleanly.
    if let Some(ref img_spec) = spec.image {
        let img_path = spec.resolve(&img_spec.file);
        if let Some(prep) = prepare_image(
            &img_path,
            &img_spec.treatment,
            img_spec.cutout.or(Some(true)),
            rt.picture_tone,
        ) {
            let pic_avail_top = inner_top + h * 0.03;
            let pic_avail_bot = (foot_top - rt.leading * 2.0).max(pic_avail_top + 24.0);
            let avail_h = (pic_avail_bot - pic_avail_top).max(24.0);
            let img_scale = img_spec.scale.unwrap_or(1.0).clamp(0.25, 2.2);
            let n = img_spec.repeat.max(1);
            let gap_px = w * 0.14;
            let base_w = w * 0.36 * img_scale;
            let mut target_h = (base_w / prep.aspect.max(0.08)).min(h * 0.36);
            if n > 1 {
                target_h *= 0.8;
            }
            target_h = target_h.min(avail_h);
            let mut target_w = target_h * prep.aspect;
            let max_each_w = (inner_w - ((n - 1) as f32) * gap_px) / (n as f32);
            if target_w > max_each_w {
                target_w = max_each_w;
                target_h = target_w / prep.aspect.max(0.08);
            }
            let total_row_w = (n as f32) * target_w + ((n - 1) as f32) * gap_px;
            let start_x = x + (w - total_row_w) * 0.5;
            let pic_y = pic_avail_top + (avail_h - target_h) * 0.5;
            for i in 0..n {
                let px = start_x + (i as f32) * (target_w + gap_px);
                place_prepared_image(canvas, &prep, px, pic_y, target_w, target_h, false);
                if let Some(ref caps) = img_spec.captions {
                    if let Some(cap_txt) = caps.get(i).filter(|s| !s.trim().is_empty()) {
                        let cl = wrap_paragraph_into_lines(
                            cap_txt,
                            &body_fonts,
                            WrapParams {
                                col_w: target_w + gap_px * 0.5,
                                size_px: rt.body_size * 0.9,
                                leading_px: rt.leading * 0.95,
                                letter_spacing_px: rt.body_size * 0.10,
                                align: Align::Center,
                                indent_px: 0.0,
                                para_gap_px: 0.0,
                                force_caps: false,
                            },
                            0.0,
                            0.0,
                            None,
                            0.0,
                            false,
                        );
                        render_lines(
                            canvas,
                            &cl,
                            &body_fonts,
                            px - gap_px * 0.25,
                            pic_y + target_h + rt.leading * 0.6,
                            target_w + gap_px * 0.5,
                            Some(foot_top),
                            false,
                            false,
                            0.0,
                            0.0,
                            None,
                        );
                    }
                }
            }
        }
    }

    // Draw foot block: kicker, headline, subhead, balanced columns, signoff, boxed mark.
    let mut cy = foot_top;
    if !kicker_lines.is_empty() {
        let (ny, _) = render_lines(
            canvas,
            &kicker_lines,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(inner_bot),
            false,
            true,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 0.3;
    }
    if !head_lines.is_empty() {
        let (ny, _) = render_lines(
            canvas,
            &head_lines,
            &disp_fonts,
            inner_x,
            cy,
            inner_w,
            Some(inner_bot),
            false,
            rt.head_caps,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 1.15;
    }
    if !sub_lines.is_empty() {
        let (ny, _) = render_lines(
            canvas,
            &sub_lines,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(inner_bot),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 0.9;
    }

    let mut max_col_bot = cy;
    for (ci, lines) in col_blocks.iter().enumerate() {
        let cx = inner_x + (ci as f32) * (col_w + gutter);
        let (bot, _) = render_lines(
            canvas,
            lines,
            &body_fonts,
            cx,
            cy,
            col_w,
            Some(inner_bot),
            false,
            false,
            rt.line_dx_px,
            rt.line_dy_px,
            Some(rng),
        );
        if bot > max_col_bot {
            max_col_bot = bot;
        }
    }
    cy = max_col_bot;

    if !sign_lines.is_empty() {
        cy += rt.leading * 0.6;
        let (ny, _) = render_lines(
            canvas,
            &sign_lines,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(inner_bot),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny;
    }

    if !spec.mark.is_empty() {
        cy += rt.leading * 1.1;
        draw_mark(
            canvas,
            &spec.mark,
            &disp_fonts,
            [inner_x + inner_w, cy],
            mark_size,
            Some((rt.box_rule_px * 0.85).max(1.0)),
            Align::Right,
        );
    }

    Ok(h)
}

fn draw_mark(
    canvas: &mut PageCanvas,
    mark: &str,
    disp_fonts: &FontSet,
    pos: [f32; 2],
    mark_size: f32,
    box_border: Option<f32>,
    align: Align,
) -> f32 {
    let [anchor_x, y] = pos;
    let up = mark.trim().to_uppercase();
    if up.is_empty() {
        return 0.0;
    }
    let ls = mark_size * 0.28;
    let tw = measure_plain_text(&disp_fonts.bold, &up, mark_size, ls);
    let pad_x = if box_border.is_some() { mark_size * 0.52 } else { 0.0 };
    let pad_y = if box_border.is_some() { mark_size * 0.45 } else { 0.0 };
    let box_w = tw + 2.0 * pad_x;
    let cap_h = mark_size * disp_fonts.bold.cap_height_ratio;
    let box_h = cap_h + 2.0 * pad_y;

    let bx = match align {
        Align::Right => anchor_x - box_w,
        Align::Center => anchor_x - box_w * 0.5,
        _ => anchor_x,
    };
    if let Some(border_w) = box_border {
        canvas.stroke_rect([bx, y, box_w, box_h], border_w, 0.0, None);
    }
    let tx = bx + pad_x;
    let baseline = y + pad_y + cap_h;
    canvas.draw_plain_text_rotated(
        &disp_fonts.bold,
        &up,
        tx,
        baseline,
        mark_size,
        ls,
        false,
        tx,
        baseline,
        0.0,
    );
    box_h
}

// ----------------------------------------------------------------------------
// 2. small-space (tight bordered ad, period templates, optional line cut/photo)
// ----------------------------------------------------------------------------
fn extract_price_badge(spec: &Spec) -> String {
    let mut joined = spec.headline.clone();
    for p in &spec.paragraphs {
        joined.push(' ');
        joined.push_str(p);
    }
    if let Some(off) = spec
        .extra
        .get("offer")
        .or_else(|| spec.typography.get("offer"))
        .and_then(|v| v.as_str())
    {
        joined.push(' ');
        joined.push_str(off);
    }
    // Look for $N.NN, $N, or NNc / NN¢.
    for tok in joined.split_whitespace() {
        let clean = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '$' && c != '.' && c != '¢');
        if clean.starts_with('$') && clean.len() >= 2 && clean[1..].chars().next().is_some_and(|c| c.is_ascii_digit()) {
            return clean.to_string();
        }
        if (clean.ends_with('¢') || clean.ends_with('c'))
            && clean.len() >= 2
            && clean.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return clean.replace('c', "¢");
        }
    }
    if joined.to_ascii_lowercase().contains("free") {
        "FREE".to_string()
    } else {
        String::new()
    }
}

fn render_small_space(
    canvas: &mut PageCanvas,
    spec: &Spec,
    rt: &RoleTypo,
    rect: [f32; 4],
    rng: &mut ChaCha8Rng,
    measure_only: bool,
) -> Result<f32> {
    let [x, y, w, h] = rect;
    let body_fonts = FontSet::load(
        &rt.body_font,
        rt.body_weight,
        rt.bold_font.as_deref(),
        rt.bold_weight,
    )?;
    let disp_fonts = FontSet::load(&rt.display_font, rt.head_weight, None, rt.head_weight)?;

    let tpl = spec
        .typography
        .get("template")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let b = rt.box_rule_px.max(1.0);
    let border_inset = if tpl == "double-rule" {
        (b * 3.4).max(3.5)
    } else {
        b
    };
    let pad = rt.body_size * 0.55;
    let inset_x = if tpl == "double-rule" {
        pad + border_inset
    } else {
        pad
    };
    let inner_x = x + inset_x;
    let inner_w = (w - 2.0 * inset_x).max(24.0);
    let max_y = y + h - border_inset - rt.body_size * 0.3;
    let mut cy = y + (if tpl == "double-rule" { border_inset } else { 0.0 }) + pad * 0.8;

    let centre = matches!(tpl, "double-rule" | "ornament" | "banner");
    let head_scale = spec
        .typography
        .get("head_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let body_cap = rt.body_size * body_fonts.regular.cap_height_ratio;
    let mut base_hs = body_cap * 2.2 / disp_fonts.regular.cap_height_ratio;
    if let Some(&first_hs) = rt.head_sizes_px.first() {
        base_hs = first_hs;
    }

    // Optional ornament above headline.
    let orn_h = rt.body_size * 0.9;
    if tpl == "ornament" {
        if !measure_only {
            canvas.draw_ornament(inner_x, cy, inner_w, orn_h, rt.rule_px.max(1.0));
        }
        cy += orn_h + pad * 0.3;
    }

    // Optional giant FREE banner.
    let mut head_txt = spec.headline.clone();
    if tpl == "banner" {
        let lower = head_txt.trim_start().to_ascii_lowercase();
        if lower.starts_with("free") {
            let rest = head_txt.trim_start()[4..]
                .trim_start_matches(|c: char| c == '!' || c == ':' || c == ',' || c == '.' || c.is_whitespace());
            if !rest.is_empty() {
                head_txt = rest.to_string();
            }
        }
        let bsize = (inner_w * 0.30).min(rt.body_size * 4.2);
        let blines = wrap_paragraph_into_lines(
            "FREE",
            &disp_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: bsize,
                leading_px: bsize * 0.94,
                letter_spacing_px: bsize * 0.04,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: true,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        if !measure_only {
            let (ny, _) = render_lines(
                canvas,
                &blines,
                &disp_fonts,
                inner_x,
                cy,
                inner_w,
                Some(max_y),
                false,
                true,
                0.0,
                0.0,
                None,
            );
            cy = ny;
        } else {
            cy += lines_total_height(&blines);
        }
    }

    // Optional kicker split.
    if tpl == "kicker" {
        let words: Vec<&str> = head_txt.split_whitespace().collect();
        if words.len() >= 3 {
            let k = if words.len() < 5 { 1 } else { 2 };
            let kicker_str = words[..k].join(" ");
            head_txt = words[k..].join(" ");
            let ksize = rt.body_size * 1.1;
            let klines = wrap_paragraph_into_lines(
                &kicker_str,
                &body_fonts,
                WrapParams {
                    col_w: inner_w,
                    size_px: ksize,
                    leading_px: ksize * 1.15,
                    letter_spacing_px: ksize * 0.12,
                    align: Align::Center,
                    indent_px: 0.0,
                    para_gap_px: 0.0,
                    force_caps: true,
                },
                0.0,
                0.0,
                None,
                0.0,
                false,
            );
            if !measure_only {
                let (ny, _) = render_lines(
                    canvas,
                    &klines,
                    &body_fonts,
                    inner_x,
                    cy,
                    inner_w,
                    Some(max_y),
                    false,
                    true,
                    0.0,
                    0.0,
                    None,
                );
                cy = ny + rt.body_size * 0.15;
            } else {
                cy += lines_total_height(&klines) + rt.body_size * 0.15;
            }
        }
    }

    // Headline.
    if !head_txt.is_empty() {
        let h_align = if centre || matches!(tpl, "display" | "kicker" | "reverse" | "") {
            Align::Center
        } else {
            Align::Left
        };
        let min_mult = 0.4_f32.min(1.6 * head_scale);
        let max_mult = (1.6 * head_scale).max(min_mult);
        let mut hs = fit_headline_size(
            &head_txt,
            &disp_fonts,
            inner_w,
            base_hs,
            min_mult,
            max_mult,
            1,
            0.0,
            rt.head_caps,
        );
        let wrap_head = |size_px: f32| {
            wrap_paragraph_into_lines(
                &head_txt,
                &disp_fonts,
                WrapParams {
                    col_w: inner_w,
                    size_px,
                    leading_px: size_px * 1.04,
                    letter_spacing_px: 0.0,
                    align: h_align,
                    indent_px: 0.0,
                    para_gap_px: 0.0,
                    force_caps: rt.head_caps,
                },
                0.0,
                0.0,
                None,
                0.0,
                false,
            )
        };
        let mut hlines = wrap_head(hs);
        if hlines.len() > 1 {
            hs = fit_headline_size(
                &head_txt,
                &disp_fonts,
                inner_w,
                base_hs,
                min_mult,
                max_mult,
                2,
                0.0,
                rt.head_caps,
            );
            hlines = wrap_head(hs);
        }
        let hh = lines_total_height(&hlines);
        if tpl == "reverse" {
            let band_top = y + border_inset;
            let band_h = hh + pad * 0.7;
            if !measure_only {
                canvas.fill_rect(
                    x + border_inset,
                    band_top,
                    w - 2.0 * border_inset,
                    band_h,
                    false,
                );
                render_lines(
                    canvas,
                    &hlines,
                    &disp_fonts,
                    inner_x,
                    band_top + pad * 0.35,
                    inner_w,
                    Some(max_y),
                    true,
                    rt.head_caps,
                    0.0,
                    0.0,
                    None,
                );
            }
            cy = band_top + band_h + pad * 0.45;
        } else {
            if !measure_only {
                let (ny, _) = render_lines(
                    canvas,
                    &hlines,
                    &disp_fonts,
                    inner_x,
                    cy,
                    inner_w,
                    Some(max_y),
                    false,
                    rt.head_caps,
                    0.0,
                    0.0,
                    None,
                );
                cy = ny;
            } else {
                cy += hh;
            }
            if tpl == "display" {
                let ry = cy + hs * 0.14 + pad * 0.2;
                let thick = (b * 2.4).max(2.0);
                if !measure_only {
                    canvas.draw_hline(inner_x, inner_x + inner_w, ry, thick);
                    canvas.draw_hline(
                        inner_x,
                        inner_x + inner_w,
                        ry + thick + 1.8,
                        (b * 0.85).max(0.8),
                    );
                }
                cy = ry + thick + 2.8 + pad * 0.42;
            } else {
                cy += pad * 0.42;
            }
        }
    }

    // Optional subhead.
    if !spec.subhead.is_empty() {
        let sl = wrap_paragraph_into_lines(
            &format!("**{}**", spec.subhead),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        if !measure_only {
            let (ny, _) = render_lines(
                canvas,
                &sl,
                &body_fonts,
                inner_x,
                cy,
                inner_w,
                Some(max_y),
                false,
                false,
                0.0,
                0.0,
                None,
            );
            cy = ny + pad * 0.25;
        } else {
            cy += lines_total_height(&sl) + pad * 0.25;
        }
    }

    // Optional floated right image / cut OR starburst badge.
    let mut float_w = 0.0f32;
    let mut float_h = 0.0f32;
    let float_top = cy;
    let mut prepared_img: Option<PreparedImage> = None;

    if let Some(ref img_spec) = spec.image {
        let p = spec.resolve(&img_spec.file);
        if let Some(prep) = prepare_image(
            &p,
            &img_spec.treatment,
            img_spec.cutout,
            rt.picture_tone,
        ) {
            let sc = img_spec.scale.unwrap_or(1.0).clamp(0.4, 1.5);
            let mut iw = inner_w * 0.34 * sc;
            let mut ih = iw / prep.aspect.max(0.1);
            if ih > inner_w * 0.44 {
                ih = inner_w * 0.44;
                iw = ih * prep.aspect;
            }
            float_w = iw + pad * 0.5;
            float_h = ih + pad * 0.35;
            if !measure_only {
                place_prepared_image(canvas, &prep, inner_x + inner_w - iw, float_top, iw, ih, false);
            }
            prepared_img = Some(prep);
        }
    }

    let badge = if tpl == "burst" && prepared_img.is_none() {
        extract_price_badge(spec)
    } else {
        String::new()
    };
    if !badge.is_empty() {
        let diam = (inner_w * 0.32).min(rt.body_size * 5.4);
        float_w = diam + pad * 0.75;
        float_h = diam + pad * 0.4;
        if !measure_only {
            canvas.draw_starburst(
                inner_x + inner_w - diam * 0.5 - pad * 0.1,
                float_top + diam * 0.5,
                diam,
                &badge,
                &disp_fonts.bold,
            );
        }
    }

    // Body text (wrap narrow beside float if present, then full width below float).
    let body_align = if centre {
        Align::Center
    } else if rt.justify && inner_w > rt.body_size * 12.0 {
        Align::Justify
    } else {
        Align::Left
    };
    let text_col_w = if float_w > 0.0 && inner_w - float_w > rt.body_size * 8.0 {
        inner_w - float_w
    } else {
        if float_h > 0.0 {
            cy = float_top + float_h;
        }
        inner_w
    };

    let body_lines = layout_prose_and_points(
        &spec.paragraphs,
        &spec.points,
        &body_fonts,
        WrapParams {
            col_w: text_col_w,
            size_px: rt.body_size,
            leading_px: rt.leading,
            letter_spacing_px: rt.body_size * rt.letter_spacing_em,
            align: body_align,
            indent_px: 0.0,
            para_gap_px: rt.body_size * 0.3,
            force_caps: false,
        },
        false,
        0.0,
    );
    if !measure_only {
        let (ny, _) = render_lines(
            canvas,
            &body_lines,
            &body_fonts,
            inner_x,
            cy,
            text_col_w,
            Some(max_y),
            false,
            false,
            rt.line_dx_px,
            rt.line_dy_px,
            Some(rng),
        );
        cy = ny.max(float_top + float_h);
    } else {
        cy = (cy + lines_total_height(&body_lines)).max(float_top + float_h);
    }

    // Optional offer line.
    if let Some(offer) = spec
        .extra
        .get("offer")
        .or_else(|| spec.typography.get("offer"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        let ol = wrap_paragraph_into_lines(
            &format!("**{}**", offer.trim()),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: rt.body_size * 0.04,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: true,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        cy += pad * 0.42;
        if !measure_only {
            let (ny, _) = render_lines(
                canvas,
                &ol,
                &body_fonts,
                inner_x,
                cy,
                inner_w,
                Some(max_y),
                false,
                true,
                0.0,
                0.0,
                None,
            );
            cy = ny;
        } else {
            cy += lines_total_height(&ol);
        }
    }

    // Optional inline mini-coupon inside small-space ad.
    if tpl == "coupon" {
        let cbox_pad = pad * 0.4;
        let c_top = cy + pad * 0.4;
        let c_size = rt.body_size * 0.85;
        let c_lead = rt.leading * 1.05;
        let fields = ["Name", "Address", "City"];
        let c_h = cbox_pad * 2.0 + c_lead * (1.0 + fields.len() as f32);
        if !measure_only && c_top + c_h <= max_y + rt.body_size {
            canvas.stroke_rect(
                [inner_x, c_top, inner_w, c_h],
                rt.rule_px.max(0.8),
                0.0,
                Some(rt.dash_px),
            );
            let mut fy = c_top + cbox_pad;
            let hdr = wrap_paragraph_into_lines(
                "**MAIL COUPON TODAY**",
                &body_fonts,
                WrapParams {
                    col_w: inner_w - 2.0 * cbox_pad,
                    size_px: c_size,
                    leading_px: c_lead,
                    letter_spacing_px: c_size * 0.05,
                    align: Align::Center,
                    indent_px: 0.0,
                    para_gap_px: 0.0,
                    force_caps: true,
                },
                0.0,
                0.0,
                None,
                0.0,
                false,
            );
            let (ny, _) = render_lines(
                canvas,
                &hdr,
                &body_fonts,
                inner_x + cbox_pad,
                fy,
                inner_w - 2.0 * cbox_pad,
                Some(c_top + c_h),
                false,
                true,
                0.0,
                0.0,
                None,
            );
            fy = ny;
            for f in fields {
                let lw = measure_plain_text(&body_fonts.regular, f, c_size, 0.0);
                let base_y = fy + c_size * body_fonts.regular.ascent_ratio;
                canvas.draw_plain_text_rotated(
                    &body_fonts.regular,
                    f,
                    inner_x + cbox_pad,
                    base_y,
                    c_size,
                    0.0,
                    false,
                    0.0,
                    0.0,
                    0.0,
                );
                canvas.draw_hline(
                    inner_x + cbox_pad + lw + c_size * 0.35,
                    inner_x + inner_w - cbox_pad,
                    base_y + 1.0,
                    (rt.rule_px * 0.85).max(0.75),
                );
                fy += c_lead;
            }
        }
        cy = c_top + c_h;
    }

    // Signoff.
    if !spec.signoff.is_empty() {
        let sl = wrap_paragraph_into_lines(
            &format!("**{}**", spec.signoff),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        cy += pad * 0.35;
        if !measure_only {
            let (ny, _) = render_lines(
                canvas,
                &sl,
                &body_fonts,
                inner_x,
                cy,
                inner_w,
                Some(max_y),
                false,
                false,
                0.0,
                0.0,
                None,
            );
            cy = ny;
        } else {
            cy += lines_total_height(&sl);
        }
    }

    // Optional mark.
    if !spec.mark.is_empty() {
        cy += pad * 0.28;
        let ms = rt.body_size * 0.92;
        if !measure_only {
            cy += draw_mark(
                canvas,
                &spec.mark,
                &disp_fonts,
                [inner_x + inner_w * 0.5, cy],
                ms,
                None,
                Align::Center,
            );
        } else {
            cy += ms * 1.1;
        }
    }

    // Bottom ornament.
    if tpl == "ornament" {
        cy += pad * 0.28;
        if !measure_only && cy + orn_h <= max_y + rt.body_size {
            canvas.draw_ornament(inner_x, cy, inner_w, orn_h, rt.rule_px.max(1.0));
        }
        cy += orn_h;
    }

    let natural_h = (cy - y) + pad * 0.78;

    // Outer box border.
    if !measure_only {
        if tpl == "double-rule" {
            canvas.draw_double_rect(x, y, w, h, b);
        } else if rt.rule_play_px > 0.0 && !rt.box_rounded {
            canvas.draw_rule_box_with_play([x, y, w, h], b, rt.rule_play_px, rng);
        } else {
            let rad = if rt.box_rounded {
                rt.body_size * 0.6
            } else {
                0.0
            };
            canvas.stroke_rect([x, y, w, h], b, rad, None);
        }
    }

    Ok(natural_h)
}

// ----------------------------------------------------------------------------
// 3. long-copy (hero image + display head + multi-column justified prose/points)
// ----------------------------------------------------------------------------
fn render_long_copy(
    canvas: &mut PageCanvas,
    spec: &Spec,
    rt: &RoleTypo,
    geo: &Geometry,
    rect: [f32; 4],
    rng: &mut ChaCha8Rng,
) -> Result<f32> {
    let [x, y, w, h] = rect;
    let body_fonts = FontSet::load(
        &rt.body_font,
        rt.body_weight,
        rt.bold_font.as_deref(),
        rt.bold_weight,
    )?;
    let disp_fonts = FontSet::load(&rt.display_font, rt.head_weight, None, rt.head_weight)?;

    let side = w * 0.06;
    let inner_x = x + side;
    let inner_w = (w - 2.0 * side).max(32.0);
    let mut cy = y + h * 0.04;
    let max_y = y + h * 0.95;

    // Optional hero image at top.
    if let Some(ref img_spec) = spec.image {
        let p = spec.resolve(&img_spec.file);
        if let Some(prep) = prepare_image(
            &p,
            &img_spec.treatment,
            img_spec.cutout,
            rt.picture_tone,
        ) {
            let sc = img_spec.scale.unwrap_or(1.0).clamp(0.3, 1.5);
            let pic_h = (inner_w / prep.aspect.max(0.15)).min(h * 0.40 * sc);
            let cover = img_spec.treatment != "cutout" && prep.alpha.is_none();
            place_prepared_image(canvas, &prep, inner_x, cy, inner_w, pic_h, cover);
            cy += pic_h + rt.leading * 0.4;
            if let Some(ref cap) = img_spec.caption {
                let cap_fonts = FontSet::load(&rt.caption_font, rt.caption_weight, None, 700)?;
                let csize = rt.body_size * 0.85;
                let cap_text = if rt.caption_italic {
                    format!("*{}*", cap)
                } else {
                    cap.clone()
                };
                let cl = wrap_paragraph_into_lines(
                    &cap_text,
                    &cap_fonts,
                    WrapParams {
                        col_w: inner_w,
                        size_px: csize,
                        leading_px: csize * 1.2,
                        letter_spacing_px: 0.0,
                        align: Align::Center,
                        indent_px: 0.0,
                        para_gap_px: 0.0,
                        force_caps: false,
                    },
                    0.0,
                    0.0,
                    None,
                    0.0,
                    false,
                );
                let (ny, _) = render_lines(
                    canvas,
                    &cl,
                    &cap_fonts,
                    inner_x,
                    cy,
                    inner_w,
                    Some(max_y),
                    false,
                    false,
                    0.0,
                    0.0,
                    None,
                );
                cy = ny + rt.leading * 0.5;
            }
        }
    }

    // Kicker.
    if !spec.kicker.is_empty() {
        let ksize = rt.body_size * 1.15;
        let kl = wrap_paragraph_into_lines(
            &format!("**{}**", spec.kicker),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: ksize,
                leading_px: ksize * 1.2,
                letter_spacing_px: ksize * 0.14,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: true,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &kl,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            true,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 0.3;
    }

    // Headline.
    if !spec.headline.is_empty() {
        let body_cap = rt.body_size * body_fonts.regular.cap_height_ratio;
        let base_hs = (body_cap * 3.1 / disp_fonts.regular.cap_height_ratio).max(rt.body_size * 1.8);
        let hs = fit_headline_size(
            &spec.headline,
            &disp_fonts,
            inner_w,
            base_hs,
            0.65,
            1.2,
            3,
            0.0,
            rt.head_caps,
        );
        let hl = wrap_paragraph_into_lines(
            &spec.headline,
            &disp_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: hs,
                leading_px: hs * 1.04,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: rt.head_caps,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &hl,
            &disp_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            rt.head_caps,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 0.6;
    }

    // Subhead.
    if !spec.subhead.is_empty() {
        let ss = rt.body_size * 1.3;
        let sl = wrap_paragraph_into_lines(
            &format!("*{}*", spec.subhead),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: ss,
                leading_px: ss * 1.18,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &sl,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 0.7;
    }

    // Multi-column body copy + numbered points.
    let gutter = geo.gutter.clamp(rt.body_size * 0.8, rt.body_size * 2.4);
    let body_xh = rt.body_size * body_fonts.regular.x_height_ratio;
    let mut ncols = spec
        .typography
        .get("columns")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or_else(|| ((inner_w / (28.0 * body_xh)).round() as usize).clamp(1, 3));
    while ncols > 1 && (inner_w - ((ncols - 1) as f32) * gutter) / (ncols as f32) < 13.0 * body_xh {
        ncols -= 1;
    }
    let col_w = (inner_w - ((ncols - 1) as f32) * gutter) / (ncols as f32);
    let align = if rt.justify && col_w > rt.body_size * 13.0 {
        Align::Justify
    } else {
        Align::Left
    };
    let nw = if spec.points.len() > 9 { 1.6 } else { 1.15 };
    let all_lines = layout_prose_and_points(
        &spec.paragraphs,
        &spec.points,
        &body_fonts,
        WrapParams {
            col_w,
            size_px: rt.body_size,
            leading_px: rt.leading,
            letter_spacing_px: rt.body_size * rt.letter_spacing_em,
            align,
            indent_px: rt.indent_px,
            para_gap_px: rt.leading * 0.4,
            force_caps: false,
        },
        false,
        nw,
    );
    let ranges = balance_lines_into_columns(&all_lines, ncols);
    let mut max_col_bot = cy;
    for (ci, r) in ranges.into_iter().enumerate() {
        let cx = inner_x + (ci as f32) * (col_w + gutter);
        let (bot, _) = render_lines(
            canvas,
            &all_lines[r],
            &body_fonts,
            cx,
            cy,
            col_w,
            Some(max_y),
            false,
            false,
            rt.line_dx_px,
            rt.line_dy_px,
            Some(rng),
        );
        if bot > max_col_bot {
            max_col_bot = bot;
        }
    }
    cy = max_col_bot;

    if !spec.signoff.is_empty() && cy + rt.leading < max_y {
        cy += rt.leading * 0.5;
        let sl = wrap_paragraph_into_lines(
            &format!("*{}*", spec.signoff),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &sl,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny;
    }

    if !spec.mark.is_empty() {
        cy += rt.leading * 0.9;
        draw_mark(
            canvas,
            &spec.mark,
            &disp_fonts,
            [inner_x + inner_w, cy.min(max_y - rt.body_size)],
            rt.body_size * 0.95,
            None,
            Align::Right,
        );
    }

    Ok((cy - y) + rt.leading)
}

// ----------------------------------------------------------------------------
// 4. headline-only
// ----------------------------------------------------------------------------
fn render_headline_only(
    canvas: &mut PageCanvas,
    spec: &Spec,
    rt: &RoleTypo,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
) -> Result<f32> {
    let body_fonts = FontSet::load(&rt.body_font, rt.body_weight, None, 700)?;
    let disp_fonts = FontSet::load(&rt.display_font, rt.head_weight.max(700), None, 700)?;
    let side = w * 0.06;
    let inner_x = x + side;
    let inner_w = (w - 2.0 * side).max(32.0);
    let head_scale = spec
        .typography
        .get("head_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);

    if let Some(ref img_spec) = spec.image {
        let p = spec.resolve(&img_spec.file);
        if let Some(prep) = prepare_image(
            &p,
            &img_spec.treatment,
            img_spec.cutout,
            rt.picture_tone,
        ) {
            let mut cy = y + h * 0.06;
            if !spec.headline.is_empty() {
                let hs = fit_headline_size(
                    &spec.headline,
                    &disp_fonts,
                    inner_w,
                    w * 0.105 * head_scale,
                    0.5,
                    1.2,
                    3,
                    0.0,
                    rt.head_caps,
                );
                let hl = wrap_paragraph_into_lines(
                    &spec.headline,
                    &disp_fonts,
                    WrapParams {
                        col_w: inner_w,
                        size_px: hs,
                        leading_px: hs * 1.04,
                        letter_spacing_px: 0.0,
                        align: Align::Center,
                        indent_px: 0.0,
                        para_gap_px: 0.0,
                        force_caps: rt.head_caps,
                    },
                    0.0,
                    0.0,
                    None,
                    0.0,
                    false,
                );
                let (ny, _) = render_lines(
                    canvas,
                    &hl,
                    &disp_fonts,
                    inner_x,
                    cy,
                    inner_w,
                    Some(y + h * 0.85),
                    false,
                    rt.head_caps,
                    0.0,
                    0.0,
                    None,
                );
                cy = ny + rt.leading * 1.4;
            }
            let foot_reserve = rt.leading * 3.5;
            let pic_h = (y + h * 0.91 - foot_reserve - cy).max(40.0);
            let sc = img_spec.scale.unwrap_or(1.0).clamp(0.3, 1.0);
            let pw = inner_w * sc;
            place_prepared_image(
                canvas,
                &prep,
                inner_x + (inner_w - pw) * 0.5,
                cy,
                pw,
                pic_h,
                false,
            );
            let mut fy = cy + pic_h + rt.leading;
            if !spec.mark.is_empty() {
                fy += draw_mark(
                    canvas,
                    &spec.mark,
                    &disp_fonts,
                    [inner_x + inner_w * 0.5, fy],
                    rt.body_size * 0.95,
                    None,
                    Align::Center,
                ) + rt.leading * 0.5;
            }
            if !spec.signoff.is_empty() {
                let sl = wrap_paragraph_into_lines(
                    &spec.signoff,
                    &body_fonts,
                    WrapParams {
                        col_w: inner_w,
                        size_px: rt.body_size * 0.9,
                        leading_px: rt.leading,
                        letter_spacing_px: rt.body_size * 0.12,
                        align: Align::Center,
                        indent_px: 0.0,
                        para_gap_px: 0.0,
                        force_caps: true,
                    },
                    0.0,
                    0.0,
                    None,
                    0.0,
                    false,
                );
                render_lines(
                    canvas,
                    &sl,
                    &body_fonts,
                    inner_x,
                    fy,
                    inner_w,
                    Some(y + h),
                    false,
                    true,
                    0.0,
                    0.0,
                    None,
                );
            }
            return Ok(h);
        }
    }

    // Text-only vertically centered giant headline.
    let hs = fit_headline_size(
        &spec.headline,
        &disp_fonts,
        inner_w,
        w * 0.14 * head_scale,
        0.4,
        1.5,
        4,
        0.0,
        rt.head_caps,
    );
    let hl = wrap_paragraph_into_lines(
        &spec.headline,
        &disp_fonts,
        WrapParams {
            col_w: inner_w,
            size_px: hs,
            leading_px: hs * 1.04,
            letter_spacing_px: 0.0,
            align: Align::Left,
            indent_px: 0.0,
            para_gap_px: 0.0,
            force_caps: rt.head_caps,
        },
        0.0,
        0.0,
        None,
        0.0,
        false,
    );
    let sub_lines = if !spec.subhead.is_empty() {
        wrap_paragraph_into_lines(
            &format!("*{}*", spec.subhead),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size * 1.35,
                leading_px: rt.body_size * 1.55,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        )
    } else {
        Vec::new()
    };
    let total_h = lines_total_height(&hl)
        + if sub_lines.is_empty() {
            0.0
        } else {
            rt.leading + lines_total_height(&sub_lines)
        };
    let start_y = y + (h - total_h).max(0.0) * 0.5;
    let (ny, _) = render_lines(
        canvas,
        &hl,
        &disp_fonts,
        inner_x,
        start_y,
        inner_w,
        Some(y + h * 0.9),
        false,
        rt.head_caps,
        0.0,
        0.0,
        None,
    );
    if !sub_lines.is_empty() {
        render_lines(
            canvas,
            &sub_lines,
            &body_fonts,
            inner_x,
            ny + rt.leading,
            inner_w,
            Some(y + h * 0.9),
            false,
            false,
            0.0,
            0.0,
            None,
        );
    }
    if !spec.mark.is_empty() {
        draw_mark(
            canvas,
            &spec.mark,
            &disp_fonts,
            [inner_x + inner_w, y + h * 0.91],
            rt.body_size * 0.95,
            None,
            Align::Right,
        );
    }
    Ok(h)
}

// ----------------------------------------------------------------------------
// 5. coupon (dashed border + fill-in lines)
// ----------------------------------------------------------------------------
fn render_coupon(
    canvas: &mut PageCanvas,
    spec: &Spec,
    rt: &RoleTypo,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
) -> Result<f32> {
    let body_fonts = FontSet::load(&rt.body_font, rt.body_weight, None, 700)?;
    let disp_fonts = FontSet::load(&rt.display_font, rt.head_weight, None, rt.head_weight)?;
    let pad = rt.body_size * 0.75 + rt.rule_px;
    let inner_x = x + pad;
    let inner_w = (w - 2.0 * pad).max(32.0);
    let max_y = y + h - pad * 0.5;
    let mut cy = y + pad;

    canvas.stroke_rect([x, y, w, h], rt.rule_px.max(1.0), 0.0, Some(rt.dash_px));

    if !spec.headline.is_empty() {
        let hs = fit_headline_size(
            &spec.headline,
            &disp_fonts,
            inner_w,
            (rt.body_size * 1.9).min(inner_w * 0.14),
            0.6,
            1.2,
            2,
            0.0,
            true,
        );
        let hl = wrap_paragraph_into_lines(
            &spec.headline,
            &disp_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: hs,
                leading_px: hs * 1.06,
                letter_spacing_px: 0.0,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: true,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &hl,
            &disp_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            true,
            0.0,
            0.0,
            None,
        );
        cy = ny + pad * 0.4;
    }

    if !spec.paragraphs.is_empty() {
        let bl = layout_prose_and_points(
            &spec.paragraphs,
            &[],
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: rt.leading * 0.3,
                force_caps: false,
            },
            false,
            0.0,
        );
        let (ny, _) = render_lines(
            canvas,
            &bl,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny + pad * 0.35;
    }

    if let Some(offer) = spec
        .coupon
        .get("offer")
        .or_else(|| spec.coupon.get("title"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        let ol = wrap_paragraph_into_lines(
            &format!("**{}**", offer),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &ol,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny + pad * 0.3;
    }

    let fields: Vec<String> = spec
        .coupon
        .get("fields")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str())
                .map(|s| s.to_string())
                .collect()
        })
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(|| {
            vec![
                "Name".to_string(),
                "Address".to_string(),
                "City".to_string(),
                "State".to_string(),
            ]
        });

    let fsize = rt.body_size * 0.9;
    let row_step = rt.leading * 1.45;
    let mut fi = 0usize;
    while fi < fields.len() && cy + row_step <= max_y {
        let f = &fields[fi];
        let base_y = cy + fsize * body_fonts.regular.ascent_ratio;
        let pair_state = f.eq_ignore_ascii_case("city")
            && fi + 1 < fields.len()
            && (fields[fi + 1].eq_ignore_ascii_case("state")
                || fields[fi + 1].eq_ignore_ascii_case("zone"));
        if pair_state {
            let f2 = &fields[fi + 1];
            let lw1 = measure_plain_text(&body_fonts.regular, f, fsize, 0.0);
            let lw2 = measure_plain_text(&body_fonts.regular, f2, fsize, 0.0);
            let mid_x = inner_x + inner_w * 0.62;
            canvas.draw_plain_text_rotated(
                &body_fonts.regular,
                f,
                inner_x,
                base_y,
                fsize,
                0.0,
                false,
                0.0,
                0.0,
                0.0,
            );
            canvas.draw_hline(inner_x + lw1 + fsize * 0.35, mid_x - fsize * 0.4, base_y + 1.0, rt.rule_px.max(0.8));
            canvas.draw_plain_text_rotated(
                &body_fonts.regular,
                f2,
                mid_x,
                base_y,
                fsize,
                0.0,
                false,
                0.0,
                0.0,
                0.0,
            );
            canvas.draw_hline(mid_x + lw2 + fsize * 0.35, inner_x + inner_w, base_y + 1.0, rt.rule_px.max(0.8));
            fi += 2;
        } else {
            let lw = measure_plain_text(&body_fonts.regular, f, fsize, 0.0);
            canvas.draw_plain_text_rotated(
                &body_fonts.regular,
                f,
                inner_x,
                base_y,
                fsize,
                0.0,
                false,
                0.0,
                0.0,
                0.0,
            );
            canvas.draw_hline(inner_x + lw + fsize * 0.35, inner_x + inner_w, base_y + 1.0, rt.rule_px.max(0.8));
            fi += 1;
        }
        cy += row_step;
    }

    if !spec.signoff.is_empty() && cy + rt.leading <= max_y {
        cy += pad * 0.3;
        let sl = wrap_paragraph_into_lines(
            &spec.signoff,
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &sl,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny;
    }

    Ok((cy - y) + pad)
}

// ----------------------------------------------------------------------------
// 6. manual (headline, subhead, numbered steps with hanging indent, optional figures)
// ----------------------------------------------------------------------------
fn render_manual(
    canvas: &mut PageCanvas,
    spec: &Spec,
    rt: &RoleTypo,
    geo: &Geometry,
    rect: [f32; 4],
    rng: &mut ChaCha8Rng,
) -> Result<f32> {
    let [x, y, w, h] = rect;
    let body_fonts = FontSet::load(&rt.body_font, rt.body_weight, None, 700)?;
    let disp_fonts = FontSet::load(&rt.display_font, rt.head_weight, None, rt.head_weight)?;
    let side = w * 0.05;
    let inner_x = x + side;
    let inner_w = (w - 2.0 * side).max(28.0);
    let mut cy = y + (h * 0.04).min(rt.leading * 1.2);
    let max_y = y + h - rt.leading * 0.4;

    if !spec.headline.is_empty() {
        let body_cap = rt.body_size * body_fonts.regular.cap_height_ratio;
        let base_hs = (body_cap * 2.2 / disp_fonts.regular.cap_height_ratio).max(rt.body_size * 1.45);
        let hs = fit_headline_size(
            &spec.headline,
            &disp_fonts,
            inner_w,
            base_hs,
            0.65,
            1.15,
            3,
            0.0,
            rt.head_caps,
        );
        let hl = wrap_paragraph_into_lines(
            &spec.headline,
            &disp_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: hs,
                leading_px: hs * 1.06,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: rt.head_caps,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &hl,
            &disp_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            rt.head_caps,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 0.45;
    }

    if !spec.subhead.is_empty() {
        let ss = rt.body_size * 1.15;
        let sl = wrap_paragraph_into_lines(
            &format!("*{}*", spec.subhead),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: ss,
                leading_px: ss * 1.18,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &sl,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 0.45;
    }

    if let Some(ref img_spec) = spec.image {
        if img_spec.repeat <= 1 {
            let p = spec.resolve(&img_spec.file);
            if let Some(prep) = prepare_image(&p, &img_spec.treatment, img_spec.cutout, rt.picture_tone) {
                let ph = (inner_w / prep.aspect.max(0.15)).min(h * 0.28 * img_spec.scale.unwrap_or(1.0));
                place_prepared_image(canvas, &prep, inner_x, cy, inner_w, ph, false);
                cy += ph + rt.leading * 0.5;
            }
        }
    }

    let gutter = geo.gutter.clamp(rt.body_size * 0.8, rt.body_size * 2.2);
    let body_xh = rt.body_size * body_fonts.regular.x_height_ratio;
    let mut ncols = spec
        .typography
        .get("columns")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(if inner_w > 34.0 * body_xh { 2 } else { 1 });
    ncols = ncols.clamp(1, 2);
    let col_w = (inner_w - ((ncols - 1) as f32) * gutter) / (ncols as f32);

    let all_lines = layout_prose_and_points(
        &spec.paragraphs,
        &spec.points,
        &body_fonts,
        WrapParams {
            col_w,
            size_px: rt.body_size,
            leading_px: rt.leading,
            letter_spacing_px: rt.body_size * rt.letter_spacing_em,
            align: Align::Left,
            indent_px: 0.0,
            para_gap_px: rt.leading * 0.35,
            force_caps: false,
        },
        false,
        1.6,
    );
    let ranges = balance_lines_into_columns(&all_lines, ncols);
    let mut max_col_bot = cy;
    for (ci, r) in ranges.into_iter().enumerate() {
        let cx = inner_x + (ci as f32) * (col_w + gutter);
        let (bot, _) = render_lines(
            canvas,
            &all_lines[r],
            &body_fonts,
            cx,
            cy,
            col_w,
            Some(max_y),
            false,
            false,
            rt.line_dx_px,
            rt.line_dy_px,
            Some(rng),
        );
        if bot > max_col_bot {
            max_col_bot = bot;
        }
    }
    cy = max_col_bot;

    if !spec.signoff.is_empty() && cy + rt.leading <= max_y {
        cy += rt.leading * 0.5;
        let align = if spec.signoff.len() < 80 {
            Align::Right
        } else {
            Align::Left
        };
        let sl = wrap_paragraph_into_lines(
            &format!("*{}*", spec.signoff),
            &body_fonts,
            WrapParams {
                col_w: inner_w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &sl,
            &body_fonts,
            inner_x,
            cy,
            inner_w,
            Some(max_y),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny;
    }

    if !spec.mark.is_empty() && cy + rt.leading <= max_y {
        cy += rt.leading * 0.5;
        draw_mark(
            canvas,
            &spec.mark,
            &disp_fonts,
            [inner_x + inner_w, cy],
            rt.body_size * 0.95,
            None,
            Align::Right,
        );
    }

    Ok((cy - y) + rt.leading * 0.8)
}

// ----------------------------------------------------------------------------
// 7. catalog cell (picture + key letter + run-in bold name + order line w/ leaders)
// ----------------------------------------------------------------------------
fn render_catalog_cell(
    canvas: &mut PageCanvas,
    spec: &Spec,
    rt: &RoleTypo,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
) -> Result<f32> {
    let body_fonts = FontSet::load(&rt.body_font, rt.body_weight, Some(&rt.display_font), rt.head_weight.max(700))?;
    let disp_fonts = FontSet::load(&rt.display_font, rt.head_weight.max(700), None, rt.head_weight.max(700))?;
    let pad = rt.body_size * 0.45;
    let inner_x = x + pad;
    let inner_w = (w - 2.0 * pad).max(24.0);
    let max_y = y + h - pad;

    let cat = spec.catalog.as_object();
    let letter = cat
        .and_then(|o| o.get("letter"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let name = cat
        .and_then(|o| o.get("name"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&spec.headline);
    let num = cat
        .and_then(|o| o.get("number"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let price = cat
        .and_then(|o| o.get("price"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let weight = cat
        .and_then(|o| o.get("weight"))
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let desc = spec.paragraphs.join(" ");
    let stop = if name.trim_end().ends_with(['.', '!', '?', ':']) {
        ""
    } else {
        "."
    };
    let entry_text = if letter.is_empty() {
        format!("**{}{}** {}", name.to_uppercase(), stop, desc)
    } else {
        format!("**{} {}{}** {}", letter, name.to_uppercase(), stop, desc)
    };

    let text_lines = wrap_paragraph_into_lines(
        &entry_text,
        &body_fonts,
        WrapParams {
            col_w: inner_w,
            size_px: rt.body_size,
            leading_px: rt.leading,
            letter_spacing_px: rt.body_size * rt.letter_spacing_em,
            align: if rt.justify { Align::Justify } else { Align::Left },
            indent_px: 0.0,
            para_gap_px: 0.0,
            force_caps: false,
        },
        0.0,
        0.0,
        None,
        0.0,
        false,
    );
    let order_h = if !num.is_empty() || !price.is_empty() {
        rt.leading * 1.25
    } else {
        0.0
    };
    let copy_h = lines_total_height(&text_lines) + order_h;

    let mut cy = y + pad;
    if let Some(ref img_spec) = spec.image {
        let p = spec.resolve(&img_spec.file);
        if let Some(prep) = prepare_image(&p, &img_spec.treatment, img_spec.cutout, rt.picture_tone) {
            let pic_h = (h - 2.0 * pad - copy_h - pad).clamp(h * 0.25, h * 0.72);
            place_prepared_image(canvas, &prep, inner_x, cy, inner_w, pic_h, false);
            if !letter.is_empty() {
                let lsize = rt.body_size * 1.9;
                canvas.draw_plain_text_rotated(
                    &disp_fonts.bold,
                    letter,
                    inner_x,
                    cy + pic_h - rt.body_size * 0.2,
                    lsize,
                    0.0,
                    false,
                    0.0,
                    0.0,
                    0.0,
                );
            }
            cy += pic_h + pad;
        }
    }

    let (ny, _) = render_lines(
        canvas,
        &text_lines,
        &body_fonts,
        inner_x,
        cy,
        inner_w,
        Some(max_y - order_h),
        false,
        false,
        0.0,
        0.0,
        None,
    );
    cy = ny;

    if order_h > 0.0 && cy + rt.body_size <= max_y {
        cy += rt.body_size * 0.2;
        let base_y = cy + rt.body_size * body_fonts.regular.ascent_ratio;
        let left_str = if weight.is_empty() {
            num.to_string()
        } else {
            format!("{} Shpg. wt. {}", num, weight)
        };
        canvas.draw_plain_text_rotated(
            &body_fonts.bold,
            &left_str,
            inner_x,
            base_y,
            rt.body_size,
            0.0,
            false,
            0.0,
            0.0,
            0.0,
        );
        let lw = measure_plain_text(&body_fonts.bold, &left_str, rt.body_size, 0.0);
        let psize = rt.body_size * 1.3;
        let pw = measure_plain_text(&disp_fonts.bold, price, psize, 0.0);
        canvas.draw_plain_text_rotated(
            &disp_fonts.bold,
            price,
            inner_x + inner_w - pw,
            base_y,
            psize,
            0.0,
            false,
            0.0,
            0.0,
            0.0,
        );
        // Dot leaders between left_str and price.
        let dot_start = inner_x + lw + rt.body_size * 0.4;
        let dot_end = inner_x + inner_w - pw - rt.body_size * 0.4;
        if dot_end > dot_start + rt.body_size {
            let step = rt.body_size * 0.45;
            let mut dx = dot_start;
            while dx < dot_end {
                canvas.draw_plain_text_rotated(
                    &body_fonts.regular,
                    ".",
                    dx,
                    base_y,
                    rt.body_size,
                    0.0,
                    false,
                    0.0,
                    0.0,
                    0.0,
                );
                dx += step;
            }
        }
    }

    Ok(h)
}

// ============================================================================
// Block Mode & External Artwork
// ============================================================================

fn generate_external_artwork_block(
    tp: &TypePreset,
    art_path: &Path,
    dpi: f32,
    slot: &str,
    seed: i64,
) -> Result<GeneratedPage> {
    let (rgb, alpha) = load_rgba_image(art_path)
        .with_context(|| format!("loading artwork {}", art_path.display()))?;
    let aw = rgb.w;
    let ah = rgb.h;
    let base_art = PageArtwork::from_rgba(&rgb, &alpha, dpi, "auto", "K");
    let pad = pt2px(18.0, dpi).floor().max(1.0) as usize;
    let out_w = aw + 2 * pad;
    let out_h = ah + 2 * pad;

    let mut out = PageArtwork::blank(out_w, out_h, dpi);
    for (ink, img) in base_art.line {
        let mut padded = GrayImg::zeros(out_w, out_h);
        for y in 0..img.h {
            let src = img.row(y);
            let dst = padded.row_mut(y + pad);
            dst[pad..pad + img.w].copy_from_slice(src);
        }
        out.line.insert(ink, padded);
    }
    for mut ph in base_art.photo {
        ph.box_px[0] += pad as f32;
        ph.box_px[1] += pad as f32;
        out.photo.push(ph);
    }
    if let Some(src_rgb) = base_art.source_rgb {
        let mut padded_rgb = RgbImg::filled(out_w, out_h, [1.0, 1.0, 1.0]);
        let row_len = src_rgb.w * 3;
        for y in 0..src_rgb.h {
            let src_start = y * row_len;
            let dst_start = ((y + pad) * out_w + pad) * 3;
            padded_rgb.data[dst_start..dst_start + row_len]
                .copy_from_slice(&src_rgb.data[src_start..src_start + row_len]);
        }
        out.source_rgb = Some(padded_rgb);
    }
    out.reverse = build_reverse_for_block(tp, dpi, out_w, out_h, seed);
    out.name = format!("{}:block:{}", tp.name, seed);

    Ok(GeneratedPage {
        artwork: out,
        slot: slot.to_string(),
        ad_rect: Some([pad as i32, pad as i32, (pad + aw) as i32, (pad + ah) as i32]),
    })
}

fn generate_spec_block(
    tp: &TypePreset,
    geo: &Geometry,
    spec: &Spec,
    slot: &str,
    seed: i64,
) -> Result<GeneratedPage> {
    let mut rng = rng_for(seed, "block_slot");
    let full_h = geo.content[3] - geo.content[1];
    let rect = if slot == "small-space" {
        let probe = slot_rect("small-space", geo, tp, &mut rng, Some(full_h))?;
        let w = probe[2] - probe[0];
        let mut mrng = rng_for(seed, "small_space_measure");
        let natural_h = measure_small_space_height(spec, tp, geo, "ad", w, full_h, &mut mrng)?;
        let hh = natural_h.clamp(pt2px(48.0, geo.dpi), full_h);
        [0.0, 0.0, w, hh]
    } else {
        let r = slot_rect(slot, geo, tp, &mut rng, None)?;
        [0.0, 0.0, r[2] - r[0], r[3] - r[1]]
    };

    let ad_w = rect[2].round().max(16.0) as usize;
    let ad_h = rect[3].round().max(16.0) as usize;
    let pad = pt2px(18.0, geo.dpi).floor().max(1.0) as usize;
    let total_w = ad_w + 2 * pad;
    let total_h = ad_h + 2 * pad;

    let mut canvas = PageCanvas::new(total_w, total_h)?;
    let mut render_rng = rng_for(seed, "block_render");
    render_ad_spec(
        &mut canvas,
        spec,
        tp,
        geo,
        "ad",
        [
            pad as f32,
            pad as f32,
            (pad + ad_w) as f32,
            (pad + ad_h) as f32,
        ],
        &mut render_rng,
    )?;

    let reverse = build_reverse_for_block(tp, geo.dpi, total_w, total_h, seed);
    let art = canvas.into_artwork(geo.dpi, format!("{}:block:{}", tp.name, seed), reverse);
    Ok(GeneratedPage {
        artwork: art,
        slot: slot.to_string(),
        ad_rect: Some([
            pad as i32,
            pad as i32,
            (pad + ad_w) as i32,
            (pad + ad_h) as i32,
        ]),
    })
}

// ============================================================================
// Filler Bank (Cached Once, Graceful Fallback)
// ============================================================================

#[derive(Clone, Debug, Deserialize)]
struct SmallAdFiller {
    headline: String,
    body: String,
    #[serde(default)]
    offer: String,
    #[serde(default)]
    signoff: String,
    #[serde(default)]
    cut: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct EditorialFiller {
    headline: String,
    #[serde(default)]
    deck: String,
    #[serde(default)]
    paragraphs: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct ClassifiedFiller {
    heading: String,
    lead: String,
    text: String,
}

#[derive(Clone, Debug, Deserialize)]
struct HowToFiller {
    title: String,
    #[serde(default)]
    intro: String,
    #[serde(default)]
    steps: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct ShortHouse {
    head: String,
    text: String,
}

#[derive(Clone, Debug, Deserialize, Default)]
struct ShortsFile {
    #[serde(default)]
    house: Vec<ShortHouse>,
    #[serde(default)]
    line: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct MediaIndexEntry {
    #[serde(default)]
    subjects: Vec<String>,
}

struct FillerBankData {
    small_ads: Vec<SmallAdFiller>,
    editorials: Vec<EditorialFiller>,
    classifieds: Vec<ClassifiedFiller>,
    howtos: Vec<HowToFiller>,
    shorts: ShortsFile,
    cuts_dir: PathBuf,
    photos_dir: PathBuf,
    cut_slugs: Vec<String>,
    cut_subjects: HashMap<String, Vec<String>>,
    photo_slugs: Vec<String>,
    photo_subjects: HashMap<String, Vec<String>>,
}

static FILLER_DATA: OnceLock<FillerBankData> = OnceLock::new();

fn locate_filler_dir() -> PathBuf {
    let from_data = data_dir().join("filler");
    if from_data.is_dir() {
        return from_data;
    }
    for rel in ["data/filler", "../data/filler", "../../data/filler"] {
        let p = PathBuf::from(rel);
        if p.is_dir() {
            return p;
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/filler");
    if manifest.is_dir() {
        return manifest;
    }
    from_data
}

#[derive(Deserialize)]
struct ItemsWrap<T> {
    items: Vec<T>,
}

fn load_filler_bank() -> &'static FillerBankData {
    FILLER_DATA.get_or_init(|| {
        let dir = locate_filler_dir();
        let read_items = |fname: &str| -> String {
            std::fs::read_to_string(dir.join(fname)).unwrap_or_default()
        };

        let mut small_ads: Vec<SmallAdFiller> =
            serde_json::from_str::<ItemsWrap<SmallAdFiller>>(&read_items("small_ads.json"))
                .map(|w| w.items)
                .unwrap_or_default();
        if small_ads.is_empty() {
            small_ads = fallback_small_ads();
        }

        let mut editorials: Vec<EditorialFiller> =
            serde_json::from_str::<ItemsWrap<EditorialFiller>>(&read_items("editorial_a.json"))
                .map(|w| w.items)
                .unwrap_or_default();
        if let Ok(w) =
            serde_json::from_str::<ItemsWrap<EditorialFiller>>(&read_items("editorial_b.json"))
        {
            editorials.extend(w.items);
        }
        if editorials.is_empty() {
            editorials = fallback_editorials();
        }

        let classifieds: Vec<ClassifiedFiller> =
            serde_json::from_str::<ItemsWrap<ClassifiedFiller>>(&read_items("classified.json"))
                .map(|w| w.items)
                .unwrap_or_default();

        let howtos: Vec<HowToFiller> =
            serde_json::from_str::<ItemsWrap<HowToFiller>>(&read_items("howto.json"))
                .map(|w| w.items)
                .unwrap_or_default();

        let shorts: ShortsFile =
            serde_json::from_str::<ShortsFile>(&read_items("shorts.json")).unwrap_or_default();

        let cuts_dir = dir.join("cuts");
        let photos_dir = dir.join("photos");

        let mut cut_subjects = HashMap::new();
        let mut cut_slugs = Vec::new();
        if let Ok(txt) = std::fs::read_to_string(cuts_dir.join("index.json")) {
            if let Ok(map) = serde_json::from_str::<HashMap<String, MediaIndexEntry>>(&txt) {
                for (slug, entry) in map {
                    if cuts_dir.join(format!("{slug}.png")).is_file() {
                        cut_slugs.push(slug.clone());
                        cut_subjects.insert(slug, entry.subjects);
                    }
                }
            }
        }
        cut_slugs.sort();

        let mut photo_subjects = HashMap::new();
        let mut photo_slugs = Vec::new();
        if let Ok(txt) = std::fs::read_to_string(photos_dir.join("index.json")) {
            if let Ok(map) = serde_json::from_str::<HashMap<String, MediaIndexEntry>>(&txt) {
                for (slug, entry) in map {
                    if photos_dir.join(format!("{slug}.jpg")).is_file() {
                        photo_slugs.push(slug.clone());
                        photo_subjects.insert(slug, entry.subjects);
                    }
                }
            }
        }
        photo_slugs.sort();

        FillerBankData {
            small_ads,
            editorials,
            classifieds,
            howtos,
            shorts,
            cuts_dir,
            photos_dir,
            cut_slugs,
            cut_subjects,
            photo_slugs,
            photo_subjects,
        }
    })
}

fn fallback_small_ads() -> Vec<SmallAdFiller> {
    vec![
        SmallAdFiller {
            headline: "Build a Clipper Ship Model".to_string(),
            body: "Pre-carved basswood hull, brass fittings and full-size plans. No special tools needed.".to_string(),
            offer: "$4.95 postpaid".to_string(),
            signoff: "Harbor Craft Models, Dept. 7, Riverton, Conn.".to_string(),
            cut: None,
        },
        SmallAdFiller {
            headline: "200 Foreign Stamps".to_string(),
            body: "A big packet of 200 different stamps from faraway lands, plus approvals for your inspection.".to_string(),
            offer: "Only 10c".to_string(),
            signoff: "Pine Ridge Stamp Co., Dept. 41, Pine Ridge, Pa.".to_string(),
            cut: None,
        },
        SmallAdFiller {
            headline: "Handy Home Workshop Saw".to_string(),
            body: "A sturdy coping saw with twelve extra blades for fretwork, toys and trim.".to_string(),
            offer: "$1.49 postpaid".to_string(),
            signoff: "Pine Ridge Tool Co., Dept. W, Pine Ridge, Mich.".to_string(),
            cut: None,
        },
    ]
}

fn fallback_editorials() -> Vec<EditorialFiller> {
    vec![EditorialFiller {
        headline: "A Weekend at Hollis Bend".to_string(),
        deck: "Two friends, one rented rowboat, and a paper sack of sandwiches.".to_string(),
        paragraphs: vec![
            "We left Millbrook a little after four on Saturday morning, when the streetlights were still burning and the milk trucks had not yet begun their rounds.".to_string(),
            "The river at Hollis Bend runs slow and brown under the willows, and the old boat livery there will rent you a flat-bottomed rowboat for a dollar a day.".to_string(),
            "Around noon the wind came up and the water went choppy, so we beached the boat on a gravel bar and ate our sandwiches in the shade.".to_string(),
        ],
    }]
}

struct PageFillerState {
    bank: &'static FillerBankData,
    sa_order: Vec<usize>,
    sa_idx: usize,
    ed_order: Vec<usize>,
    ed_idx: usize,
    cl_order: Vec<usize>,
    cl_idx: usize,
    ht_order: Vec<usize>,
    ht_idx: usize,
    used_cuts: HashSet<String>,
    used_photos: HashSet<String>,
    used_templates: Vec<String>,
    used_faces: Vec<usize>,
    classified_placed: bool,
}

impl PageFillerState {
    fn new(seed: i64) -> Self {
        let bank = load_filler_bank();
        let mut rng = rng_for(seed, "filler_shuffle");
        let shuffled = |n: usize, r: &mut ChaCha8Rng| -> Vec<usize> {
            let mut v: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = r.gen_range(0..=i);
                v.swap(i, j);
            }
            v
        };
        Self {
            bank,
            sa_order: shuffled(bank.small_ads.len(), &mut rng),
            sa_idx: 0,
            ed_order: shuffled(bank.editorials.len(), &mut rng),
            ed_idx: 0,
            cl_order: shuffled(bank.classifieds.len(), &mut rng),
            cl_idx: 0,
            ht_order: shuffled(bank.howtos.len(), &mut rng),
            ht_idx: 0,
            used_cuts: HashSet::new(),
            used_photos: HashSet::new(),
            used_templates: Vec::new(),
            used_faces: Vec::new(),
            classified_placed: false,
        }
    }

    fn next_small_ad(&mut self, prefer_cut: bool) -> Option<&'static SmallAdFiller> {
        if self.sa_order.is_empty() {
            return None;
        }
        if prefer_cut {
            for off in 0..self.sa_order.len().min(40) {
                let pos = (self.sa_idx + off) % self.sa_order.len();
                let item = &self.bank.small_ads[self.sa_order[pos]];
                if let Some(ref slug) = item.cut {
                    if !self.used_cuts.contains(slug)
                        && self.bank.cuts_dir.join(format!("{slug}.png")).is_file()
                    {
                        let cur = self.sa_idx % self.sa_order.len();
                        self.sa_order.swap(cur, pos);
                        break;
                    }
                }
            }
        }
        let idx = self.sa_order[self.sa_idx % self.sa_order.len()];
        self.sa_idx += 1;
        Some(&self.bank.small_ads[idx])
    }

    fn next_editorial(&mut self) -> Option<&'static EditorialFiller> {
        if self.ed_order.is_empty() {
            return None;
        }
        let idx = self.ed_order[self.ed_idx % self.ed_order.len()];
        self.ed_idx += 1;
        Some(&self.bank.editorials[idx])
    }

    fn next_howto(&mut self) -> Option<&'static HowToFiller> {
        if self.ht_order.is_empty() {
            return None;
        }
        let idx = self.ht_order[self.ht_idx % self.ht_order.len()];
        self.ht_idx += 1;
        Some(&self.bank.howtos[idx])
    }

    fn take_classifieds(&mut self, count: usize) -> Vec<&'static ClassifiedFiller> {
        if self.cl_order.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count.min(self.cl_order.len()) {
            let idx = self.cl_order[self.cl_idx % self.cl_order.len()];
            self.cl_idx += 1;
            out.push(&self.bank.classifieds[idx]);
        }
        out.sort_by(|a, b| a.heading.cmp(&b.heading));
        out
    }

    fn take_cut(&mut self, slug: &str) -> Option<PathBuf> {
        if self.used_cuts.contains(slug) {
            return None;
        }
        let p = self.bank.cuts_dir.join(format!("{slug}.png"));
        if p.is_file() {
            self.used_cuts.insert(slug.to_string());
            Some(p)
        } else {
            None
        }
    }

    fn find_matching_photo(&mut self, text_lower: &str, rng: &mut ChaCha8Rng) -> Option<PathBuf> {
        let mut matches = Vec::new();
        for slug in &self.bank.photo_slugs {
            if self.used_photos.contains(slug) {
                continue;
            }
            if let Some(subjs) = self.bank.photo_subjects.get(slug) {
                if subjs
                    .iter()
                    .any(|s| !s.is_empty() && text_lower.contains(&s.to_ascii_lowercase()))
                {
                    matches.push(slug.clone());
                }
            }
        }
        let chosen = if !matches.is_empty() {
            matches[rng.gen_range(0..matches.len())].clone()
        } else {
            let free: Vec<&String> = self
                .bank
                .photo_slugs
                .iter()
                .filter(|s| !self.used_photos.contains(*s))
                .collect();
            if free.is_empty() {
                return None;
            }
            free[rng.gen_range(0..free.len())].clone()
        };
        self.used_photos.insert(chosen.clone());
        Some(self.bank.photos_dir.join(format!("{chosen}.jpg")))
    }

    fn find_matching_cut(&mut self, text_lower: &str, rng: &mut ChaCha8Rng) -> Option<PathBuf> {
        let mut matches = Vec::new();
        for slug in &self.bank.cut_slugs {
            if self.used_cuts.contains(slug) {
                continue;
            }
            if let Some(subjs) = self.bank.cut_subjects.get(slug) {
                if subjs
                    .iter()
                    .any(|s| !s.is_empty() && text_lower.contains(&s.to_ascii_lowercase()))
                {
                    matches.push(slug.clone());
                }
            }
        }
        if matches.is_empty() {
            return None;
        }
        let chosen = matches[rng.gen_range(0..matches.len())].clone();
        self.used_cuts.insert(chosen.clone());
        Some(self.bank.cuts_dir.join(format!("{chosen}.png")))
    }

    fn pick_small_ad_template(
        &mut self,
        item: &SmallAdFiller,
        has_cut: bool,
        rng: &mut ChaCha8Rng,
    ) -> String {
        let mut opts: Vec<&str> = if has_cut {
            vec!["", "", "double-rule", "display"]
        } else {
            let mut v = vec!["display", "reverse", "double-rule", "ornament", "kicker"];
            let lower_h = format!("{} {}", item.headline, item.offer).to_ascii_lowercase();
            let lower_all = format!("{} {}", lower_h, item.body).to_ascii_lowercase();
            if lower_h.contains('$') || lower_h.contains("free") || lower_h.contains("10c") || lower_h.contains("25c") {
                v.push("burst");
            }
            if lower_all.contains("send") || lower_all.contains("write") || lower_all.contains("mail") {
                v.push("coupon");
            }
            if lower_h.contains("free") {
                v.push("banner");
            }
            v
        };
        let fresh: Vec<&str> = opts
            .iter()
            .copied()
            .filter(|o| !o.is_empty() && !self.used_templates.iter().any(|u| u == o))
            .collect();
        if !fresh.is_empty() {
            opts = fresh;
        }
        let picked = opts[rng.gen_range(0..opts.len())].to_string();
        if !picked.is_empty() {
            self.used_templates.push(picked.clone());
        }
        picked
    }

    fn pick_small_ad_face(&mut self, tp: &TypePreset, rng: &mut ChaCha8Rng) -> serde_json::Value {
        let Some(pool) = tp.typography.get("small_ad_faces").and_then(|v| v.as_array()) else {
            return serde_json::json!({});
        };
        if pool.is_empty() {
            return serde_json::json!({});
        }
        let recent_skip = self
            .used_faces
            .len()
            .saturating_sub(pool.len().saturating_sub(1));
        let recent = &self.used_faces[recent_skip..];
        let fresh: Vec<usize> = (0..pool.len()).filter(|i| !recent.contains(i)).collect();
        let idx = if !fresh.is_empty() {
            fresh[rng.gen_range(0..fresh.len())]
        } else {
            rng.gen_range(0..pool.len())
        };
        self.used_faces.push(idx);

        let mut map = serde_json::Map::new();
        if let Some(arr) = pool[idx].as_array() {
            if let Some(s) = arr.first().and_then(|v| v.as_str()) {
                map.insert("display_font".to_string(), serde_json::json!(s));
            }
            if let Some(s) = arr.get(1).and_then(|v| v.as_str()) {
                map.insert("body_font".to_string(), serde_json::json!(s));
            }
            if let Some(w) = arr.get(2).and_then(|v| v.as_u64()) {
                map.insert("head_weight".to_string(), serde_json::json!(w));
            }
            if let Some(c) = arr.get(3).and_then(|v| v.as_bool()) {
                map.insert("head_caps".to_string(), serde_json::json!(c));
            }
            if let Some(bw) = arr.get(4).and_then(|v| v.as_u64()) {
                map.insert("body_weight".to_string(), serde_json::json!(bw));
            }
            if let Some(bf) = arr.get(5).and_then(|v| v.as_str()) {
                map.insert("bold_font".to_string(), serde_json::json!(bf));
            }
            if let Some(bw) = arr.get(6).and_then(|v| v.as_u64()) {
                map.insert("bold_weight".to_string(), serde_json::json!(bw));
            }
            if let Some(sc) = arr.get(7).and_then(|v| v.as_f64()) {
                let mult = [0.95f64, 1.0, 1.0, 1.05][rng.gen_range(0..4)];
                map.insert("body_scale".to_string(), serde_json::json!(sc * mult));
            }
        }
        serde_json::Value::Object(map)
    }
}

// ============================================================================
// Full Page Composer (Furniture, Column Rules, Ad Placement & Filler)
// ============================================================================

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const WEEKDAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];
const SECTIONS: [&str; 8] = [
    "Workshop & Home",
    "Science & Mechanics",
    "Books & Arts",
    "Town & Country",
    "Letters & Comment",
    "Field & Stream",
    "Hobby & Mail-Order",
    "Home & Garden",
];

struct DateVars {
    year: i32,
    month: &'static str,
    day: i32,
    weekday: &'static str,
    page: i32,
    section: char,
    section_name: String,
}

impl DateVars {
    fn sample(tp: &TypePreset, rng: &mut ChaCha8Rng) -> Self {
        let year = tp
            .layout
            .get("date")
            .and_then(|v| v.get("year"))
            .and_then(|v| v.as_i64())
            .unwrap_or(1960) as i32;
        let month = MONTHS[rng.gen_range(0..12)];
        let day = rng.gen_range(1..=28);
        let weekday = WEEKDAYS[rng.gen_range(0..7)];
        let page = rng.gen_range(12..=140);
        let section = ['A', 'B', 'C', 'D'][rng.gen_range(0..4)];
        let section_name = tp
            .typography
            .get("section_names")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
            .and_then(|a| a[rng.gen_range(0..a.len())].as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| SECTIONS[rng.gen_range(0..SECTIONS.len())].to_string());
        Self {
            year,
            month,
            day,
            weekday,
            page,
            section,
            section_name,
        }
    }

    fn format(&self, tpl: &str) -> String {
        tpl.replace("{year}", &self.year.to_string())
            .replace("{month}", self.month)
            .replace("{MONTH}", &self.month.to_uppercase())
            .replace("{day}", &self.day.to_string())
            .replace("{weekday}", self.weekday)
            .replace("{WEEKDAY}", &self.weekday.to_uppercase())
            .replace("{page}", &self.page.to_string())
            .replace("{section}", &self.section.to_string())
            .replace("{section_name}", &self.section_name)
            .replace("{SECTION_NAME}", &self.section_name.to_uppercase())
    }
}

fn render_furniture_band(
    canvas: &mut PageCanvas,
    band: [f32; 4],
    font_family: &str,
    size_px: f32,
    texts: [&str; 3],
    rule_pos: &str,
    rule_w: f32,
) -> Result<()> {
    let [left, mid, right] = texts;
    let font = ResolvedFont::load(font_family, 400, false)?;
    let [x0, y0, x1, y1] = band;
    let w = x1 - x0;
    let h = y1 - y0;
    let cap_h = size_px * font.cap_height_ratio;
    let baseline = y0 + (h + cap_h) * 0.5;
    let ls = size_px * 0.06;

    if !left.trim().is_empty() {
        canvas.draw_plain_text_rotated(&font, left.trim(), x0, baseline, size_px, ls, false, 0.0, 0.0, 0.0);
    }
    if !mid.trim().is_empty() {
        let mw = measure_plain_text(&font, mid.trim(), size_px, ls);
        canvas.draw_plain_text_rotated(
            &font,
            mid.trim(),
            x0 + (w - mw) * 0.5,
            baseline,
            size_px,
            ls,
            false,
            0.0,
            0.0,
            0.0,
        );
    }
    if !right.trim().is_empty() {
        let rw = measure_plain_text(&font, right.trim(), size_px, ls);
        canvas.draw_plain_text_rotated(&font, right.trim(), x1 - rw, baseline, size_px, ls, false, 0.0, 0.0, 0.0);
    }

    match rule_pos {
        "below" => canvas.draw_hline(x0, x1, y1 - rule_w * 0.5, rule_w),
        "above" => canvas.draw_hline(x0, x1, y0 + rule_w * 0.5, rule_w),
        _ => {}
    }
    Ok(())
}

fn generate_full_page(
    tp: &TypePreset,
    geo: &Geometry,
    spec: Option<&Spec>,
    artwork_path: Option<&Path>,
    slot: &str,
    seed: i64,
) -> Result<GeneratedPage> {
    let mut canvas = PageCanvas::new(geo.w, geo.h)?;
    let mut rng = rng_for(seed, "page_plan");
    let mut filler = PageFillerState::new(seed);
    let date = DateVars::sample(tp, &mut rng);

    // 1. Resolve and render the user's ad (if any).
    let mut ad_rect_f: Option<[f32; 4]> = None;
    let mut is_full_ad = false;

    if spec.is_some() || artwork_path.is_some() {
        let mut slot_rng = rng_for(seed, "page_slot");
        let full_h = geo.content[3] - geo.content[1];
        let rect = if slot == "small-space" {
            if let Some(sp) = spec {
                let probe = slot_rect("small-space", geo, tp, &mut slot_rng, Some(full_h))?;
                let mut mrng = rng_for(seed, "small_space_measure");
                let nh = measure_small_space_height(
                    sp,
                    tp,
                    geo,
                    "ad",
                    probe[2] - probe[0],
                    full_h,
                    &mut mrng,
                )?;
                let hh = nh.clamp(pt2px(48.0, geo.dpi), full_h);
                let mut sr2 = rng_for(seed, "page_slot");
                slot_rect("small-space", geo, tp, &mut sr2, Some(hh))?
            } else {
                slot_rect("small-space", geo, tp, &mut slot_rng, None)?
            }
        } else {
            slot_rect(slot, geo, tp, &mut slot_rng, None)?
        };

        is_full_ad = slot == "full"
            || ((rect[0] - geo.content[0]).abs() < 2.0
                && (rect[1] - geo.content[1]).abs() < 2.0
                && (rect[2] - geo.content[2]).abs() < 2.0
                && (rect[3] - geo.content[3]).abs() < 2.0);

        if let Some(art_path) = artwork_path {
            place_external_artwork_in_rect(&mut canvas, art_path, geo.dpi, rect)?;
        } else if let Some(sp) = spec {
            let mut ad_rng = rng_for(seed, "ad_render");
            render_ad_spec(&mut canvas, sp, tp, geo, "ad", rect, &mut ad_rng)?;
        }
        ad_rect_f = Some(rect);
    }

    // 2. Running head & folio furniture.
    let base_rule = pt2px(
        json_f32(tp.typography.get("rules").and_then(|r| r.get("weight_pt")), 0.4),
        geo.dpi,
    )
    .max(0.75);

    if let Some(hb) = geo.head_band {
        if !is_full_ad {
            if let Some(rh) = tp.typography.get("running_head").and_then(|v| v.as_object()) {
                let mut merged = rh.clone();
                if let Some(vars) = rh.get("variants").and_then(|v| v.as_array()) {
                    if !vars.is_empty() {
                        if let Some(vobj) = vars[rng.gen_range(0..vars.len())].as_object() {
                            for (k, v) in vobj {
                                merged.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
                let font = json_str(merged.get("font")).unwrap_or("TeX Gyre Schola");
                let size_px = pt2px(json_f32(merged.get("size_pt"), 7.0), geo.dpi);
                let left = date.format(
                    merged
                        .get("template_left")
                        .and_then(|v| v.as_str())
                        .unwrap_or(""),
                );
                let mid = date.format(
                    merged
                        .get("template")
                        .and_then(|v| v.as_str())
                        .unwrap_or("{section_name}"),
                );
                let right = date.format(
                    merged
                        .get("template_right")
                        .and_then(|v| v.as_str())
                        .unwrap_or(""),
                );
                let rule_pos = merged
                    .get("rule")
                    .and_then(|v| v.as_str())
                    .unwrap_or("below");
                let _ = render_furniture_band(
                    &mut canvas,
                    hb,
                    font,
                    size_px,
                    [&left, &mid, &right],
                    rule_pos,
                    base_rule,
                );
            }
        }
    }

    if let Some(fb) = geo.folio_band {
        if let Some(fo) = tp.typography.get("folio").and_then(|v| v.as_object()) {
            let mut merged = fo.clone();
            if let Some(vars) = fo.get("variants").and_then(|v| v.as_array()) {
                if !vars.is_empty() {
                    if let Some(vobj) = vars[rng.gen_range(0..vars.len())].as_object() {
                        for (k, v) in vobj {
                            merged.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            let font = json_str(merged.get("font")).unwrap_or("TeX Gyre Schola");
            let size_px = pt2px(json_f32(merged.get("size_pt"), 7.5), geo.dpi);
            let outer = date.format(
                merged
                    .get("template_outer")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{page}"),
            );
            let inner = date.format(
                merged
                    .get("template_inner")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{month} {year}"),
            );
            let mid = date.format(
                merged
                    .get("template_centre")
                    .and_then(|v| v.as_str())
                    .unwrap_or(""),
            );
            let (left, right) = if date.page % 2 == 0 {
                (outer, inner)
            } else {
                (inner, outer)
            };
            let rule_pos = merged
                .get("rule")
                .and_then(|v| v.as_str())
                .unwrap_or("none");
            let _ = render_furniture_band(
                &mut canvas,
                fb,
                font,
                size_px,
                [&left, &mid, &right],
                rule_pos,
                base_rule,
            );
        }
    }

    // 3. Fill remaining page regions if the ad doesn't occupy the entire page.
    if !is_full_ad {
        let is_catalog = tp
            .layout
            .get("kind")
            .and_then(|v| v.as_str())
            .is_some_and(|k| k == "catalog");

        if is_catalog {
            fill_catalog_page(&mut canvas, tp, geo, ad_rect_f, &mut filler, &mut rng)?;
        } else {
            fill_editorial_and_ad_columns(
                &mut canvas,
                tp,
                geo,
                spec,
                ad_rect_f,
                &mut filler,
                &mut rng,
            )?;
        }

        // Draw column rules (e.g., literary-weekly hairline rules, newspaper column rules).
        if geo.column_rule_px > 0.05 {
            draw_column_rules(&mut canvas, geo, ad_rect_f);
        }
    }

    // 4. Reverse page for authentic show-through.
    let show_through = tp
        .layout
        .get("show_through")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let reverse = if show_through {
        build_reverse_for_page(tp, geo, seed)
    } else {
        None
    };

    let art = canvas.into_artwork(geo.dpi, format!("{}:page:{}", tp.name, seed), reverse);
    let ad_rect = ad_rect_f.map(|r| {
        [
            r[0].round() as i32,
            r[1].round() as i32,
            r[2].round() as i32,
            r[3].round() as i32,
        ]
    });

    Ok(GeneratedPage {
        artwork: art,
        slot: slot.to_string(),
        ad_rect,
    })
}

fn place_external_artwork_in_rect(
    canvas: &mut PageCanvas,
    art_path: &Path,
    dpi: f32,
    rect: [f32; 4],
) -> Result<()> {
    let (rgb, alpha) = load_rgba_image(art_path)
        .with_context(|| format!("loading artwork {}", art_path.display()))?;
    let bw = (rect[2] - rect[0]).max(1.0);
    let bh = (rect[3] - rect[1]).max(1.0);
    let scale = (bw / rgb.w as f32).min(bh / rgb.h as f32);
    let tw = (rgb.w as f32 * scale).round().max(1.0) as usize;
    let th = (rgb.h as f32 * scale).round().max(1.0) as usize;
    let ox = (rect[0] + (bw - tw as f32) * 0.5).round() as i32;
    let oy = (rect[1] + (bh - th as f32) * 0.5).round() as i32;

    let r_rgb = resize_rgb(&rgb, tw, th);
    let r_alpha = resize_cov(&alpha, tw, th);
    let split = PageArtwork::from_rgba(&r_rgb, &r_alpha, dpi, "auto", "K");
    if let Some(k) = split.line.get("K") {
        canvas.blit_line_cut(k, ox, oy);
    }
    for mut ph in split.photo {
        ph.box_px[0] += ox as f32;
        ph.box_px[1] += oy as f32;
        canvas.photos.push(ph);
    }
    Ok(())
}

fn draw_column_rules(canvas: &mut PageCanvas, geo: &Geometry, ad_rect: Option<[f32; 4]>) {
    let [_, y0, _, y1] = geo.content;
    for i in 0..geo.cols.saturating_sub(1) {
        let (_, r0) = geo.col_x(i);
        let (l1, _) = geo.col_x(i + 1);
        let rx = 0.5 * (r0 + l1);
        if let Some(ad) = ad_rect {
            if rx > ad[0] + 1.0 && rx < ad[2] - 1.0 {
                // Rule passes through a multi-column ad: draw only above/below it.
                if ad[1] > y0 + geo.gutter {
                    canvas.draw_vline(rx, y0, ad[1] - geo.gutter * 0.5, geo.column_rule_px);
                }
                if ad[3] < y1 - geo.gutter {
                    canvas.draw_vline(rx, ad[3] + geo.gutter * 0.5, y1, geo.column_rule_px);
                }
                continue;
            }
        }
        canvas.draw_vline(rx, y0, y1, geo.column_rule_px);
    }
}

fn fill_editorial_and_ad_columns(
    canvas: &mut PageCanvas,
    tp: &TypePreset,
    geo: &Geometry,
    spec: Option<&Spec>,
    ad_rect: Option<[f32; 4]>,
    filler: &mut PageFillerState,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let [_, y0, _, y1] = geo.content;
    let mut merged_nb = tp
        .layout
        .get("neighbours")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    if let Some(sp) = spec {
        for overlay in [
            sp.typography.get("neighbours"),
            sp.typography.get("filler_mix"),
            sp.extra.get("neighbours"),
            sp.extra.get("filler_mix"),
        ] {
            if let Some(obj) = overlay.and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    merged_nb.insert(k.clone(), v.clone());
                }
            }
        }
    }
    let w_ed = json_f32(merged_nb.get("editorial"), 0.6);
    let w_sa = json_f32(merged_nb.get("small_ads"), 0.3);
    let w_ht = json_f32(merged_nb.get("howto"), 0.1);
    let w_cl = json_f32(merged_nb.get("classified"), 0.0);
    let pic_prob = json_f32(merged_nb.get("pictures"), 0.35);

    // 1. Compute free vertical spans per column.
    let mut col_spans: Vec<Vec<(f32, f32)>> = Vec::with_capacity(geo.cols);
    for c in 0..geo.cols {
        let (cx0, cx1) = geo.col_x(c);
        let mut ys = vec![(y0, y1)];
        if let Some(ad) = ad_rect {
            if ad[0] < cx1 - 1.0 && ad[2] > cx0 + 1.0 {
                let mut next = Vec::new();
                for (a, b) in ys {
                    if ad[1] > a {
                        let top_b = b.min(ad[1] - geo.gutter);
                        if top_b - a > 2.0 {
                            next.push((a, top_b));
                        }
                    }
                    if ad[3] < b {
                        let bot_a = a.max(ad[3] + geo.gutter);
                        if b - bot_a > 2.0 {
                            next.push((bot_a, b));
                        }
                    }
                }
                ys = next;
            }
        }
        col_spans.push(ys);
    }

    // 2. Merge adjacent columns with identical vertical spans into multi-column regions.
    #[derive(Clone)]
    struct Region {
        c0: usize,
        c1: usize,
        rect: [f32; 4],
    }
    let mut regions: Vec<Region> = Vec::new();
    let mut visited: HashSet<(usize, i32, i32)> = HashSet::new();
    for c in 0..geo.cols {
        for &(a, b) in &col_spans[c] {
            let key = (c, a.round() as i32, b.round() as i32);
            if visited.contains(&key) {
                continue;
            }
            let mut c1 = c;
            while c1 + 1 < geo.cols
                && col_spans[c1 + 1]
                    .iter()
                    .any(|&(na, nb)| (na - a).abs() < 2.5 && (nb - b).abs() < 2.5)
            {
                c1 += 1;
            }
            for k in c..=c1 {
                visited.insert((k, a.round() as i32, b.round() as i32));
            }
            regions.push(Region {
                c0: c,
                c1,
                rect: [geo.col_x(c).0, a, geo.col_x(c1).1, b],
            });
        }
    }

    regions.sort_by(|a, b| {
        let wa = a.c1 - a.c0;
        let wb = b.c1 - b.c0;
        wb.cmp(&wa).then_with(|| a.rect[1].total_cmp(&b.rect[1]))
    });

    for reg in regions {
        let h = reg.rect[3] - reg.rect[1];
        if h < pt2px(20.0, geo.dpi) {
            continue;
        }
        let ncol = reg.c1 - reg.c0 + 1;
        let wide = ncol >= 2 && h > pt2px(150.0, geo.dpi);
        let ed_prob = w_ed / (w_ed + w_sa * 0.5).max(1e-6);
        if wide && rng.gen::<f32>() < ed_prob {
            render_editorial_region(
                canvas,
                tp,
                geo,
                EditorialSlot {
                    rect: reg.rect,
                    ncol,
                    pic_prob,
                },
                filler,
                rng,
            )?;
            continue;
        }
        for c in reg.c0..=reg.c1 {
            let (cx0, cx1) = geo.col_x(c);
            fill_single_column_stack(
                canvas,
                tp,
                geo,
                [cx0, reg.rect[1], cx1, reg.rect[3]],
                w_ed,
                w_sa,
                w_ht,
                w_cl,
                pic_prob,
                filler,
                rng,
            )?;
        }
    }

    Ok(())
}

struct EditorialSlot {
    rect: [f32; 4],
    ncol: usize,
    pic_prob: f32,
}

fn render_editorial_region(
    canvas: &mut PageCanvas,
    tp: &TypePreset,
    geo: &Geometry,
    slot: EditorialSlot,
    filler: &mut PageFillerState,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let EditorialSlot {
        rect,
        ncol,
        pic_prob,
    } = slot;
    let Some(story) = filler.next_editorial() else {
        return Ok(());
    };
    let rt = role_typo(tp, "body", geo.dpi);
    let body_fonts = FontSet::load(&rt.body_font, rt.body_weight, None, 700)?;
    let disp_fonts = FontSet::load(&rt.display_font, rt.head_weight, None, rt.head_weight)?;

    let [x0, y0, x1, y1] = rect;
    let w = x1 - x0;
    let h = y1 - y0;
    let mut cy = y0;

    // Headline.
    let body_cap = rt.body_size * body_fonts.regular.cap_height_ratio;
    let target_hs = if ncol == 1 {
        body_cap * 2.4 / disp_fonts.regular.cap_height_ratio
    } else {
        rt.head_sizes_px
            .first()
            .copied()
            .unwrap_or(body_cap * 3.0 / disp_fonts.regular.cap_height_ratio)
    };
    let hs = fit_headline_size(
        &story.headline,
        &disp_fonts,
        w,
        target_hs,
        0.7,
        1.15,
        2,
        0.0,
        rt.head_caps,
    );
    let hl = wrap_paragraph_into_lines(
        &smarten(&story.headline),
        &disp_fonts,
        WrapParams {
            col_w: w,
            size_px: hs,
            leading_px: hs * 1.04,
            letter_spacing_px: 0.0,
            align: Align::Left,
            indent_px: 0.0,
            para_gap_px: 0.0,
            force_caps: rt.head_caps,
        },
        0.0,
        0.0,
        None,
        0.0,
        false,
    );
    let (ny, _) = render_lines(
        canvas,
        &hl,
        &disp_fonts,
        x0,
        cy,
        w,
        Some(y1),
        false,
        rt.head_caps,
        0.0,
        0.0,
        None,
    );
    cy = ny + rt.leading * 0.35;

    // Deck.
    if !story.deck.is_empty() && cy + rt.leading * 2.0 < y1 {
        let ds = rt.body_size * 1.12;
        let dl = wrap_paragraph_into_lines(
            &format!("*{}*", smarten(&story.deck)),
            &body_fonts,
            WrapParams {
                col_w: w,
                size_px: ds,
                leading_px: ds * 1.18,
                letter_spacing_px: 0.0,
                align: Align::Left,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &dl,
            &body_fonts,
            x0,
            cy,
            w,
            Some(y1),
            false,
            false,
            0.0,
            0.0,
            None,
        );
        cy = ny + rt.leading * 0.45;
    }

    // Optional editorial photo or line cut.
    let want_pic = rng.gen::<f32>() < pic_prob && h > pt2px(200.0, geo.dpi);
    if want_pic {
        let ed_pic_kind = tp
            .layout
            .get("editorial_pictures")
            .and_then(|v| v.as_str())
            .unwrap_or("both");
        let story_lower = format!(
            "{} {}",
            story.headline,
            story.paragraphs.first().map(|s| s.as_str()).unwrap_or("")
        )
        .to_ascii_lowercase();
        let chosen: Option<(PathBuf, &str)> = if ed_pic_kind == "photo"
            || (ed_pic_kind == "both" && rng.gen::<f32>() < 0.72)
        {
            filler
                .find_matching_photo(&story_lower, rng)
                .map(|p| (p, "photo"))
                .or_else(|| filler.find_matching_cut(&story_lower, rng).map(|p| (p, "line")))
        } else {
            filler
                .find_matching_cut(&story_lower, rng)
                .map(|p| (p, "line"))
                .or_else(|| filler.find_matching_photo(&story_lower, rng).map(|p| (p, "photo")))
        };

        if let Some((img_path, treatment)) = chosen {
            if let Some(prep) = prepare_image(&img_path, treatment, Some(false), rt.picture_tone) {
                let max_pw = w * if ncol >= 2 { 0.65 } else { 0.96 };
                let max_ph = (y1 - cy) * 0.34;
                let mut ph = (max_pw / prep.aspect.max(0.2)).min(max_ph).min(rt.leading * 14.0);
                let mut pw = ph * prep.aspect;
                if pw > max_pw {
                    pw = max_pw;
                    ph = pw / prep.aspect.max(0.2);
                }
                if ph > rt.leading * 3.0 {
                    let px = x0 + (w - pw) * 0.5;
                    place_prepared_image(canvas, &prep, px, cy, pw, ph, treatment == "photo");
                    if treatment == "photo" && rng.gen::<f32>() < 0.35 {
                        canvas.stroke_rect(
                            [px - 2.0, cy - 2.0, pw + 4.0, ph + 4.0],
                            rt.rule_px.max(0.8),
                            0.0,
                            None,
                        );
                    }
                    cy += ph + rt.leading * 0.6;
                }
            }
        }
    }

    // Gather enough paragraphs to fill the entire multi-column region.
    let mut paras: Vec<String> = story.paragraphs.iter().map(|p| smarten(p)).collect();
    let est_chars_needed =
        ((1.35 * w * (y1 - cy).max(10.0)) / (0.45 * rt.body_size * rt.leading).max(1.0)) as usize + 300;
    let mut guard = 0usize;
    while paras.iter().map(|s| s.len()).sum::<usize>() < est_chars_needed && guard < 8 {
        guard += 1;
        if let Some(nxt) = filler.next_editorial() {
            paras.push(format!("## {}", smarten(&nxt.headline)));
            paras.extend(nxt.paragraphs.iter().map(|p| smarten(p)));
        } else {
            break;
        }
    }

    let col_w = (w - ((ncol.saturating_sub(1)) as f32) * geo.gutter) / (ncol as f32);
    let align = if rt.justify && col_w > rt.body_size * 11.0 {
        Align::Justify
    } else {
        Align::Left
    };
    let all_lines = layout_prose_and_points(
        &paras,
        &[],
        &body_fonts,
        WrapParams {
            col_w,
            size_px: rt.body_size,
            leading_px: rt.leading,
            letter_spacing_px: rt.body_size * rt.letter_spacing_em,
            align,
            indent_px: rt.indent_px,
            para_gap_px: 0.0,
            force_caps: false,
        },
        false,
        0.0,
    );

    // Flow sequentially across the columns top-to-bottom.
    let mut cursor = 0usize;
    let cont_reserve = rt.leading * 1.4;
    for ci in 0..ncol {
        if cursor >= all_lines.len() {
            break;
        }
        let cx = x0 + (ci as f32) * (col_w + geo.gutter);
        let col_limit = if ci + 1 == ncol {
            y1 - cont_reserve
        } else {
            y1
        };
        let (end_y, drawn) = render_lines(
            canvas,
            &all_lines[cursor..],
            &body_fonts,
            cx,
            cy,
            col_w,
            Some(col_limit),
            false,
            false,
            rt.line_dx_px,
            rt.line_dy_px,
            Some(rng),
        );
        cursor += drawn;
        if ci + 1 == ncol && cursor < all_lines.len() && end_y + rt.leading <= y1 {
            let cont_txt = format!("*(Continued on page {})*", rng.gen_range(60..=140));
            let cl = wrap_paragraph_into_lines(
                &cont_txt,
                &body_fonts,
                WrapParams {
                    col_w,
                    size_px: rt.body_size,
                    leading_px: rt.leading,
                    letter_spacing_px: 0.0,
                    align: Align::Right,
                    indent_px: 0.0,
                    para_gap_px: 0.0,
                    force_caps: false,
                },
                0.0,
                0.0,
                None,
                0.0,
                false,
            );
            render_lines(
                canvas,
                &cl,
                &body_fonts,
                cx,
                end_y + rt.leading * 0.2,
                col_w,
                Some(y1),
                false,
                false,
                0.0,
                0.0,
                None,
            );
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fill_single_column_stack(
    canvas: &mut PageCanvas,
    tp: &TypePreset,
    geo: &Geometry,
    rect: [f32; 4],
    w_ed: f32,
    w_sa: f32,
    w_ht: f32,
    w_cl: f32,
    pic_prob: f32,
    filler: &mut PageFillerState,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let [x0, y0, x1, y1] = rect;
    let w = x1 - x0;
    let mut y = y0;
    let gap = geo.gutter * 0.85;
    let mut tries = 0usize;

    while y1 - y > pt2px(52.0, geo.dpi) && tries < 14 {
        tries += 1;
        let room = y1 - y;
        let tot = (w_sa + w_ht + w_cl).max(1e-6);
        let mut r = rng.gen::<f32>();
        if room < pt2px(150.0, geo.dpi) && w_sa > 0.0 {
            r = 0.0;
        } else if room < pt2px(120.0, geo.dpi) {
            break;
        }

        if r > (w_sa + w_ht) / tot {
            // Finish column with classifieds or single-column editorial.
            if w_cl > 0.0
                && !filler.classified_placed
                && !filler.bank.classifieds.is_empty()
                && rng.gen::<f32>() < w_cl / (w_cl + w_ed + 1e-6) * 1.5
            {
                filler.classified_placed = true;
                render_classified_column(canvas, tp, geo, [x0, y, x1, y1], y <= y0 + 2.0, filler, rng)?;
                y = y1;
                break;
            } else if room > pt2px(180.0, geo.dpi) {
                render_editorial_region(
                    canvas,
                    tp,
                    geo,
                    EditorialSlot {
                        rect: [x0, y, x1, y1],
                        ncol: 1,
                        pic_prob: pic_prob * 0.4,
                    },
                    filler,
                    rng,
                )?;
                y = y1;
                break;
            }
            break;
        } else if r < w_sa / tot || filler.bank.howtos.is_empty() {
            // Place a natural-height small ad from the filler bank.
            let prefer_cut = rng.gen::<f32>() < pic_prob.max(0.35);
            let Some(item) = filler.next_small_ad(prefer_cut) else {
                break;
            };
            let cut_path = if prefer_cut {
                item.cut
                    .as_deref()
                    .and_then(|slug| filler.take_cut(slug))
            } else {
                None
            };
            let tpl = filler.pick_small_ad_template(item, cut_path.is_some(), rng);
            let face_ty = filler.pick_small_ad_face(tp, rng);
            let mut sa_spec = build_filler_small_ad_spec(item, &tpl, face_ty, cut_path, rng);

            let mut mrng = rng_for(rng.gen::<i64>(), "sa_measure");
            let mut natural_h =
                measure_small_space_height(&sa_spec, tp, geo, "small_ad", w, room, &mut mrng)?;
            if natural_h > room {
                // Retry with plain display template if fancy template didn't fit remaining room.
                if let Some(obj) = sa_spec.typography.as_object_mut() {
                    obj.insert("template".to_string(), serde_json::json!(""));
                }
                sa_spec.image = None;
                let mut mrng2 = rng_for(rng.gen::<i64>(), "sa_measure2");
                natural_h =
                    measure_small_space_height(&sa_spec, tp, geo, "small_ad", w, room, &mut mrng2)?;
                if natural_h > room {
                    break;
                }
            }
            let bh = natural_h.min(room);
            render_ad_spec(canvas, &sa_spec, tp, geo, "small_ad", [x0, y, x1, y + bh], rng)?;
            y += bh + gap;
        } else {
            // How-to / recipe block.
            let Some(hw) = filler.next_howto() else {
                break;
            };
            let hw_spec = Spec {
                id: format!("ht-{}", rng.gen::<u32>()),
                archetype: "manual".to_string(),
                headline: smarten(&hw.title),
                subhead: smarten(&hw.intro),
                paragraphs: Vec::new(),
                columns: None,
                points: hw.steps.iter().map(|s| smarten(s)).collect(),
                signoff: String::new(),
                mark: String::new(),
                kicker: String::new(),
                image: None,
                coupon: serde_json::json!({}),
                catalog: serde_json::json!({}),
                typography: serde_json::json!({"columns": 1, "justification": "flush-left"}),
                layout_notes: String::new(),
                artwork: None,
                base_dir: PathBuf::from("."),
                extra: Default::default(),
            };
            let used_h = render_ad_spec(canvas, &hw_spec, tp, geo, "body", [x0, y, x1, y1], rng)?;
            y += used_h + gap;
        }
    }

    // Fill any leftover foot space with a short house notice or filler line so there's no bare gap.
    if y1 - y >= pt2px(16.0, geo.dpi) {
        render_short_filler(canvas, tp, geo, [x0, y, x1, y1], filler, rng)?;
    }

    Ok(())
}

fn build_filler_small_ad_spec(
    item: &SmallAdFiller,
    tpl: &str,
    mut face_ty: serde_json::Value,
    cut_path: Option<PathBuf>,
    rng: &mut ChaCha8Rng,
) -> Spec {
    let offer_separate = matches!(
        tpl,
        "display" | "double-rule" | "ornament" | "kicker" | "reverse" | "banner"
    ) && !item.offer.is_empty();
    let body_txt = if offer_separate || item.offer.is_empty() {
        item.body.clone()
    } else {
        format!("{} {}", item.body, item.offer)
    };
    let head_scale = if matches!(tpl, "banner" | "display") {
        0.85
    } else {
        [0.65f64, 0.78, 0.9, 1.0][rng.gen_range(0..4)]
    };
    if let Some(obj) = face_ty.as_object_mut() {
        obj.insert("template".to_string(), serde_json::json!(tpl));
        obj.insert("head_scale".to_string(), serde_json::json!(head_scale));
        obj.insert("columns".to_string(), serde_json::json!(1));
        if offer_separate {
            obj.insert("offer".to_string(), serde_json::json!(item.offer));
        }
    }
    let image = cut_path.map(|p| ImageSpec {
        file: p.to_string_lossy().to_string(),
        treatment: "line".to_string(),
        fit: "contain".to_string(),
        scale: Some([0.8f32, 0.9, 1.0][rng.gen_range(0..3)]),
        caption: None,
        matte: None,
        cutout: None,
        shadow: false,
        repeat: 1,
        captions: None,
    });
    Spec {
        id: format!("sa-{}", rng.gen::<u32>()),
        archetype: "small-space".to_string(),
        headline: smarten(&item.headline),
        subhead: String::new(),
        paragraphs: vec![smarten(&body_txt)],
        columns: None,
        points: Vec::new(),
        signoff: smarten(&item.signoff),
        mark: String::new(),
        kicker: String::new(),
        image,
        coupon: serde_json::json!({}),
        catalog: serde_json::json!({}),
        typography: face_ty,
        layout_notes: String::new(),
        artwork: None,
        base_dir: PathBuf::from("."),
        extra: Default::default(),
    }
}

fn render_classified_column(
    canvas: &mut PageCanvas,
    tp: &TypePreset,
    geo: &Geometry,
    rect: [f32; 4],
    with_title: bool,
    filler: &mut PageFillerState,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let rt = role_typo(tp, "classified", geo.dpi);
    let fonts = FontSet::load(&rt.body_font, rt.body_weight, None, 700)?;
    let [x0, y0, x1, y1] = rect;
    let w = x1 - x0;
    let mut cy = y0;

    if with_title {
        let th = rt.body_size * 1.4;
        let tl = wrap_paragraph_into_lines(
            "**CLASSIFIED**",
            &fonts,
            WrapParams {
                col_w: w,
                size_px: th,
                leading_px: th * 1.2,
                letter_spacing_px: th * 0.08,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: true,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(canvas, &tl, &fonts, x0, cy, w, Some(y1), false, true, 0.0, 0.0, None);
        cy = ny + rt.leading * 0.25;
        canvas.draw_hline(x0, x1, cy, rt.rule_px.max(0.8));
        cy += rt.leading * 0.4;
    }

    let est_items = (((y1 - cy) / rt.leading.max(4.0)) * 0.45).round().max(8.0) as usize;
    let items = filler.take_classifieds(est_items);
    let mut last_heading = "";
    for it in items {
        if cy + rt.leading * 2.0 > y1 {
            break;
        }
        if it.heading != last_heading {
            last_heading = &it.heading;
            let hl = wrap_paragraph_into_lines(
                &format!("**{}**", it.heading.to_uppercase()),
                &fonts,
                WrapParams {
                    col_w: w,
                    size_px: rt.body_size * 1.05,
                    leading_px: rt.leading * 1.15,
                    letter_spacing_px: rt.body_size * 0.06,
                    align: Align::Center,
                    indent_px: 0.0,
                    para_gap_px: 0.0,
                    force_caps: true,
                },
                0.0,
                0.0,
                None,
                0.0,
                false,
            );
            let (ny, _) = render_lines(canvas, &hl, &fonts, x0, cy, w, Some(y1), false, true, 0.0, 0.0, None);
            cy = ny + rt.leading * 0.15;
        }
        let line_txt = format!("**{}** — {}", it.lead.to_uppercase(), smarten(&it.text));
        let ls = wrap_paragraph_into_lines(
            &line_txt,
            &fonts,
            WrapParams {
                col_w: w,
                size_px: rt.body_size,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Justify,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let (ny, _) = render_lines(
            canvas,
            &ls,
            &fonts,
            x0,
            cy,
            w,
            Some(y1),
            false,
            false,
            rt.line_dx_px,
            rt.line_dy_px,
            Some(rng),
        );
        cy = ny + rt.leading * 0.25;
    }
    Ok(())
}

fn render_short_filler(
    canvas: &mut PageCanvas,
    tp: &TypePreset,
    geo: &Geometry,
    rect: [f32; 4],
    filler: &mut PageFillerState,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let [x0, y0, x1, y1] = rect;
    let w = x1 - x0;
    let h = y1 - y0;
    let rt = role_typo(tp, "body", geo.dpi);
    let fonts = FontSet::load(&rt.body_font, rt.body_weight, None, 700)?;

    if h > rt.leading * 4.0 && !filler.bank.shorts.house.is_empty() {
        let item = &filler.bank.shorts.house[rng.gen_range(0..filler.bank.shorts.house.len())];
        canvas.draw_hline(x0 + w * 0.15, x1 - w * 0.15, y0 + rt.leading * 0.4, rt.rule_px);
        let txt = format!("**{}**\n{}", item.head.to_uppercase(), smarten(&item.text));
        let ls = wrap_paragraph_into_lines(
            &txt,
            &fonts,
            WrapParams {
                col_w: w * 0.92,
                size_px: rt.body_size * 0.92,
                leading_px: rt.leading * 0.95,
                letter_spacing_px: 0.0,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let th = lines_total_height(&ls);
        let start_y = y0 + (h - th).max(rt.leading * 0.7) * 0.5;
        render_lines(canvas, &ls, &fonts, x0 + w * 0.04, start_y, w * 0.92, Some(y1), false, false, 0.0, 0.0, None);
    } else if !filler.bank.shorts.line.is_empty() && h > rt.leading * 1.4 {
        let line = &filler.bank.shorts.line[rng.gen_range(0..filler.bank.shorts.line.len())];
        let ls = wrap_paragraph_into_lines(
            &format!("*{}*", smarten(line)),
            &fonts,
            WrapParams {
                col_w: w,
                size_px: rt.body_size * 0.9,
                leading_px: rt.leading,
                letter_spacing_px: 0.0,
                align: Align::Center,
                indent_px: 0.0,
                para_gap_px: 0.0,
                force_caps: false,
            },
            0.0,
            0.0,
            None,
            0.0,
            false,
        );
        let start_y = y0 + (h - lines_total_height(&ls)).max(0.0) * 0.5;
        render_lines(canvas, &ls, &fonts, x0, start_y, w, Some(y1), false, false, 0.0, 0.0, None);
    } else if h > rt.body_size * 1.2 {
        canvas.draw_ornament(x0, y0 + (h - rt.body_size) * 0.5, w, rt.body_size, rt.rule_px);
    }
    Ok(())
}

fn fill_catalog_page(
    canvas: &mut PageCanvas,
    tp: &TypePreset,
    geo: &Geometry,
    ad_rect: Option<[f32; 4]>,
    filler: &mut PageFillerState,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let (gx, gy) = catalog_grid(tp);
    let [x0, y0, x1, y1] = geo.content;
    let cw = (x1 - x0 - ((gx - 1) as f32) * geo.gutter) / (gx as f32);
    let ch = (y1 - y0 - ((gy - 1) as f32) * geo.gutter) / (gy as f32);
    let letters: Vec<char> = "ABCDEFGHJKLMNPRSTUVW".chars().collect();
    let mut li = 0usize;
    let dept_prefix = format!(
        "{} {}",
        rng.gen_range(10..=98),
        ['A', 'B', 'C', 'N', 'R', 'W'][rng.gen_range(0..6)]
    );

    for j in 0..gy {
        for i in 0..gx {
            let cx0 = x0 + (i as f32) * (cw + geo.gutter);
            let cy0 = y0 + (j as f32) * (ch + geo.gutter);
            let r = [cx0, cy0, cx0 + cw, cy0 + ch];
            if let Some(ad) = ad_rect {
                if r[0] < ad[2] - 1.0 && r[2] > ad[0] + 1.0 && r[1] < ad[3] - 1.0 && r[3] > ad[1] + 1.0 {
                    continue;
                }
            }
            let Some(item) = filler.next_small_ad(true) else {
                continue;
            };
            let cut_path = item
                .cut
                .as_deref()
                .and_then(|slug| filler.take_cut(slug));
            let letter = letters.get(li).copied().unwrap_or('X').to_string();
            li += 1;
            let price = {
                let raw = extract_price_badge(&Spec {
                    id: String::new(),
                    archetype: "catalog".to_string(),
                    headline: item.headline.clone(),
                    subhead: String::new(),
                    paragraphs: vec![item.body.clone()],
                    columns: None,
                    points: Vec::new(),
                    signoff: String::new(),
                    mark: String::new(),
                    kicker: String::new(),
                    image: None,
                    coupon: serde_json::json!({}),
                    catalog: serde_json::json!({}),
                    typography: serde_json::json!({"offer": item.offer}),
                    layout_notes: String::new(),
                    artwork: None,
                    base_dir: PathBuf::from("."),
                    extra: Default::default(),
                });
                if raw.starts_with('$') {
                    raw
                } else {
                    format!(
                        "${}.{}",
                        rng.gen_range(1..=29),
                        ["29", "49", "79", "95", "98"][rng.gen_range(0..5)]
                    )
                }
            };
            let spec = Spec {
                id: format!("cat-{i}{j}"),
                archetype: "catalog".to_string(),
                headline: smarten(&item.headline),
                subhead: String::new(),
                paragraphs: vec![smarten(&item.body)],
                columns: None,
                points: Vec::new(),
                signoff: String::new(),
                mark: String::new(),
                kicker: String::new(),
                image: cut_path.map(|p| ImageSpec {
                    file: p.to_string_lossy().to_string(),
                    treatment: "line".to_string(),
                    fit: "contain".to_string(),
                    scale: Some(1.0),
                    caption: None,
                    matte: None,
                    cutout: None,
                    shadow: false,
                    repeat: 1,
                    captions: None,
                }),
                coupon: serde_json::json!({}),
                catalog: serde_json::json!({
                    "letter": letter,
                    "number": format!("{} {}", dept_prefix, rng.gen_range(1000..=9999)),
                    "price": price,
                    "weight": format!("{} lbs.", rng.gen_range(1..=8)),
                }),
                typography: serde_json::json!({}),
                layout_notes: String::new(),
                artwork: None,
                base_dir: PathBuf::from("."),
                extra: Default::default(),
            };
            render_ad_spec(canvas, &spec, tp, geo, "small_ad", r, rng)?;
        }
    }
    Ok(())
}

// ============================================================================
// Lightweight Mirrored Reverse Page for Authentic Show-Through
// ============================================================================

/// Fast procedural reverse-side print coverage (horizontal text bands & box rules in the
/// preset's column grid, horizontally mirrored), taking <2ms while providing realistic
/// paper show-through patterns without running a full second page layout.
fn build_reverse_for_page(tp: &TypePreset, geo: &Geometry, seed: i64) -> Option<GrayImg> {
    let half_w = (geo.w / 2).max(16);
    let half_h = (geo.h / 2).max(16);
    let mut rev_small = GrayImg::zeros(half_w, half_h);
    let mut rng = rng_for(seed.wrapping_add(9973), "reverse_page");

    let [x0, y0, x1, y1] = geo.content;
    let sx = half_w as f32 / geo.w as f32;
    let sy = half_h as f32 / geo.h as f32;
    let lead_px = pt2px(
        json_f32(
            tp.typography
                .get("body")
                .and_then(|b| b.get("leading_pt")),
            10.0,
        ),
        geo.dpi,
    ) * sy;
    let line_h = (lead_px * 0.58).max(1.5);
    let step = lead_px.max(2.5);

    for c in 0..geo.cols {
        let (cx0, cx1) = geo.col_x(c);
        let lx0 = ((cx0 * sx).round() as usize).min(half_w - 1);
        let lx1 = ((cx1 * sx).round() as usize).min(half_w);
        if lx1 <= lx0 + 4 {
            continue;
        }
        let mut yy = y0 * sy;
        let y_end = (y1 * sy).min(half_h as f32);
        while yy + line_h < y_end {
            // Occasional paragraph break or small-ad gap.
            if rng.gen::<f32>() < 0.06 {
                yy += step * 1.4;
                continue;
            }
            let row_start = (yy.round() as usize).min(half_h - 1);
            let row_end = ((yy + line_h).round() as usize).min(half_h);
            let line_end_x = if rng.gen::<f32>() < 0.14 {
                lx0 + (((lx1 - lx0) as f32) * rng.gen_range(0.35..0.88)) as usize
            } else {
                lx1
            };
            // Paint broken word-like ink segments along the line.
            let mut x = lx0;
            while x < line_end_x {
                let word_len = rng.gen_range(4..=18).min(line_end_x - x);
                let val = rng.gen_range(0.28..0.55);
                for py in row_start..row_end {
                    let row = rev_small.row_mut(py);
                    row[x..(x + word_len)].fill(val);
                }
                x += word_len + rng.gen_range(2..=5);
            }
            yy += step;
        }
    }

    // Mirror horizontally and bilinearly resize to full page dimensions.
    let mut mirrored = GrayImg::zeros(half_w, half_h);
    for y in 0..half_h {
        let src = rev_small.row(y);
        let dst = mirrored.row_mut(y);
        for x in 0..half_w {
            dst[half_w - 1 - x] = src[x];
        }
    }
    let _ = (x0, x1);
    Some(resize_bilinear_gray(&mirrored, geo.w, geo.h))
}

fn build_reverse_for_block(
    tp: &TypePreset,
    dpi: f32,
    w: usize,
    h: usize,
    seed: i64,
) -> Option<GrayImg> {
    let show_through = tp
        .layout
        .get("show_through")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    if !show_through {
        return None;
    }
    let geo = Geometry::from_preset(tp, dpi, true);
    let full = build_reverse_for_page(tp, &geo, seed)?;
    let mut out = GrayImg::zeros(w, h);
    let mut rng = rng_for(seed.wrapping_add(313), "reverse_block_crop");
    let ox = if full.w > w {
        rng.gen_range(0..(full.w - w))
    } else {
        0
    };
    let oy = if full.h > h {
        rng.gen_range(0..(full.h - h))
    } else {
        0
    };
    let cw = w.min(full.w);
    let ch = h.min(full.h);
    for y in 0..ch {
        let src = full.row(oy + y);
        let dst = out.row_mut(y);
        dst[..cw].copy_from_slice(&src[ox..ox + cw]);
    }
    Some(out)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::load_spec;
    use std::time::Instant;

    #[test]
    fn test_font_loading_and_variation() {
        let schola = ResolvedFont::load("TeX Gyre Schola", 400, false).expect("load Schola");
        assert!(schola.cap_height_ratio > 0.5);
        let jost_bold = ResolvedFont::load("Jost", 700, false).expect("load Jost 700");
        assert!(jost_bold.face().is_ok());

        let archivo_def = find_face_def("Archivo Gothic").expect("Archivo Gothic FaceDef");
        assert_eq!(archivo_def.default_wdth, Some(88.0));
        let archivo_cached = fonts_cache_dirs().iter().any(|dir| {
            read_font_bytes_cached(&dir.join(archivo_def.repo_dir).join(archivo_def.regular))
                .is_some()
        });
        let archivo_gothic =
            ResolvedFont::load("Archivo Gothic", 780, false).expect("load Archivo Gothic");
        assert!(archivo_gothic.face().is_ok());
        if archivo_cached {
            assert_eq!(archivo_gothic.wdth, Some(88.0));
        } else {
            assert_eq!(archivo_gothic.wdth, None);
        }

        let fallback =
            ResolvedFont::load("Nonexistent Vintage Font XYZ", 400, false).expect("fallback font");
        assert!(fallback.face().is_ok());
    }

    #[test]
    fn test_generate_lost_cat_block_and_page() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let spec_path = manifest.join("../examples/specs/lost-cat.yaml");
        let spec = load_spec(&spec_path).expect("load lost-cat spec");

        let block = generate_artwork(
            "science-mechanics-1960-backpage",
            Some(&spec),
            None,
            "block",
            0,
            None,
            None,
        )
        .expect("lost-cat block");
        assert_eq!(block.slot, "small-space");
        assert!(block.ad_rect.is_some());
        let k = block.artwork.line.get("K").expect("K channel");
        assert!(k.mean() > 0.02, "expected visible ink in block, got {}", k.mean());
        assert!(block.artwork.size_px.0 > 200 && block.artwork.size_px.1 > 200);

        let t0 = Instant::now();
        let page = generate_artwork(
            "science-mechanics-1960-backpage",
            Some(&spec),
            None,
            "page",
            0,
            None,
            None,
        )
        .expect("lost-cat page");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let pk = page.artwork.line.get("K").expect("page K channel");
        assert!(pk.mean() > 0.05, "expected rich ink coverage on full page, got {}", pk.mean());
        assert!(page.ad_rect.is_some());
        assert!(ms < 2000.0, "full page took {ms:.1}ms");
    }

    #[test]
    fn test_generate_one_thing_think_small() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let spec_path = manifest.join("../examples/specs/one-thing.yaml");
        let spec = load_spec(&spec_path).expect("load one-thing spec");

        let page = generate_artwork(
            "literary-weekly-1960-bw",
            Some(&spec),
            None,
            "page",
            0,
            None,
            None,
        )
        .expect("one-thing page");
        assert_eq!(page.slot, "full");
        assert!(
            !page.artwork.photo.is_empty(),
            "think-small should attach lamp.png as a PhotoItem"
        );
        let k = page.artwork.line.get("K").expect("K channel");
        assert!(k.mean() > 0.005, "expected headline/body/mark ink");
    }

    #[test]
    fn test_generate_external_artwork_block() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let art_path = manifest.join("../examples/artwork/free-booklet.png");
        let block = generate_artwork(
            "science-mechanics-1960-backpage",
            None,
            Some(&art_path),
            "block",
            0,
            Some(200.0),
            None,
        )
        .expect("external artwork block");
        let pad = pt2px(18.0, 200.0).round() as usize;
        assert_eq!(block.artwork.size_px, (1100 + 2 * pad, 1400 + 2 * pad));
        assert!(block.artwork.line.get("K").unwrap().mean() > 0.01);
        let src_rgb = block
            .artwork
            .source_rgb
            .as_ref()
            .expect("external artwork block should preserve source_rgb");
        assert_eq!((src_rgb.w, src_rgb.h), block.artwork.size_px);
    }

    #[test]
    fn test_generate_direct_artwork() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let art_path = manifest.join("../examples/artwork/free-booklet.png");
        let page = generate_direct_artwork(&art_path, 300.0, "riso-2c", 7)
            .expect("generate_direct_artwork");
        assert_eq!(page.slot, "artwork");
        assert_eq!(page.artwork.size_px, (1100, 1400));
        assert_eq!(page.ad_rect, Some([0, 0, 1100, 1400]));
        assert_eq!(page.artwork.name, "riso-2c:artwork:7");
        let src = page
            .artwork
            .source_rgb
            .as_ref()
            .expect("source_rgb preserved");
        assert_eq!((src.w, src.h), (1100, 1400));
        assert_eq!(page.artwork.photo.len(), 1);
    }

    #[test]
    fn test_all_presets_and_archetypes() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let recipe = load_spec(&manifest.join("../examples/specs/recipe-card.yaml"))
            .expect("load recipe-card");

        // Manual / recipe card on science-mechanics
        let rpage = generate_artwork(
            "science-mechanics-1960-backpage",
            Some(&recipe),
            None,
            "page",
            3,
            None,
            None,
        )
        .expect("recipe page");
        assert!(rpage.artwork.line.get("K").unwrap().mean() > 0.04);

        // Coupon archetype
        let coupon_spec = Spec {
            id: "test-coupon".to_string(),
            archetype: "coupon".to_string(),
            headline: "Free 32-Page Workshop Catalog".to_string(),
            subhead: String::new(),
            paragraphs: vec!["Mail this coupon today for our illustrated handbook.".to_string()],
            columns: None,
            points: Vec::new(),
            signoff: "Fairview Tool Co., Dept. 4, Fairview, Ohio".to_string(),
            mark: String::new(),
            kicker: String::new(),
            image: None,
            coupon: serde_json::json!({"offer": "SEND NO MONEY", "fields": ["Name", "Address", "City", "State"]}),
            catalog: serde_json::json!({}),
            typography: serde_json::json!({}),
            layout_notes: String::new(),
            artwork: None,
            base_dir: PathBuf::from("."),
            extra: Default::default(),
        };
        let cblock = generate_artwork(
            "science-mechanics-1960-backpage",
            Some(&coupon_spec),
            None,
            "block",
            1,
            None,
            None,
        )
        .expect("coupon block");
        assert!(cblock.artwork.line.get("K").unwrap().mean() > 0.01);

        // Filler-only pages on all 5 presets
        for preset in [
            "science-mechanics-1960-backpage",
            "literary-weekly-1960-bw",
            "newspaper-1961",
            "mail-order-catalog-1963",
            "general-weekly-1962-4c",
        ] {
            let t0 = Instant::now();
            let pg = generate_artwork(preset, None, None, "page", 7, Some(150.0), None)
                .unwrap_or_else(|e| panic!("preset {preset} failed: {e}"));
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let cov = pg.artwork.line.get("K").unwrap().mean();
            assert!(cov > 0.01, "preset {preset} low ink coverage {cov}");
            eprintln!("preset {preset}: {}x{}, cov={cov:.3}, photos={}, {ms:.1}ms",
                pg.artwork.size_px.0, pg.artwork.size_px.1, pg.artwork.photo.len());
        }
    }
}
