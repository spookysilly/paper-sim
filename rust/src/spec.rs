use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Deserializer, Serialize};

use crate::model::{list_presets, presets_dir};

pub const ARCHETYPES: [&str; 7] = [
    "think-small",
    "long-copy",
    "small-space",
    "catalog",
    "coupon",
    "manual",
    "headline-only",
];

pub const ARCHETYPE_ALIASES: [(&str, &str); 14] = [
    ("thinksmall", "think-small"),
    ("small", "think-small"),
    ("bernbach", "think-small"),
    ("longcopy", "long-copy"),
    ("ogilvy", "long-copy"),
    ("classified", "small-space"),
    ("back-page", "small-space"),
    ("smallspace", "small-space"),
    ("mail-order", "small-space"),
    ("headline", "headline-only"),
    ("steps", "manual"),
    ("instructions", "manual"),
    ("recipe", "manual"),
    ("notice", "small-space"),
];

pub const TREATMENTS: [&str; 3] = ["photo", "line", "cutout"];
pub const FITS: [&str; 4] = ["contain", "cover", "width", "height"];

pub fn resolve_archetype(raw: &str) -> String {
    let norm = raw.trim().to_ascii_lowercase().replace([' ', '_'], "-");
    for (alias, target) in ARCHETYPE_ALIASES {
        if norm == alias {
            return target.to_string();
        }
    }
    norm
}

/// Convert typewriter punctuation into printer's marks:
/// curly quotes, apostrophes, em-dashes, en-dashes between digits, and ellipses.
pub fn smarten(s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    let step1 = s
        .replace("...", "\u{2026}")
        .replace("---", "\u{2014}")
        .replace("--", "\u{2014}");

    let chars: Vec<char> = step1.chars().collect();
    let mut out = String::with_capacity(step1.len() + 16);

    for i in 0..chars.len() {
        let ch = chars[i];
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = if i + 1 < chars.len() {
            Some(chars[i + 1])
        } else {
            None
        };

        match ch {
            '-' if prev.is_some_and(|c| c.is_ascii_digit())
                && next.is_some_and(|c| c.is_ascii_digit()) =>
            {
                out.push('\u{2013}');
            }
            '"' => {
                let is_open = match prev {
                    None => true,
                    Some(p) => p.is_whitespace() || matches!(p, '(' | '[' | '\u{2014}'),
                };
                out.push(if is_open { '\u{201c}' } else { '\u{201d}' });
            }
            '\'' => {
                let is_open = match prev {
                    None => true,
                    Some(p) => p.is_whitespace() || matches!(p, '(' | '[' | '\u{2014}'),
                };
                out.push(if is_open { '\u{2018}' } else { '\u{2019}' });
            }
            other => out.push(other),
        }
    }

    out
}

// ================================================================================================
// Ad / Page Spec
// ================================================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageSpec {
    pub file: String,
    pub treatment: String,
    pub fit: String,
    pub scale: Option<f32>,
    pub caption: Option<String>,
    pub matte: Option<String>,
    pub cutout: Option<bool>,
    pub shadow: bool,
    pub repeat: usize,
    pub captions: Option<Vec<String>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spec {
    pub id: String,
    pub archetype: String,
    pub headline: String,
    pub subhead: String,
    pub paragraphs: Vec<String>,
    pub columns: Option<Vec<Vec<String>>>,
    pub points: Vec<String>,
    pub signoff: String,
    pub mark: String,
    pub kicker: String,
    pub image: Option<ImageSpec>,
    pub coupon: serde_json::Value,
    pub catalog: serde_json::Value,
    pub typography: serde_json::Value,
    pub layout_notes: String,
    pub artwork: Option<String>,
    pub base_dir: PathBuf,
    #[serde(default)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl Spec {
    /// Resolve a relative asset path against `self.base_dir` (expanding leading `~/`).
    pub fn resolve(&self, rel: &str) -> PathBuf {
        let p = expand_tilde(rel);
        if p.is_absolute() {
            p
        } else {
            self.base_dir.join(p)
        }
    }

    pub fn all_text(&self) -> String {
        let mut parts: Vec<&str> = Vec::new();
        if !self.headline.is_empty() {
            parts.push(&self.headline);
        }
        if !self.subhead.is_empty() {
            parts.push(&self.subhead);
        }
        for p in &self.paragraphs {
            if !p.is_empty() {
                parts.push(p);
            }
        }
        if let Some(cols) = &self.columns {
            for col in cols {
                for p in col {
                    if !p.is_empty() {
                        parts.push(p);
                    }
                }
            }
        }
        for p in &self.points {
            if !p.is_empty() {
                parts.push(p);
            }
        }
        if !self.signoff.is_empty() {
            parts.push(&self.signoff);
        }
        if !self.mark.is_empty() {
            parts.push(&self.mark);
        }
        parts.join(" ")
    }
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

fn val_as_string(v: Option<&serde_json::Value>) -> String {
    match v {
        None | Some(serde_json::Value::Null) => String::new(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

fn split_paragraphs_str(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for line in s.trim().lines() {
        if line.trim().is_empty() {
            if !cur.is_empty() {
                out.push(cur.join(" "));
                cur.clear();
            }
        } else {
            cur.push(line.trim());
        }
    }
    if !cur.is_empty() {
        out.push(cur.join(" "));
    }
    out
}

fn parse_paras(v: Option<&serde_json::Value>) -> Vec<String> {
    match v {
        None | Some(serde_json::Value::Null) => Vec::new(),
        Some(serde_json::Value::String(s)) => split_paragraphs_str(s),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| {
                let s = val_as_string(Some(item))
                    .trim()
                    .replace('\n', " ");
                if s.is_empty() {
                    None
                } else {
                    Some(s)
                }
            })
            .collect(),
        Some(other) => {
            let s = other.to_string().trim().to_string();
            if s.is_empty() {
                Vec::new()
            } else {
                vec![s]
            }
        }
    }
}

fn strip_numbered_prefix(s: &str) -> Option<String> {
    let trimmed = s.trim_start();
    let mut chars = trimmed.char_indices();
    let mut digits = 0usize;
    let mut punct_idx = None;
    for (idx, ch) in &mut chars {
        if ch.is_ascii_digit() {
            digits += 1;
        } else if digits > 0 && (ch == '.' || ch == ')') {
            punct_idx = Some(idx);
            break;
        } else {
            return None;
        }
    }
    let idx = punct_idx?;
    let rest = &trimmed[idx + 1..];
    if rest.starts_with(char::is_whitespace) {
        Some(rest.trim_start().to_string())
    } else {
        None
    }
}

fn split_numbered(paras: Vec<String>) -> (Vec<String>, Vec<String>) {
    let numbered_count = paras
        .iter()
        .filter(|p| strip_numbered_prefix(p).is_some())
        .count();
    if numbered_count >= 2 {
        let mut prose = Vec::new();
        let mut pts = Vec::new();
        for p in paras {
            if let Some(stripped) = strip_numbered_prefix(&p) {
                pts.push(stripped);
            } else {
                prose.push(p);
            }
        }
        (prose, pts)
    } else {
        (paras, Vec::new())
    }
}

fn strip_trailing_paren(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.ends_with(')') {
        if let Some(open) = trimmed.rfind('(') {
            return trimmed[..open].trim_end().to_string();
        }
    }
    trimmed.to_string()
}

fn is_image_ext(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".svg"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

fn pick_image_path(raw: &str, base: &Path) -> String {
    let s = raw.trim();
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '/' | '~' | '-' | '_') {
            cur.push(ch);
        } else {
            if is_image_ext(&cur) {
                tokens.push(cur.clone());
            }
            cur.clear();
        }
    }
    if is_image_ext(&cur) {
        tokens.push(cur);
    }
    if tokens.is_empty() {
        return s.to_string();
    }
    let exists: Vec<&String> = tokens
        .iter()
        .filter(|t| {
            let p = expand_tilde(t);
            if p.is_absolute() {
                p.exists()
            } else {
                base.join(p).exists()
            }
        })
        .collect();
    let filtered: Vec<&String> = exists
        .iter()
        .copied()
        .filter(|t| {
            let stem = Path::new(t)
                .file_stem()
                .and_then(|x| x.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            !(stem.contains("spot")
                || stem.contains("mask")
                || stem.contains("alpha")
                || stem.contains("sep"))
        })
        .collect();
    let pool: Vec<&String> = if !filtered.is_empty() {
        filtered
    } else if !exists.is_empty() {
        exists
    } else {
        tokens.iter().collect()
    };
    let is_chain = s.contains("->") || s.contains('\u{2192}');
    let picked = if is_chain {
        pool.last().copied()
    } else {
        pool.first().copied()
    };
    picked.cloned().unwrap_or_else(|| s.to_string())
}

fn normalize_treatment(raw: &str) -> String {
    let tr = raw.trim().to_ascii_lowercase();
    if TREATMENTS.contains(&tr.as_str()) {
        return tr;
    }
    if tr.contains("line cut")
        || tr.contains("line art")
        || tr.contains("line block")
        || tr.contains("line drawing")
        || tr.split(|c: char| !c.is_alphanumeric()).any(|w| w == "pen")
    {
        "line".to_string()
    } else if tr.contains("cut") && tr.contains("out") {
        "cutout".to_string()
    } else {
        "photo".to_string()
    }
}

fn normalize_fit(raw: &str) -> String {
    let f = raw.trim().to_ascii_lowercase();
    if FITS.contains(&f.as_str()) {
        f
    } else {
        "contain".to_string()
    }
}

fn parse_image_spec(v: Option<&serde_json::Value>, base: &Path) -> Result<Option<ImageSpec>> {
    let Some(v) = v else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    if let Some(s) = v.as_str() {
        if s.trim().to_ascii_lowercase().starts_with("none") {
            return Ok(None);
        }
        return Ok(Some(ImageSpec {
            file: pick_image_path(s, base),
            treatment: "photo".to_string(),
            fit: "contain".to_string(),
            scale: None,
            caption: None,
            matte: None,
            cutout: None,
            shadow: true,
            repeat: 1,
            captions: None,
        }));
    }
    let Some(obj) = v.as_object() else {
        bail!("image: expected a mapping {{file, treatment, fit}} or a path");
    };
    let file_raw = val_as_string(obj.get("file"));
    if file_raw.trim().is_empty() {
        bail!("image.file: required when image is given");
    }
    if file_raw.trim().to_ascii_lowercase().starts_with("none") {
        return Ok(None);
    }

    let file = pick_image_path(&file_raw, base);
    let treatment = obj
        .get("treatment")
        .and_then(|x| x.as_str())
        .map(normalize_treatment)
        .unwrap_or_else(|| "photo".to_string());
    let fit = obj
        .get("fit")
        .and_then(|x| x.as_str())
        .map(normalize_fit)
        .unwrap_or_else(|| "contain".to_string());
    let scale = obj
        .get("scale")
        .and_then(|x| x.as_f64())
        .map(|x| x as f32);
    let caption = obj
        .get("caption")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let matte = obj
        .get("matte")
        .and_then(|x| x.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string());
    let cutout = obj.get("cutout").and_then(|x| x.as_bool());
    let shadow = obj.get("shadow").and_then(|x| x.as_bool()).unwrap_or(true);
    let captions = obj.get("captions").and_then(|x| x.as_array()).map(|arr| {
        arr.iter()
            .map(|c| val_as_string(Some(c)))
            .collect::<Vec<String>>()
    });
    let cap_len = captions.as_ref().map_or(0, Vec::len);
    let repeat_raw = obj
        .get("repeat")
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .unwrap_or(0);
    let repeat = repeat_raw.max(cap_len).max(1);

    Ok(Some(ImageSpec {
        file,
        treatment,
        fit,
        scale,
        caption,
        matte,
        cutout,
        shadow,
        repeat,
        captions,
    }))
}

/// Load and normalize a YAML/JSON ad spec from `path`.
pub fn load_spec(path: &Path) -> Result<Spec> {
    let txt = std::fs::read_to_string(path)
        .with_context(|| format!("reading spec {}", path.display()))?;
    let val: serde_json::Value = serde_yaml::from_str(&txt)
        .with_context(|| format!("parsing spec YAML {}", path.display()))?;
    let Some(d) = val.as_object() else {
        bail!("spec {}: top level must be a mapping", path.display());
    };

    let base_dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };

    let mut id = val_as_string(d.get("id").or_else(|| d.get("slug")))
        .trim()
        .to_string();
    if id.is_empty() {
        id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
    }
    if id.is_empty() {
        bail!("spec {}: id is required", path.display());
    }

    let artwork = d
        .get("artwork")
        .and_then(|x| x.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let has_top_points = d
        .get("points")
        .and_then(|x| x.as_array())
        .is_some_and(|a| !a.is_empty());
    let arch_raw = val_as_string(d.get("archetype"));
    let arch_raw = if arch_raw.trim().is_empty() && has_top_points {
        "manual".to_string()
    } else {
        arch_raw
    };
    let archetype = if arch_raw.trim().is_empty() {
        if artwork.is_some() {
            "manual".to_string()
        } else {
            bail!(
                "spec {}: archetype is required (one of {})",
                path.display(),
                ARCHETYPES.join(", ")
            );
        }
    } else {
        let resolved = resolve_archetype(&arch_raw);
        if artwork.is_none() && !ARCHETYPES.contains(&resolved.as_str()) {
            bail!(
                "spec {}: archetype {:?} is not one of {}",
                path.display(),
                resolved,
                ARCHETYPES.join(", ")
            );
        }
        resolved
    };

    // Body / columns / paragraphs / points
    let mut columns: Option<Vec<Vec<String>>> = None;
    let mut points: Vec<String> = d
        .get("points")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|item| val_as_string(Some(item)).trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let mut paragraphs: Vec<String> = Vec::new();

    if let Some(cols_arr) = d.get("columns").and_then(|v| v.as_array()) {
        if !cols_arr.is_empty() && cols_arr.iter().all(|c| c.is_array()) {
            columns = Some(
                cols_arr
                    .iter()
                    .map(|c| {
                        c.as_array()
                            .unwrap()
                            .iter()
                            .map(|p| smarten(val_as_string(Some(p)).trim()))
                            .collect()
                    })
                    .collect(),
            );
        }
    }

    let body = d.get("body").or_else(|| d.get("copy"));
    match body {
        Some(serde_json::Value::Object(bmap)) => {
            paragraphs = parse_paras(bmap.get("paragraphs").or_else(|| bmap.get("text")));
            if let Some(pts) = bmap
                .get("points")
                .or_else(|| bmap.get("facts"))
                .or_else(|| bmap.get("steps"))
                .and_then(|v| v.as_array())
            {
                for item in pts {
                    let s = val_as_string(Some(item)).trim().to_string();
                    if !s.is_empty() {
                        points.push(s);
                    }
                }
            }
        }
        Some(serde_json::Value::Array(arr))
            if !arr.is_empty() && arr.iter().all(|c| c.is_array()) =>
        {
            columns = Some(
                arr.iter()
                    .map(|c| {
                        c.as_array()
                            .unwrap()
                            .iter()
                            .map(|p| smarten(val_as_string(Some(p)).trim()))
                            .collect()
                    })
                    .collect(),
            );
        }
        other => {
            paragraphs = parse_paras(other);
        }
    }

    if points.is_empty() && (archetype == "long-copy" || archetype == "manual") {
        let (prose, extracted) = split_numbered(paragraphs);
        paragraphs = prose;
        points = extracted;
    }

    let paragraphs = paragraphs.into_iter().map(|p| smarten(&p)).collect();
    let points = points.into_iter().map(|p| smarten(&p)).collect();

    let image = parse_image_spec(
        d.get("image")
            .or_else(|| d.get("photo"))
            .or_else(|| d.get("product")),
        &base_dir,
    )?;

    let mut coupon = d
        .get("coupon")
        .cloned()
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| serde_json::json!({}));
    if !coupon.is_object() {
        bail!("spec {}: coupon must be a mapping", path.display());
    }
    if archetype == "coupon" && coupon.as_object().is_some_and(|m| m.is_empty()) {
        coupon = serde_json::json!({"fields": ["Name", "Address", "City", "State"]});
    }

    let catalog = d
        .get("catalog")
        .cloned()
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| serde_json::json!({}));
    if !catalog.is_object() {
        bail!("spec {}: catalog must be a mapping", path.display());
    }

    let typography = d
        .get("typography")
        .cloned()
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| serde_json::json!({}));
    if !typography.is_object() {
        bail!("spec {}: typography must be a mapping", path.display());
    }

    let headline = smarten(val_as_string(d.get("headline")).trim());
    let subhead = smarten(val_as_string(d.get("subhead")).trim());
    let signoff = smarten(val_as_string(d.get("signoff")).trim());
    let kicker = smarten(val_as_string(d.get("kicker")).trim());
    let mark = strip_trailing_paren(&val_as_string(d.get("mark")));
    let layout_notes = val_as_string(d.get("layout_notes").or_else(|| d.get("notes")));

    const KNOWN_KEYS: &[&str] = &[
        "id",
        "slug",
        "archetype",
        "host",
        "place",
        "headline",
        "subhead",
        "body",
        "columns",
        "points",
        "signoff",
        "mark",
        "image",
        "photo",
        "product",
        "coupon",
        "catalog",
        "typography",
        "layout_notes",
        "artwork",
        "title",
        "notes",
        "kicker",
        "caption",
        "seed",
        "lpi",
        "press",
        "group",
        "pitch",
        "copy",
        "sources",
        "fail_under",
        "opts",
        "kind",
    ];
    let mut extra = BTreeMap::new();
    for (k, v) in d {
        if !KNOWN_KEYS.contains(&k.as_str()) {
            extra.insert(k.clone(), v.clone());
        }
    }

    Ok(Spec {
        id,
        archetype,
        headline,
        subhead,
        paragraphs,
        columns,
        points,
        signoff,
        mark,
        kicker,
        image,
        coupon,
        catalog,
        typography,
        layout_notes,
        artwork,
        base_dir,
        extra,
    })
}

// ================================================================================================
// Typography Preset (`presets/*.type.yaml`)
// ================================================================================================

fn de_vec_or_null<'de, D, T>(deserializer: D) -> std::result::Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}

fn de_value_or_empty_obj<'de, D>(
    deserializer: D,
) -> std::result::Result<serde_json::Value, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<serde_json::Value>::deserialize(deserializer)? {
        Some(serde_json::Value::Null) | None => Ok(serde_json::json!({})),
        Some(v) => Ok(v),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MarginsIn {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

impl Default for MarginsIn {
    fn default() -> Self {
        Self {
            top: 0.5,
            right: 0.5,
            bottom: 0.6,
            left: 0.5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TypePage {
    pub width_in: f32,
    pub height_in: f32,
    pub dpi: Option<f32>,
    pub margins_in: MarginsIn,
}

impl Default for TypePage {
    fn default() -> Self {
        Self {
            width_in: 8.5,
            height_in: 11.0,
            dpi: None,
            margins_in: MarginsIn::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TypeGrid {
    pub columns: usize,
    pub gutter_pt: f32,
    pub column_rule_pt: f32,
}

impl Default for TypeGrid {
    fn default() -> Self {
        Self {
            columns: 3,
            gutter_pt: 12.0,
            column_rule_pt: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TypePreset {
    pub name: String,
    #[serde(deserialize_with = "de_vec_or_null")]
    pub aliases: Vec<String>,
    pub description: String,
    pub page: TypePage,
    pub grid: TypeGrid,
    #[serde(deserialize_with = "de_value_or_empty_obj")]
    pub typography: serde_json::Value,
    #[serde(deserialize_with = "de_value_or_empty_obj")]
    pub layout: serde_json::Value,
}

impl Default for TypePreset {
    fn default() -> Self {
        Self {
            name: String::new(),
            aliases: Vec::new(),
            description: String::new(),
            page: TypePage::default(),
            grid: TypeGrid::default(),
            typography: serde_json::json!({}),
            layout: serde_json::json!({}),
        }
    }
}

/// List all `*.type.yaml` presets in `presets_dir()`.
pub fn list_type_presets() -> Result<Vec<TypePreset>> {
    let dir = presets_dir();
    let entries = std::fs::read_dir(&dir)
        .with_context(|| format!("reading presets directory {}", dir.display()))?;
    let mut out = Vec::new();
    for entry in entries {
        let path = entry?.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !path.is_file() || !fname.ends_with(".type.yaml") {
            continue;
        }
        let txt = std::fs::read_to_string(&path)
            .with_context(|| format!("reading type preset {}", path.display()))?;
        let mut tp: TypePreset = serde_yaml::from_str(&txt)
            .with_context(|| format!("parsing type preset {}", path.display()))?;
        if tp.name.is_empty() {
            tp.name = fname.trim_end_matches(".type.yaml").to_string();
        }
        out.push(tp);
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Load a `presets/*.type.yaml` preset by file path, canonical name, alias, or filename.
pub fn load_type_preset(name: &str) -> Result<TypePreset> {
    let direct = Path::new(name);
    if direct.is_file() {
        let txt = std::fs::read_to_string(direct)
            .with_context(|| format!("reading type preset {}", direct.display()))?;
        let mut tp: TypePreset = serde_yaml::from_str(&txt)
            .with_context(|| format!("parsing type preset {}", direct.display()))?;
        if tp.name.is_empty() {
            if let Some(fname) = direct.file_name().and_then(|s| s.to_str()) {
                tp.name = fname
                    .trim_end_matches(".type.yaml")
                    .trim_end_matches(".yaml")
                    .to_string();
            }
        }
        return Ok(tp);
    }

    let dir = presets_dir();
    let target = name.trim();
    let target_file = format!("{target}.type.yaml");
    let entries = std::fs::read_dir(&dir)
        .with_context(|| format!("reading presets directory {}", dir.display()))?;

    let mut available = Vec::new();
    for entry in entries {
        let path = entry?.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !path.is_file() || !fname.ends_with(".type.yaml") {
            continue;
        }
        let txt = std::fs::read_to_string(&path)
            .with_context(|| format!("reading type preset {}", path.display()))?;
        let mut tp: TypePreset = serde_yaml::from_str(&txt)
            .with_context(|| format!("parsing type preset {}", path.display()))?;
        if tp.name.is_empty() {
            tp.name = fname.trim_end_matches(".type.yaml").to_string();
        }
        if tp.name == target
            || tp.aliases.iter().any(|a| a == target)
            || fname == target_file
            || fname == target
        {
            return Ok(tp);
        }
        available.push(tp.name);
    }

    // Fallback: alias might be declared in the print preset `.yaml` (e.g. `newsprint-1961`).
    if let Ok(presets) = list_presets() {
        if let Some(info) = presets.iter().find(|info| {
            info.name == target
                || info.aliases.iter().any(|a| a == target)
                || info.path.file_stem().and_then(|s| s.to_str()) == Some(target)
        }) {
            if let Some(tpath) = &info.type_path {
                let txt = std::fs::read_to_string(tpath)
                    .with_context(|| format!("reading type preset {}", tpath.display()))?;
                let mut tp: TypePreset = serde_yaml::from_str(&txt)
                    .with_context(|| format!("parsing type preset {}", tpath.display()))?;
                if tp.name.is_empty() {
                    tp.name = info.name.clone();
                }
                return Ok(tp);
            }
        }
    }

    available.sort();
    bail!(
        "no preset typography for {:?} (available: {})",
        name,
        available.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spec_preserves_extra_top_level_fields() {
        let dir = std::env::temp_dir();
        let path = dir.join("papel_test_extra_spec.yaml");
        let yaml = r#"
id: extra-test
archetype: small-space
headline: "Special Offer"
body: "Write today."
slot: quarter
offer: "$1.95 postpaid"
neighbours: { editorial: 0.2, small_ads: 0.8 }
filler_mix: { small_ads: 1.0, editorial: 0.0 }
"#;
        std::fs::write(&path, yaml).expect("write temp spec");
        let sp = load_spec(&path).expect("load spec");
        let _ = std::fs::remove_file(&path);
        assert_eq!(sp.extra.get("slot").and_then(|v| v.as_str()), Some("quarter"));
        assert_eq!(
            sp.extra.get("offer").and_then(|v| v.as_str()),
            Some("$1.95 postpaid")
        );
        assert!(sp.extra.get("neighbours").is_some_and(|v| v.is_object()));
        assert!(sp.extra.get("filler_mix").is_some_and(|v| v.is_object()));
    }
}
