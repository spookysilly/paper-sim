//! Declarative recipe and composable print primitive step schema.
//!
//! Supports both canonical tagged step definitions and ergonomic shorthand forms
//! in YAML/JSON recipes and `--append` CLI step specs.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Context, Result};
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};

// ============================================================================
// Default helpers
// ============================================================================

fn default_recipe_name() -> String {
    "untitled".to_string()
}

fn default_dpi() -> f32 {
    300.0
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_substrate_color() -> [f32; 3] {
    [0.955, 0.935, 0.88]
}

fn default_yellowing() -> f32 {
    0.05
}

fn default_edge_yellowing() -> f32 {
    0.06
}

fn default_grain() -> f32 {
    0.025
}

fn default_fibres() -> f32 {
    0.28
}

fn default_mottle() -> f32 {
    0.025
}

fn default_specks() -> f32 {
    0.15
}

fn default_flecks() -> f32 {
    0.05
}

fn default_hairs() -> f32 {
    0.05
}

fn default_toning() -> f32 {
    0.01
}

fn default_ucr() -> f32 {
    0.55
}

fn default_lum_name() -> String {
    "ink".to_string()
}

fn default_lum_color() -> [f32; 3] {
    [0.08, 0.08, 0.08]
}

fn default_am_lpi() -> f32 {
    65.0
}

fn default_dot_shape() -> String {
    "round".to_string()
}

fn default_dot_gain() -> f32 {
    0.14
}

fn default_gain_compensation() -> f32 {
    0.55
}

fn default_dot_roughness_um() -> f32 {
    6.0
}

fn default_min_dot() -> f32 {
    0.02
}

fn default_shadow_plug() -> f32 {
    0.04
}

fn default_stochastic_grain() -> f32 {
    0.34
}

fn default_stochastic_lpi() -> f32 {
    78.0
}

fn default_dither_algorithm() -> String {
    "atkinson".to_string()
}

fn default_dot_px() -> f32 {
    2.0
}

fn default_dither_contrast() -> f32 {
    1.15
}

fn default_crush_contrast() -> f32 {
    1.45
}

fn default_crush_gamma() -> f32 {
    1.15
}

fn default_crush_threshold() -> f32 {
    0.48
}

fn default_crush_midtone_breakup() -> f32 {
    0.35
}

fn default_flat_softness() -> f32 {
    0.05
}

fn default_overprint_multiply() -> f32 {
    0.95
}

fn default_light_angle() -> f32 {
    135.0
}

fn default_deboss_depth() -> f32 {
    0.85
}

fn default_deboss_width_um() -> f32 {
    165.0
}

fn default_plate_pressure_var() -> f32 {
    0.18
}

fn default_pressure_mm() -> f32 {
    35.0
}

fn is_default_pressure_mm(v: &f32) -> bool {
    *v == default_pressure_mm()
}

fn default_mottle_mm() -> f32 {
    10.0
}

fn is_default_mottle_mm(v: &f32) -> bool {
    *v == default_mottle_mm()
}

// ============================================================================
// Color deserializers (accept [r, g, b] in 0..1 or 0..255, or "#rrggbb")
// ============================================================================

fn parse_color_value(val: &serde_json::Value) -> std::result::Result<[f32; 3], String> {
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if let Some(hex) = trimmed.strip_prefix('#') {
            if hex.len() == 6 {
                let r = u8::from_str_radix(&hex[0..2], 16)
                    .map_err(|_| format!("invalid hex color {s:?}"))?;
                let g = u8::from_str_radix(&hex[2..4], 16)
                    .map_err(|_| format!("invalid hex color {s:?}"))?;
                let b = u8::from_str_radix(&hex[4..6], 16)
                    .map_err(|_| format!("invalid hex color {s:?}"))?;
                return Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
            }
        }
        return Err(format!("expected [r, g, b] or '#rrggbb', got {s:?}"));
    }
    if let Some(arr) = val.as_array() {
        if arr.len() != 3 {
            return Err(format!("expected 3 RGB components, got {}", arr.len()));
        }
        let mut rgb = [0.0f32; 3];
        for (i, item) in arr.iter().enumerate() {
            let x = item
                .as_f64()
                .ok_or_else(|| format!("RGB component [{i}] must be a number"))? as f32;
            if !x.is_finite() || !(0.0..=255.0).contains(&x) {
                return Err(format!("RGB component {x} must be finite in 0..1 or 0..255"));
            }
            rgb[i] = x;
        }
        if rgb[0].max(rgb[1]).max(rgb[2]) > 1.0 {
            rgb = [rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0];
        }
        return Ok(rgb);
    }
    Err("expected [r, g, b] or '#rrggbb'".to_string())
}

fn de_color<'de, D>(deserializer: D) -> std::result::Result<[f32; 3], D::Error>
where
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    parse_color_value(&val).map_err(de::Error::custom)
}

fn de_opt_color<'de, D>(deserializer: D) -> std::result::Result<Option<[f32; 3]>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => parse_color_value(&v).map(Some).map_err(de::Error::custom),
    }
}

fn de_color_map<'de, D>(
    deserializer: D,
) -> std::result::Result<HashMap<String, [f32; 3]>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = HashMap::<String, serde_json::Value>::deserialize(deserializer)?;
    let mut out = HashMap::with_capacity(raw.len());
    for (k, v) in raw {
        let col = parse_color_value(&v).map_err(de::Error::custom)?;
        out.insert(k, col);
    }
    Ok(out)
}

// ============================================================================
// Recipe & PipelineStep
// ============================================================================

/// A declarative multi-stage print pipeline recipe.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    #[serde(default = "default_recipe_name")]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub type_preset: Option<String>,
    #[serde(default = "default_dpi")]
    pub dpi: f32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default, deserialize_with = "deserialize_steps")]
    pub steps: Vec<PipelineStep>,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            name: default_recipe_name(),
            description: String::new(),
            type_preset: None,
            dpi: default_dpi(),
            seed: 0,
            steps: Vec::new(),
        }
    }
}

impl Recipe {
    pub fn to_yaml(&self) -> Result<String> {
        serde_yaml::to_string(self).context("serializing Recipe to YAML")
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self).context("serializing Recipe to JSON")
    }
}

/// One composable physical print primitive step.
#[derive(Clone, Debug)]
pub enum PipelineStep {
    Substrate(SubstrateStep),
    Separate(SeparateStep),
    Screen(ScreenStep),
    Transfer(TransferStep),
    Deposit(DepositStep),
    SheetFx(SheetFxStep),
    Flatten(FlattenStep),
}

impl Serialize for PipelineStep {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(1))?;
        match self {
            Self::Substrate(v) => map.serialize_entry("substrate", v)?,
            Self::Separate(v) => map.serialize_entry("separate", v)?,
            Self::Screen(v) => map.serialize_entry("screen", v)?,
            Self::Transfer(v) => map.serialize_entry("transfer", v)?,
            Self::Deposit(v) => map.serialize_entry("deposit", v)?,
            Self::SheetFx(v) => map.serialize_entry("sheet_fx", v)?,
            Self::Flatten(v) => map.serialize_entry("flatten", v)?,
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for PipelineStep {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let val = serde_json::Value::deserialize(deserializer)?;
        parse_step_value(val).map_err(de::Error::custom)
    }
}

impl PipelineStep {
    /// Return the canonical stage name for timings and diagnostics.
    pub fn stage_name(&self) -> &'static str {
        match self {
            Self::Substrate(_) => "substrate",
            Self::Separate(_) => "separate",
            Self::Screen(_) => "screen",
            Self::Transfer(_) => "transfer",
            Self::Deposit(_) => "deposit",
            Self::SheetFx(_) => "sheet_fx",
            Self::Flatten(_) => "flatten",
        }
    }
}

// ============================================================================
// 1. Substrate
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SubstrateStep {
    #[serde(deserialize_with = "de_color")]
    pub color: [f32; 3],
    pub yellowing: f32,
    pub edge_yellowing: f32,
    pub grain: f32,
    pub fibres: f32,
    pub mottle: f32,
    /// Paper mottle blotch size in mm (10 = historical default).
    #[serde(default = "default_mottle_mm", skip_serializing_if = "is_default_mottle_mm")]
    pub mottle_mm: f32,
    pub creases: i32,
    pub fold: f32,
    pub specks: f32,
    pub flecks: f32,
    pub hairs: f32,
    pub toning: f32,
    pub show_through: f32,
    pub edge_wear: f32,
}

impl Default for SubstrateStep {
    fn default() -> Self {
        Self {
            color: default_substrate_color(),
            yellowing: default_yellowing(),
            edge_yellowing: default_edge_yellowing(),
            grain: default_grain(),
            fibres: default_fibres(),
            mottle: default_mottle(),
            mottle_mm: default_mottle_mm(),
            creases: 0,
            fold: 0.0,
            specks: default_specks(),
            flecks: default_flecks(),
            hairs: default_hairs(),
            toning: default_toning(),
            show_through: 0.0,
            edge_wear: 0.0,
        }
    }
}

// ============================================================================
// 2. Separate
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpotDrumSpec {
    pub name: String,
    #[serde(deserialize_with = "de_color")]
    pub color: [f32; 3],
    #[serde(default = "default_one")]
    pub density: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum SeparateStep {
    Cmyk {
        #[serde(default = "default_ucr")]
        ucr: f32,
        #[serde(default)]
        gcr: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        black_start: Option<f32>,
        #[serde(default = "default_true")]
        keyline_k: bool,
        #[serde(default)]
        ben_day: f32,
        #[serde(
            default,
            deserialize_with = "de_color_map",
            skip_serializing_if = "HashMap::is_empty"
        )]
        ink_colors: HashMap<String, [f32; 3]>,
        #[serde(default, skip_serializing_if = "HashMap::is_empty")]
        ink_density: HashMap<String, f32>,
    },
    SpotDrums {
        #[serde(default)]
        drums: Vec<SpotDrumSpec>,
    },
    Luminance {
        #[serde(default = "default_lum_name")]
        name: String,
        #[serde(default = "default_lum_color", deserialize_with = "de_color")]
        color: [f32; 3],
        #[serde(default = "default_one")]
        density: f32,
        #[serde(default = "default_one")]
        contrast: f32,
        #[serde(default = "default_one")]
        gamma: f32,
        #[serde(
            default,
            deserialize_with = "de_opt_color",
            skip_serializing_if = "Option::is_none"
        )]
        accent_color: Option<[f32; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        accent_name: Option<String>,
    },
}

// ============================================================================
// 3. Screen
// ============================================================================

#[derive(Clone, Debug, Serialize)]
pub struct ScreenStep {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plates: Option<Vec<String>>,
    #[serde(flatten)]
    pub method: ScreenMethod,
}

impl<'de> Deserialize<'de> for ScreenStep {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut map = serde_json::Map::<String, serde_json::Value>::deserialize(deserializer)?;
        let plates = match map.remove("plates") {
            Some(v) => Option::<Vec<String>>::deserialize(v).map_err(de::Error::custom)?,
            None => None,
        };
        let method = ScreenMethod::deserialize(serde_json::Value::Object(map))
            .map_err(de::Error::custom)?;
        validate_screen_method(&method).map_err(de::Error::custom)?;
        Ok(Self { plates, method })
    }
}

pub fn validate_dot_shape(shape: &str) -> Result<()> {
    match shape {
        "round" | "elliptical" | "square" | "line" => Ok(()),
        other => bail!(
            "unknown dot_shape {other:?} (expected one of: round, elliptical, square, line)"
        ),
    }
}

pub fn validate_dither_algorithm(algorithm: &str) -> Result<()> {
    match algorithm.to_ascii_lowercase().as_str() {
        "atkinson" | "floyd-steinberg" | "floyd_steinberg" | "fs" | "bayer" => Ok(()),
        other => bail!(
            "unknown dither algorithm {other:?} (expected one of: atkinson, floyd-steinberg, bayer)"
        ),
    }
}

pub fn validate_screen_method(method: &ScreenMethod) -> Result<()> {
    match method {
        ScreenMethod::AmHalftone { dot_shape, .. } => validate_dot_shape(dot_shape),
        ScreenMethod::Dither { algorithm, .. } => validate_dither_algorithm(algorithm),
        ScreenMethod::StochasticGrain { .. }
        | ScreenMethod::ThresholdCrush { .. }
        | ScreenMethod::Flat { .. } => Ok(()),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScreenMethod {
    AmHalftone {
        #[serde(default = "default_am_lpi")]
        lpi: f32,
        #[serde(default = "default_dot_shape")]
        dot_shape: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        angle: Option<f32>,
        #[serde(default, skip_serializing_if = "HashMap::is_empty")]
        angles: HashMap<String, f32>,
        #[serde(default = "default_dot_gain")]
        dot_gain: f32,
        #[serde(default = "default_gain_compensation")]
        gain_compensation: f32,
        #[serde(default = "default_dot_roughness_um")]
        dot_roughness_um: f32,
        #[serde(default = "default_min_dot")]
        min_dot: f32,
        #[serde(default = "default_shadow_plug")]
        shadow_plug: f32,
    },
    StochasticGrain {
        #[serde(default = "default_stochastic_grain")]
        grain: f32,
        #[serde(default = "default_stochastic_lpi")]
        lpi: f32,
    },
    Dither {
        #[serde(default = "default_dither_algorithm")]
        algorithm: String,
        #[serde(default = "default_dot_px")]
        dot_px: f32,
        #[serde(default = "default_dither_contrast")]
        contrast: f32,
    },
    ThresholdCrush {
        #[serde(default = "default_crush_contrast")]
        contrast: f32,
        #[serde(default = "default_crush_gamma")]
        gamma: f32,
        #[serde(default = "default_crush_threshold")]
        threshold: f32,
        #[serde(default = "default_crush_midtone_breakup")]
        midtone_breakup: f32,
    },
    Flat {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threshold: Option<f32>,
        #[serde(default = "default_flat_softness")]
        softness: f32,
    },
}

// ============================================================================
// 4. Transfer
// ============================================================================

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MisregisterSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset_um: Option<[f32; 2]>,
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    pub offsets_um: HashMap<String, [f32; 2]>,
    pub jitter_um: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InkBleedSpec {
    pub bleed_um: f32,
    pub fiber_wick: f32,
    pub edge_roughness_um: f32,
}

impl Default for InkBleedSpec {
    fn default() -> Self {
        Self {
            bleed_um: 85.0,
            fiber_wick: 0.30,
            edge_roughness_um: 6.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SquashHaloSpec {
    pub strength: f32,
    pub rim_width_um: f32,
}

impl Default for SquashHaloSpec {
    fn default() -> Self {
        Self {
            strength: 0.55,
            rim_width_um: 45.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WoodgrainSpec {
    pub strength: f32,
    pub min_area_px: f32,
    pub angle_deg: f32,
}

impl Default for WoodgrainSpec {
    fn default() -> Self {
        Self {
            strength: 0.38,
            min_area_px: 12.0,
            angle_deg: 0.0,
        }
    }
}

/// Uneven ink lay inside solids: cloudy film mottle, thin film, pinholes and
/// roller starvation. Acts on plate density/coverage weighted by distance
/// inside solids, so thin lines and small type are left intact. Intended to
/// run on continuous plates (before `screen`); after a screen it reads solids
/// from a lightly blurred coverage. All-zero / default = exact no-op.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InkLaySpec {
    pub solid_mottle: f32,
    pub mottle_mm: f32,
    pub solid_density: f32,
    pub pinholes: f32,
    pub pinhole_clustering: f32,
    pub starvation: f32,
    #[serde(deserialize_with = "de_starvation_dir")]
    pub starvation_dir: String,
}

fn de_starvation_dir<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let s = String::deserialize(deserializer)?;
    match s.as_str() {
        "x" | "y" => Ok(s),
        other => Err(de::Error::custom(format!(
            "starvation_dir must be \"x\" or \"y\", got {other:?}"
        ))),
    }
}

impl Default for InkLaySpec {
    fn default() -> Self {
        Self {
            solid_mottle: 0.0,
            mottle_mm: 5.0,
            solid_density: 1.0,
            pinholes: 0.0,
            pinhole_clustering: 0.0,
            starvation: 0.0,
            starvation_dir: "y".to_string(),
        }
    }
}

impl InkLaySpec {
    /// True when every effect is disabled (the step is an exact no-op).
    pub fn is_noop(&self) -> bool {
        self.solid_mottle <= 0.0
            && self.solid_density == 1.0
            && self.pinholes <= 0.0
            && self.starvation <= 0.0
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TransferStep {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plates: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub misregister: Option<MisregisterSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ink_bleed: Option<InkBleedSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub squash_halo: Option<SquashHaloSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub woodgrain: Option<WoodgrainSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ink_lay: Option<InkLaySpec>,
}

// ============================================================================
// 5. Deposit
// ============================================================================

#[derive(Clone, Debug, Serialize)]
pub struct DepositStep {
    #[serde(default = "default_true")]
    pub clear_plates: bool,
    #[serde(flatten)]
    pub mode: DepositMode,
}

impl<'de> Deserialize<'de> for DepositStep {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut map = serde_json::Map::<String, serde_json::Value>::deserialize(deserializer)?;
        let clear_plates = match map.remove("clear_plates") {
            Some(v) => bool::deserialize(v).map_err(de::Error::custom)?,
            None => default_true(),
        };
        let mode = DepositMode::deserialize(serde_json::Value::Object(map))
            .map_err(de::Error::custom)?;
        Ok(Self { clear_plates, mode })
    }
}

impl Default for DepositStep {
    fn default() -> Self {
        Self {
            clear_plates: true,
            mode: DepositMode::Translucent {
                overprint_multiply: default_overprint_multiply(),
                ink_grain: 0.0,
                trapping: 0.0,
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum DepositMode {
    Translucent {
        #[serde(default = "default_overprint_multiply")]
        overprint_multiply: f32,
        #[serde(default)]
        ink_grain: f32,
        #[serde(default)]
        trapping: f32,
    },
    DebossRelief {
        #[serde(default = "default_deboss_depth")]
        depth: f32,
        #[serde(default = "default_deboss_width_um")]
        width_um: f32,
        #[serde(default = "default_light_angle")]
        light_angle_deg: f32,
        #[serde(default = "default_plate_pressure_var")]
        plate_pressure_var: f32,
        /// Wavelength of the platen pressure variation in mm (35 = historical default).
        #[serde(default = "default_pressure_mm", skip_serializing_if = "is_default_pressure_mm")]
        pressure_mm: f32,
    },
}

// ============================================================================
// 6. SheetFx
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RollerMarksFx {
    pub strength: f32,
    pub smudge: f32,
}

impl Default for RollerMarksFx {
    fn default() -> Self {
        Self {
            strength: 0.25,
            smudge: 0.15,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThermalHeadFx {
    pub heat_banding: f32,
    pub nozzle_streaks: f32,
    pub fade: f32,
    pub dot_px: f32,
}

impl Default for ThermalHeadFx {
    fn default() -> Self {
        Self {
            heat_banding: 0.18,
            nozzle_streaks: 0.25,
            fade: 0.12,
            dot_px: 2.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct XeroxCopyFx {
    pub generations: u32,
    pub contrast: f32,
    pub gamma: f32,
    pub threshold: f32,
    pub midtone_breakup: f32,
    pub toner_mottle: f32,
    pub speckle: f32,
    pub streaks: f32,
    pub border_shadow: f32,
    pub skew_per_gen_deg: f32,
    #[serde(deserialize_with = "de_color")]
    pub toner_color: [f32; 3],
    pub color_ghost: f32,
    #[serde(
        default,
        deserialize_with = "de_opt_color",
        skip_serializing_if = "Option::is_none"
    )]
    pub paper_color: Option<[f32; 3]>,
}

impl Default for XeroxCopyFx {
    fn default() -> Self {
        Self {
            generations: 2,
            contrast: 1.65,
            gamma: 1.05,
            threshold: 0.48,
            midtone_breakup: 0.42,
            toner_mottle: 0.22,
            speckle: 0.32,
            streaks: 0.28,
            border_shadow: 0.55,
            skew_per_gen_deg: 0.25,
            toner_color: [0.06, 0.06, 0.07],
            color_ghost: 0.0,
            paper_color: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DebossSheetFx {
    pub depth: f32,
    pub light_angle_deg: f32,
    pub width_um: f32,
}

impl Default for DebossSheetFx {
    fn default() -> Self {
        Self {
            depth: 0.75,
            light_angle_deg: 135.0,
            width_um: 165.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScanFx {
    pub blur_um: f32,
    pub noise: f32,
    pub noise_px: f32,
    pub chroma_noise: f32,
    pub skew_deg: f32,
    pub lighting_falloff: f32,
    pub lighting_angle_deg: f32,
    pub edge_shade: f32,
    pub jpeg_quality: i32,
    pub grey: bool,
}

impl Default for ScanFx {
    fn default() -> Self {
        Self {
            blur_um: 18.0,
            noise: 0.005,
            noise_px: 0.7,
            chroma_noise: 0.20,
            skew_deg: 0.0,
            lighting_falloff: 0.04,
            lighting_angle_deg: 30.0,
            edge_shade: 0.04,
            jpeg_quality: 0,
            grey: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SheetFxStep {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roller_marks: Option<RollerMarksFx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thermal_head: Option<ThermalHeadFx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xerox_copy: Option<XeroxCopyFx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deboss_sheet: Option<DebossSheetFx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scan: Option<ScanFx>,
}

// ============================================================================
// 7. Flatten
// ============================================================================

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FlattenStep {}

// ============================================================================
// Ergonomic Canonical + Shorthand Step Deserialization
// ============================================================================

const CANONICAL_KEYS: [&str; 7] = [
    "substrate",
    "separate",
    "screen",
    "transfer",
    "deposit",
    "sheet_fx",
    "flatten",
];

const SHEET_FX_SHORTHANDS: [&str; 5] = [
    "roller_marks",
    "thermal_head",
    "xerox_copy",
    "deboss_sheet",
    "scan",
];

const TRANSFER_SHORTHANDS: [&str; 5] = [
    "misregister",
    "ink_bleed",
    "squash_halo",
    "woodgrain",
    "ink_lay",
];

fn normalize_null_object(v: serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Null => serde_json::Value::Object(serde_json::Map::new()),
        other => other,
    }
}

/// Parse a `serde_json::Value` representing a canonical or shorthand `PipelineStep`.
pub fn parse_step_value(val: serde_json::Value) -> Result<PipelineStep> {
    match val {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed == "flatten" {
                return Ok(PipelineStep::Flatten(FlattenStep {}));
            }
            if trimmed == "substrate" {
                return Ok(PipelineStep::Substrate(SubstrateStep::default()));
            }
            if SHEET_FX_SHORTHANDS.contains(&trimmed) {
                let mut m = serde_json::Map::new();
                m.insert(
                    trimmed.to_string(),
                    serde_json::Value::Object(serde_json::Map::new()),
                );
                let fx: SheetFxStep = serde_json::from_value(serde_json::Value::Object(m))
                    .with_context(|| format!("parsing sheet_fx shorthand {trimmed:?}"))?;
                return Ok(PipelineStep::SheetFx(fx));
            }
            if TRANSFER_SHORTHANDS.contains(&trimmed) {
                let mut m = serde_json::Map::new();
                m.insert(
                    trimmed.to_string(),
                    serde_json::Value::Object(serde_json::Map::new()),
                );
                let tr: TransferStep = serde_json::from_value(serde_json::Value::Object(m))
                    .with_context(|| format!("parsing transfer shorthand {trimmed:?}"))?;
                return Ok(PipelineStep::Transfer(tr));
            }
            bail!(
                "unknown step {trimmed:?} (expected one of: {} or shorthand: {}, {})",
                CANONICAL_KEYS.join(", "),
                SHEET_FX_SHORTHANDS.join(", "),
                TRANSFER_SHORTHANDS.join(", ")
            );
        }
        serde_json::Value::Object(mut map) => {
            if map.is_empty() {
                bail!(
                    "empty step object (expected one of: {})",
                    CANONICAL_KEYS.join(", ")
                );
            }

            // Single canonical top-level key
            if map.len() == 1 {
                let key = map.keys().next().cloned().unwrap();
                if CANONICAL_KEYS.contains(&key.as_str()) {
                    let inner = map.remove(&key).unwrap();
                    return match key.as_str() {
                        "flatten" => {
                            let step: FlattenStep =
                                serde_json::from_value(normalize_null_object(inner))
                                    .context("parsing 'flatten' step")?;
                            Ok(PipelineStep::Flatten(step))
                        }
                        "substrate" => {
                            let step: SubstrateStep =
                                serde_json::from_value(normalize_null_object(inner))
                                    .context("parsing 'substrate' step")?;
                            Ok(PipelineStep::Substrate(step))
                        }
                        "separate" => {
                            let step: SeparateStep = serde_json::from_value(inner)
                                .context("parsing 'separate' step")?;
                            Ok(PipelineStep::Separate(step))
                        }
                        "screen" => {
                            let step: ScreenStep =
                                serde_json::from_value(inner).context("parsing 'screen' step")?;
                            Ok(PipelineStep::Screen(step))
                        }
                        "transfer" => {
                            let step: TransferStep =
                                serde_json::from_value(normalize_null_object(inner))
                                    .context("parsing 'transfer' step")?;
                            Ok(PipelineStep::Transfer(step))
                        }
                        "deposit" => {
                            let inner_norm = normalize_null_object(inner);
                            if inner_norm
                                .as_object()
                                .map(|o| o.is_empty())
                                .unwrap_or(false)
                            {
                                Ok(PipelineStep::Deposit(DepositStep::default()))
                            } else {
                                let step: DepositStep = serde_json::from_value(inner_norm)
                                    .context("parsing 'deposit' step")?;
                                Ok(PipelineStep::Deposit(step))
                            }
                        }
                        "sheet_fx" => {
                            let step: SheetFxStep =
                                serde_json::from_value(normalize_null_object(inner))
                                    .context("parsing 'sheet_fx' step")?;
                            Ok(PipelineStep::SheetFx(step))
                        }
                        _ => unreachable!(),
                    };
                }
            }

            // Shorthand: all keys are sheet_fx effect names
            let all_sheet_fx = map
                .keys()
                .all(|k| SHEET_FX_SHORTHANDS.contains(&k.as_str()));
            if all_sheet_fx {
                let norm: serde_json::Map<String, serde_json::Value> = map
                    .into_iter()
                    .map(|(k, v)| (k, normalize_null_object(v)))
                    .collect();
                let fx: SheetFxStep = serde_json::from_value(serde_json::Value::Object(norm))
                    .context("parsing sheet_fx shorthand step")?;
                return Ok(PipelineStep::SheetFx(fx));
            }

            // Shorthand: transfer defect keys (with optional "plates")
            let has_transfer_key = map
                .keys()
                .any(|k| TRANSFER_SHORTHANDS.contains(&k.as_str()));
            let all_transfer_keys = map
                .keys()
                .all(|k| k == "plates" || TRANSFER_SHORTHANDS.contains(&k.as_str()));
            if has_transfer_key && all_transfer_keys {
                let norm: serde_json::Map<String, serde_json::Value> = map
                    .into_iter()
                    .map(|(k, v)| {
                        if k == "plates" {
                            (k, v)
                        } else {
                            (k, normalize_null_object(v))
                        }
                    })
                    .collect();
                let tr: TransferStep = serde_json::from_value(serde_json::Value::Object(norm))
                    .context("parsing transfer shorthand step")?;
                return Ok(PipelineStep::Transfer(tr));
            }

            let keys: Vec<String> = map.keys().cloned().collect();
            bail!(
                "unknown step key(s) {:?} (expected one of: {} or shorthand: {}, {})",
                keys,
                CANONICAL_KEYS.join(", "),
                SHEET_FX_SHORTHANDS.join(", "),
                TRANSFER_SHORTHANDS.join(", ")
            );
        }
        other => {
            bail!(
                "invalid step value {other}: expected a step mapping or \"flatten\""
            );
        }
    }
}

/// Custom serde deserializer for `Recipe.steps` that supports canonical and shorthand step forms.
pub fn deserialize_steps<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<PipelineStep>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = Option::<Vec<serde_json::Value>>::deserialize(deserializer)?.unwrap_or_default();
    let mut out = Vec::with_capacity(raw.len());
    for (idx, item) in raw.into_iter().enumerate() {
        let step = parse_step_value(item)
            .map_err(|e| de::Error::custom(format!("steps[{idx}]: {e:#}")))?;
        out.push(step);
    }
    Ok(out)
}

/// Parse a single CLI/API step specification from JSON or YAML (supporting canonical and shorthand forms).
pub fn parse_step_spec(raw: &str) -> Result<PipelineStep> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("empty step specification");
    }
    let val: serde_json::Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => serde_yaml::from_str(trimmed)
            .map_err(|e| anyhow!("invalid step spec {raw:?}: {e}"))?,
    };
    parse_step_value(val).with_context(|| format!("parsing step spec {raw:?}"))
}
