//! Print process metadata, slider definitions, preset ordering, stackable passes, and live parameter session.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use papel::model::{list_presets, load_preset, PressParams};
use papel::pipeline::{
    DebossSheetFx, DyeBleedFx, PipelineStep, Recipe, RollerMarksFx, SheetFxStep, ThermalHeadFx,
    XeroxCopyFx,
};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessKind {
    CmykOffset,
    Riso,
    Xerox,
    Letterpress,
    Screenprint,
    Mimeograph,
    Thermal,
}

impl ProcessKind {
    pub fn from_params(params: &PressParams) -> Self {
        match params.active_process_name() {
            Some("riso") => Self::Riso,
            Some("xerox") => Self::Xerox,
            Some("letterpress") => Self::Letterpress,
            Some("screenprint") => Self::Screenprint,
            Some("mimeograph") => Self::Mimeograph,
            Some("thermal") => Self::Thermal,
            _ => Self::CmykOffset,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::CmykOffset => "CMYK / Offset",
            Self::Riso => "Risograph",
            Self::Xerox => "Xerox",
            Self::Letterpress => "Letterpress",
            Self::Screenprint => "Screenprint",
            Self::Mimeograph => "Mimeograph",
            Self::Thermal => "Thermal",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SliderId {
    // Core (always shown)
    Seed,
    PaperYellowing,
    PaperGrain,
    PaperFibres,
    ScanBlur,
    ScanNoise,
    // CMYK / Offset
    CmykLpi,
    CmykDotGain,
    CmykPlateDrift,
    CmykInkSpread,
    // Risograph
    RisoInkGrain,
    RisoDrumDrift,
    RisoRollerMarks,
    RisoSmudge,
    RisoOverprint,
    // Xerox
    XeroxGenerations,
    XeroxContrast,
    XeroxSpeckle,
    XeroxStreaks,
    XeroxBorderShadow,
    // Letterpress
    LetterpressDeboss,
    LetterpressLightAngle,
    LetterpressSquashHalo,
    LetterpressWoodgrain,
    // Screenprint
    ScreenOpacity,
    ScreenMeshTooth,
    ScreenSqueegee,
    ScreenPlateShift,
    // Mimeograph
    MimeoBleed,
    MimeoFiberWick,
    MimeoSpiritFade,
    MimeoEdgeWashout,
    // Thermal
    ThermalDotPx,
    ThermalHeatBanding,
    ThermalNozzleStreaks,
    ThermalFade,
    // Composable Stack Passes
    StackXeroxGenerations,
    StackDebossDepth,
    StackDyeBleedUm,
    StackThermalBanding,
    StackRollerMarks,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StackPassId {
    XeroxRecopy,
    DebossRelief,
    DyeBleed,
    ThermalBanding,
    RollerTracks,
}

impl StackPassId {
    pub const ALL: [Self; 5] = [
        Self::XeroxRecopy,
        Self::DebossRelief,
        Self::DyeBleed,
        Self::ThermalBanding,
        Self::RollerTracks,
    ];

    pub fn chip_label(self) -> &'static str {
        match self {
            Self::XeroxRecopy => "+ Xerox Recopy",
            Self::DebossRelief => "+ Deboss Relief",
            Self::DyeBleed => "+ Dye Bleed",
            Self::ThermalBanding => "+ Thermal Band",
            Self::RollerTracks => "+ Roller Tracks",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::XeroxRecopy => "xerox",
            Self::DebossRelief => "deboss",
            Self::DyeBleed => "bleed",
            Self::ThermalBanding => "thermal",
            Self::RollerTracks => "roller",
        }
    }

    pub fn slider_spec(self) -> &'static SliderSpec {
        match self {
            Self::XeroxRecopy => &STACK_SLIDERS[0],
            Self::DebossRelief => &STACK_SLIDERS[1],
            Self::DyeBleed => &STACK_SLIDERS[2],
            Self::ThermalBanding => &STACK_SLIDERS[3],
            Self::RollerTracks => &STACK_SLIDERS[4],
        }
    }

    fn physical_order(self) -> u8 {
        match self {
            Self::DyeBleed => 0,
            Self::RollerTracks => 1,
            Self::ThermalBanding => 2,
            Self::DebossRelief => 3,
            Self::XeroxRecopy => 4,
        }
    }
}

/// Composable post-deposit sheet passes stackable on top of any preset or recipe.
#[derive(Clone, Debug, PartialEq)]
pub struct StackPasses {
    pub xerox_recopy: bool,
    pub xerox_generations: f32,
    pub deboss_relief: bool,
    pub deboss_depth: f32,
    pub dye_bleed: bool,
    pub dye_bleed_um: f32,
    pub thermal_banding: bool,
    pub thermal_banding_amt: f32,
    pub roller_tracks: bool,
    pub roller_marks_amt: f32,
}

impl Default for StackPasses {
    fn default() -> Self {
        Self {
            xerox_recopy: false,
            xerox_generations: 2.0,
            deboss_relief: false,
            deboss_depth: 0.75,
            dye_bleed: false,
            dye_bleed_um: 160.0,
            thermal_banding: false,
            thermal_banding_amt: 0.60,
            roller_tracks: false,
            roller_marks_amt: 0.45,
        }
    }
}

fn clean_json_f32(v: f32) -> Value {
    let rounded = ((v as f64) * 10_000.0).round() / 10_000.0;
    let clean = if rounded.abs() < 1e-9 { 0.0 } else { rounded };
    if (clean - clean.round()).abs() < 1e-9 && clean.abs() < 1e9 {
        json!(clean.round() as i64)
    } else {
        json!(clean)
    }
}

impl StackPasses {
    pub fn any_enabled(&self) -> bool {
        self.xerox_recopy
            || self.deboss_relief
            || self.dye_bleed
            || self.thermal_banding
            || self.roller_tracks
    }

    pub fn enabled_count(&self) -> usize {
        StackPassId::ALL
            .iter()
            .filter(|&&id| self.is_enabled(id))
            .count()
    }

    pub fn is_enabled(&self, id: StackPassId) -> bool {
        match id {
            StackPassId::XeroxRecopy => self.xerox_recopy,
            StackPassId::DebossRelief => self.deboss_relief,
            StackPassId::DyeBleed => self.dye_bleed,
            StackPassId::ThermalBanding => self.thermal_banding,
            StackPassId::RollerTracks => self.roller_tracks,
        }
    }

    pub fn toggle(&mut self, id: StackPassId) -> bool {
        let slot = match id {
            StackPassId::XeroxRecopy => &mut self.xerox_recopy,
            StackPassId::DebossRelief => &mut self.deboss_relief,
            StackPassId::DyeBleed => &mut self.dye_bleed,
            StackPassId::ThermalBanding => &mut self.thermal_banding,
            StackPassId::RollerTracks => &mut self.roller_tracks,
        };
        *slot = !*slot;
        *slot
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Emit active stack passes as physical-order `PipelineStep`s:
    /// Dye Bleed -> Roller Tracks -> Thermal Banding -> Deboss Relief -> Xerox Recopy.
    pub fn to_pipeline_steps(&self) -> Vec<PipelineStep> {
        let mut steps = Vec::new();

        if self.dye_bleed {
            let bleed_um = self.dye_bleed_um.clamp(40.0, 320.0);
            let fiber_wick = (bleed_um / 320.0 * 0.65).clamp(0.15, 0.70);
            steps.push(PipelineStep::SheetFx(SheetFxStep {
                dye_bleed: Some(DyeBleedFx {
                    bleed_um,
                    fiber_wick,
                }),
                ..Default::default()
            }));
        }

        if self.roller_tracks {
            let strength = self.roller_marks_amt.clamp(0.10, 1.00);
            steps.push(PipelineStep::SheetFx(SheetFxStep {
                roller_marks: Some(RollerMarksFx {
                    strength,
                    smudge: strength * 0.55,
                }),
                ..Default::default()
            }));
        }

        if self.thermal_banding {
            let heat_banding = self.thermal_banding_amt.clamp(0.10, 1.20);
            steps.push(PipelineStep::SheetFx(SheetFxStep {
                thermal_head: Some(ThermalHeadFx {
                    heat_banding,
                    nozzle_streaks: heat_banding * 0.75,
                    fade: heat_banding * 0.22,
                    dot_px: 2.2,
                }),
                ..Default::default()
            }));
        }

        if self.deboss_relief {
            let depth = self.deboss_depth.clamp(0.10, 1.20);
            steps.push(PipelineStep::SheetFx(SheetFxStep {
                deboss_sheet: Some(DebossSheetFx {
                    depth,
                    light_angle_deg: 135.0,
                    width_um: 165.0,
                }),
                ..Default::default()
            }));
        }

        if self.xerox_recopy {
            let generations = self.xerox_generations.round().clamp(1.0, 5.0) as u32;
            steps.push(PipelineStep::SheetFx(SheetFxStep {
                xerox_copy: Some(XeroxCopyFx {
                    generations,
                    contrast: 1.55,
                    midtone_breakup: 0.38,
                    speckle: 0.35,
                    streaks: 0.28,
                    border_shadow: 0.48,
                    skew_per_gen_deg: 0.25,
                    color_ghost: 0.18,
                    ..Default::default()
                }),
                ..Default::default()
            }));
        }

        steps
    }

    /// Partition `steps` into `(extra_steps, stack_passes)`, extracting only trailing steps
    /// that losslessly match Studio's 5 stack-pass shapes in non-duplicating physical order.
    /// Non-shortcut steps (e.g. `transfer`, `deposit`, `spirit_fade`, `scan`), customized
    /// `SheetFx` steps, and steps preceding them are preserved verbatim in `extra_steps`.
    pub fn split_pipeline_steps(steps: &[PipelineStep]) -> (Vec<PipelineStep>, Self) {
        let mut out = Self::default();
        let mut split_idx = steps.len();
        let mut next_max_order = u8::MAX;

        while split_idx > 0 {
            let Some((pass_id, val)) = match_studio_stack_step(&steps[split_idx - 1]) else {
                break;
            };
            let order = pass_id.physical_order();
            if order >= next_max_order {
                break;
            }
            match pass_id {
                StackPassId::DyeBleed => {
                    out.dye_bleed = true;
                    out.dye_bleed_um = val;
                }
                StackPassId::RollerTracks => {
                    out.roller_tracks = true;
                    out.roller_marks_amt = val;
                }
                StackPassId::ThermalBanding => {
                    out.thermal_banding = true;
                    out.thermal_banding_amt = val;
                }
                StackPassId::DebossRelief => {
                    out.deboss_relief = true;
                    out.deboss_depth = val;
                }
                StackPassId::XeroxRecopy => {
                    out.xerox_recopy = true;
                    out.xerox_generations = val;
                }
            }
            next_max_order = order;
            split_idx -= 1;
        }

        (steps[..split_idx].to_vec(), out)
    }

    /// Reconstruct `StackPasses` toggles and slider values from persisted `appended_steps`.
    #[allow(dead_code)]
    pub fn from_pipeline_steps(steps: &[PipelineStep]) -> Self {
        Self::split_pipeline_steps(steps).1
    }

    /// Parse a CLI `--stack` specification such as `xerox`, `xerox:3`, `deboss:0.85`,
    /// `bleed:180`, `thermal:0.65`, or `roller:0.50`.
    pub fn apply_cli_spec(&mut self, spec: &str) -> Result<()> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            bail!("empty --stack specification");
        }
        let (raw_name, raw_val) = match trimmed.split_once(':').or_else(|| trimmed.split_once('=')) {
            Some((k, v)) => (k.trim(), Some(v.trim())),
            None => (trimmed, None),
        };
        let parsed_val: Option<f32> = match raw_val {
            Some(v) => {
                let n: f32 = v
                    .parse()
                    .with_context(|| format!("invalid numeric value '{v}' in --stack '{spec}'"))?;
                if !n.is_finite() {
                    bail!("non-finite value '{v}' in --stack '{spec}'");
                }
                Some(n)
            }
            None => None,
        };

        match raw_name.to_ascii_lowercase().as_str() {
            "xerox" | "xerox_copy" | "xerox-copy" | "xerox_recopy" | "xerox-recopy" => {
                self.xerox_recopy = true;
                if let Some(v) = parsed_val {
                    self.xerox_generations = v.round().clamp(1.0, 5.0);
                }
            }
            "deboss" | "deboss_sheet" | "deboss-sheet" | "deboss_relief" | "deboss-relief" => {
                self.deboss_relief = true;
                if let Some(v) = parsed_val {
                    self.deboss_depth = v.clamp(0.10, 1.20);
                }
            }
            "bleed" | "dye" | "dye_bleed" | "dye-bleed" => {
                self.dye_bleed = true;
                if let Some(v) = parsed_val {
                    self.dye_bleed_um = v.clamp(40.0, 320.0);
                }
            }
            "thermal" | "thermal_head" | "thermal-head" | "thermal_banding" | "thermal-banding" => {
                self.thermal_banding = true;
                if let Some(v) = parsed_val {
                    self.thermal_banding_amt = v.clamp(0.10, 1.20);
                }
            }
            "roller" | "rollers" | "roller_marks" | "roller-marks" | "roller_tracks"
            | "roller-tracks" => {
                self.roller_tracks = true;
                if let Some(v) = parsed_val {
                    self.roller_marks_amt = v.clamp(0.10, 1.00);
                }
            }
            other => {
                bail!(
                    "unknown --stack pass '{other}' (expected one of: xerox, deboss, bleed, thermal, roller)"
                );
            }
        }
        Ok(())
    }

    /// Emit compact shorthand JSON strings for each enabled pass (for `papel --append`).
    pub fn to_cli_append_jsons(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.dye_bleed {
            let bleed_um = self.dye_bleed_um.clamp(40.0, 320.0);
            let fiber_wick = (bleed_um / 320.0 * 0.65).clamp(0.15, 0.70);
            out.push(
                json!({
                    "dye_bleed": {
                        "bleed_um": clean_json_f32(bleed_um),
                        "fiber_wick": clean_json_f32(fiber_wick),
                    }
                })
                .to_string(),
            );
        }
        if self.roller_tracks {
            let strength = self.roller_marks_amt.clamp(0.10, 1.00);
            out.push(
                json!({
                    "roller_marks": {
                        "strength": clean_json_f32(strength),
                        "smudge": clean_json_f32(strength * 0.55),
                    }
                })
                .to_string(),
            );
        }
        if self.thermal_banding {
            let heat_banding = self.thermal_banding_amt.clamp(0.10, 1.20);
            out.push(
                json!({
                    "thermal_head": {
                        "heat_banding": clean_json_f32(heat_banding),
                        "nozzle_streaks": clean_json_f32(heat_banding * 0.75),
                        "fade": clean_json_f32(heat_banding * 0.22),
                        "dot_px": clean_json_f32(2.2),
                    }
                })
                .to_string(),
            );
        }
        if self.deboss_relief {
            let depth = self.deboss_depth.clamp(0.10, 1.20);
            out.push(
                json!({
                    "deboss_sheet": {
                        "depth": clean_json_f32(depth),
                        "light_angle_deg": 135,
                        "width_um": 165,
                    }
                })
                .to_string(),
            );
        }
        if self.xerox_recopy {
            let generations = self.xerox_generations.round().clamp(1.0, 5.0) as u32;
            out.push(
                json!({
                    "xerox_copy": {
                        "generations": generations,
                        "contrast": 1.55,
                        "midtone_breakup": 0.38,
                        "speckle": 0.35,
                        "streaks": 0.28,
                        "border_shadow": 0.48,
                        "skew_per_gen_deg": 0.25,
                        "color_ghost": 0.18,
                    }
                })
                .to_string(),
            );
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SliderSpec {
    pub id: SliderId,
    pub key: &'static str,
    pub label: &'static str,
    pub min: f32,
    pub max: f32,
    pub step: f32,
    pub unit: &'static str,
    pub decimals: usize,
}

impl SliderSpec {
    pub fn format_value(&self, val: f32) -> String {
        let v = if val.is_finite() {
            // Avoid rendering "-0" / "-0.00"
            if val.abs() < 1e-7 { 0.0 } else { val }
        } else {
            0.0
        };
        let num = format!("{:.*}", self.decimals, v);
        if self.unit.is_empty() {
            num
        } else if self.unit == "°" {
            format!("{num}°")
        } else {
            format!("{num} {}", self.unit)
        }
    }
}

#[derive(Clone, Debug)]
pub struct PresetOption {
    pub name: String,
    pub short_label: String,
    pub category: String, // "process" or "publication"
}

const PROCESS_ORDER: &[&str] = &[
    "cmyk-comic-1964",
    "cmyk-offset-vintage",
    "riso-pink-blue",
    "riso-3c-zine",
    "screenprint-poster",
    "letterpress-broadside",
    "xerox-zine-1982",
    "mimeograph-ditto-1968",
    "thermal-receipt",
];

fn preset_short_label(name: &str) -> String {
    match name {
        "cmyk-comic-1964" => "CMYK Comic".to_string(),
        "cmyk-offset-vintage" => "Offset Vintage".to_string(),
        "riso-pink-blue" => "Riso Pink/Blue".to_string(),
        "riso-3c-zine" => "Riso 3-Color".to_string(),
        "screenprint-poster" => "Screenprint".to_string(),
        "letterpress-broadside" => "Letterpress".to_string(),
        "xerox-zine-1982" => "Xerox Zine".to_string(),
        "mimeograph-ditto-1968" => "Mimeograph".to_string(),
        "thermal-receipt" => "Thermal".to_string(),
        "literary-weekly-1960-bw" => "Literary Weekly".to_string(),
        "mail-order-catalog-1963" => "Mail-Order Catalog".to_string(),
        "newspaper-1961" => "Newspaper 1961".to_string(),
        "science-mechanics-1960-backpage" => "Science & Mech".to_string(),
        "general-weekly-1962-4c" => "General Weekly".to_string(),
        other => other
            .split(['-', '_'])
            .filter(|w| !w.is_empty())
            .map(|w| {
                let mut chars = w.chars();
                match chars.next() {
                    Some(first) => {
                        let mut s = first.to_uppercase().to_string();
                        s.push_str(chars.as_str());
                        s
                    }
                    None => String::new(),
                }
            })
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// Lists all usable presets sorted with physical processes first (in clean logical order:
/// cmyk-comic-1964, cmyk-offset-vintage, riso-pink-blue, riso-3c-zine, screenprint-poster,
/// letterpress-broadside, xerox-zine-1982, mimeograph-ditto-1968, thermal-receipt) followed by
/// publication/vintage presets.
pub fn available_presets() -> Vec<PresetOption> {
    let Ok(infos) = list_presets() else {
        return Vec::new();
    };

    let mut options: Vec<PresetOption> = infos
        .into_iter()
        .filter(|info| info.usable)
        .map(|info| {
            let short_label = preset_short_label(&info.name);
            PresetOption {
                name: info.name,
                short_label,
                category: info.category,
            }
        })
        .collect();

    fn preset_sort_key(opt: &PresetOption) -> (u8, usize, &str) {
        if opt.category == "process" {
            let idx = PROCESS_ORDER
                .iter()
                .position(|&p| p == opt.name)
                .unwrap_or(usize::MAX);
            (0, idx, opt.name.as_str())
        } else {
            (1, usize::MAX, opt.name.as_str())
        }
    }

    options.sort_by(|a, b| preset_sort_key(a).cmp(&preset_sort_key(b)));

    options
}

const CORE_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::Seed,
        key: "page.seed",
        label: "Seed",
        min: 0.0,
        max: 100.0,
        step: 1.0,
        unit: "",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::PaperYellowing,
        key: "paper.yellowing",
        label: "Paper Yellowing",
        min: 0.0,
        max: 0.5,
        step: 0.01,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::PaperGrain,
        key: "paper.grain",
        label: "Paper Grain",
        min: 0.0,
        max: 0.15,
        step: 0.001,
        unit: "",
        decimals: 3,
    },
    SliderSpec {
        id: SliderId::PaperFibres,
        key: "paper.fibres",
        label: "Paper Fibers",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::ScanBlur,
        key: "scan.blur_um",
        label: "Scan Blur",
        min: 0.0,
        max: 100.0,
        step: 1.0,
        unit: "µm",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::ScanNoise,
        key: "scan.noise",
        label: "Scan Noise",
        min: 0.0,
        max: 0.04,
        step: 0.001,
        unit: "",
        decimals: 3,
    },
];

const CMYK_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::CmykLpi,
        key: "press.lpi",
        label: "Screen LPI",
        min: 35.0,
        max: 150.0,
        step: 1.0,
        unit: "lpi",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::CmykDotGain,
        key: "press.dot_gain",
        label: "Dot Gain",
        min: 0.0,
        max: 0.45,
        step: 0.01,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::CmykPlateDrift,
        key: "press.misregistration_um",
        label: "Plate Drift",
        min: 0.0,
        max: 400.0,
        step: 5.0,
        unit: "µm",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::CmykInkSpread,
        key: "press.ink_spread_um",
        label: "Ink Spread",
        min: 0.0,
        max: 30.0,
        step: 0.5,
        unit: "µm",
        decimals: 1,
    },
];

const RISO_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::RisoInkGrain,
        key: "riso.ink_grain",
        label: "Ink Grain",
        min: 0.0,
        max: 0.6,
        step: 0.01,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::RisoDrumDrift,
        key: "riso.drum_drift_um",
        label: "Drum Drift",
        min: 0.0,
        max: 400.0,
        step: 5.0,
        unit: "µm",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::RisoRollerMarks,
        key: "riso.roller_marks",
        label: "Roller Marks",
        min: 0.0,
        max: 0.8,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::RisoSmudge,
        key: "riso.smudge",
        label: "Smudge",
        min: 0.0,
        max: 0.6,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::RisoOverprint,
        key: "riso.overprint_multiply",
        label: "Overprint",
        min: 0.5,
        max: 1.0,
        step: 0.01,
        unit: "",
        decimals: 2,
    },
];

const XEROX_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::XeroxGenerations,
        key: "xerox.generations",
        label: "Generations",
        min: 1.0,
        max: 6.0,
        step: 1.0,
        unit: "gen",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::XeroxContrast,
        key: "xerox.contrast",
        label: "Contrast",
        min: 1.0,
        max: 3.0,
        step: 0.05,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::XeroxSpeckle,
        key: "xerox.speckle",
        label: "Drum Speckle",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::XeroxStreaks,
        key: "xerox.streaks",
        label: "Fuser Streaks",
        min: 0.0,
        max: 0.8,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::XeroxBorderShadow,
        key: "xerox.border_shadow",
        label: "Border Shadow",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
];

const LETTERPRESS_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::LetterpressDeboss,
        key: "letterpress.deboss",
        label: "Deboss Depth",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::LetterpressLightAngle,
        key: "letterpress.light_angle_deg",
        label: "Light Angle",
        min: 0.0,
        max: 360.0,
        step: 5.0,
        unit: "°",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::LetterpressSquashHalo,
        key: "letterpress.squash_halo",
        label: "Squash Halo",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::LetterpressWoodgrain,
        key: "letterpress.woodgrain",
        label: "Woodgrain",
        min: 0.0,
        max: 0.8,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
];

const SCREENPRINT_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::ScreenOpacity,
        key: "screenprint.opacity",
        label: "Ink Opacity",
        min: 0.4,
        max: 1.0,
        step: 0.01,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::ScreenMeshTooth,
        key: "screenprint.mesh_roughness",
        label: "Mesh Tooth",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::ScreenSqueegee,
        key: "screenprint.squeegee_streak",
        label: "Squeegee Pull",
        min: 0.0,
        max: 0.6,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::ScreenPlateShift,
        key: "screenprint.plate_shift_um",
        label: "Plate Shift",
        min: 0.0,
        max: 400.0,
        step: 5.0,
        unit: "µm",
        decimals: 0,
    },
];

const MIMEOGRAPH_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::MimeoBleed,
        key: "mimeograph.bleed_um",
        label: "Alcohol Bleed",
        min: 0.0,
        max: 250.0,
        step: 5.0,
        unit: "µm",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::MimeoFiberWick,
        key: "mimeograph.fiber_wick",
        label: "Fiber Wick",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::MimeoSpiritFade,
        key: "mimeograph.spirit_fade",
        label: "Spirit Fade",
        min: 0.0,
        max: 0.8,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::MimeoEdgeWashout,
        key: "mimeograph.edge_washout",
        label: "Edge Washout",
        min: 0.0,
        max: 0.6,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
];

const THERMAL_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::ThermalDotPx,
        key: "thermal.dot_px",
        label: "Dot Size",
        min: 1.0,
        max: 4.0,
        step: 0.5,
        unit: "px",
        decimals: 1,
    },
    SliderSpec {
        id: SliderId::ThermalHeatBanding,
        key: "thermal.heat_banding",
        label: "Heat Banding",
        min: 0.0,
        max: 0.8,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::ThermalNozzleStreaks,
        key: "thermal.nozzle_streaks",
        label: "Nozzle Streaks",
        min: 0.0,
        max: 0.5,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::ThermalFade,
        key: "thermal.fade",
        label: "Thermal Fade",
        min: 0.0,
        max: 0.6,
        step: 0.02,
        unit: "",
        decimals: 2,
    },
];

const STACK_SLIDERS: &[SliderSpec] = &[
    SliderSpec {
        id: SliderId::StackXeroxGenerations,
        key: "stack.xerox_generations",
        label: "Xerox Generations",
        min: 1.0,
        max: 5.0,
        step: 1.0,
        unit: "gen",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::StackDebossDepth,
        key: "stack.deboss_depth",
        label: "Deboss Relief",
        min: 0.10,
        max: 1.20,
        step: 0.05,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::StackDyeBleedUm,
        key: "stack.dye_bleed_um",
        label: "Dye Bleed",
        min: 40.0,
        max: 320.0,
        step: 10.0,
        unit: "µm",
        decimals: 0,
    },
    SliderSpec {
        id: SliderId::StackThermalBanding,
        key: "stack.thermal_banding",
        label: "Thermal Banding",
        min: 0.10,
        max: 1.20,
        step: 0.05,
        unit: "",
        decimals: 2,
    },
    SliderSpec {
        id: SliderId::StackRollerMarks,
        key: "stack.roller_marks",
        label: "Roller Tracks",
        min: 0.10,
        max: 1.00,
        step: 0.05,
        unit: "",
        decimals: 2,
    },
];

pub fn core_sliders() -> &'static [SliderSpec] {
    CORE_SLIDERS
}

pub fn process_sliders(kind: ProcessKind) -> &'static [SliderSpec] {
    match kind {
        ProcessKind::CmykOffset => CMYK_SLIDERS,
        ProcessKind::Riso => RISO_SLIDERS,
        ProcessKind::Xerox => XEROX_SLIDERS,
        ProcessKind::Letterpress => LETTERPRESS_SLIDERS,
        ProcessKind::Screenprint => SCREENPRINT_SLIDERS,
        ProcessKind::Mimeograph => MIMEOGRAPH_SLIDERS,
        ProcessKind::Thermal => THERMAL_SLIDERS,
    }
}

/// Unit-length fallback misregistration directions for CMYK / spot plates when baseline is zero.
const CMYK_FALLBACK_DIRS: [(&str, [f32; 2]); 4] = [
    ("C", [0.839_570_2, -0.543_251_2]),
    ("M", [-0.680_451_1, 0.732_793_5]),
    ("Y", [0.490_261_2, 0.871_575_5]),
    ("S", [-0.8, -0.6]),
];

/// Unit-length fallback misregistration directions for Riso drums when baseline is zero.
const RISO_FALLBACK_DIRS: [[f32; 2]; 4] = [
    [0.832_050_3, -0.554_700_2],
    [-0.728_180_5, 0.685_385_4],
    [0.629_424_2, -0.777_061_9],
    [-0.8, -0.6],
];

/// Unit-length fallback misregistration directions for non-anchor Screenprint layers when baseline is zero.
const SCREEN_FALLBACK_DIRS: [[f32; 2]; 4] = [
    [0.8, -0.6],
    [-0.661_621_6, 0.749_837_8],
    [0.6, 0.8],
    [-0.8, -0.6],
];

#[inline]
fn vec2_norm(v: [f32; 2]) -> f32 {
    v[0].hypot(v[1])
}

fn cmyk_max_drift(params: &PressParams) -> f32 {
    ["C", "M", "Y", "S"]
        .iter()
        .filter_map(|ink| params.press.misregistration_um.get(*ink))
        .map(|&v| vec2_norm(v))
        .fold(0.0f32, f32::max)
}

fn riso_max_drift(params: &PressParams) -> f32 {
    params
        .riso
        .drums
        .iter()
        .map(|d| vec2_norm(d.misregistration_um))
        .fold(0.0f32, f32::max)
}

fn screen_max_shift(params: &PressParams) -> f32 {
    params
        .screenprint
        .layers
        .iter()
        .map(|l| vec2_norm(l.misregistration_um))
        .fold(0.0f32, f32::max)
}

fn json_approx_eq(a: &Value, b: &Value, eps: f64) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(xf), Some(yf)) => (xf - yf).abs() <= eps,
            _ => x == y,
        },
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(x, y)| json_approx_eq(x, y, eps))
        }
        (Value::Object(xm), Value::Object(ym)) => {
            xm.len() == ym.len()
                && xm
                    .iter()
                    .all(|(k, xv)| ym.get(k).is_some_and(|yv| json_approx_eq(xv, yv, eps)))
        }
        _ => false,
    }
}

fn pipeline_step_approx_eq(a: &PipelineStep, b: &PipelineStep, eps: f64) -> bool {
    matches!(
        (serde_json::to_value(a), serde_json::to_value(b)),
        (Ok(va), Ok(vb)) if json_approx_eq(&va, &vb, eps)
    )
}

fn sheet_fx_active_count(fx: &SheetFxStep) -> usize {
    usize::from(fx.roller_marks.is_some())
        + usize::from(fx.spirit_fade.is_some())
        + usize::from(fx.thermal_head.is_some())
        + usize::from(fx.xerox_copy.is_some())
        + usize::from(fx.deboss_sheet.is_some())
        + usize::from(fx.dye_bleed.is_some())
        + usize::from(fx.scan.is_some())
}

fn match_studio_stack_step(step: &PipelineStep) -> Option<(StackPassId, f32)> {
    let PipelineStep::SheetFx(fx) = step else {
        return None;
    };
    if sheet_fx_active_count(fx) != 1 {
        return None;
    }

    let (pass_id, val, candidate) = if let Some(ref b) = fx.dye_bleed {
        if !b.bleed_um.is_finite() || !(40.0..=320.0).contains(&b.bleed_um) {
            return None;
        }
        let s = StackPasses {
            dye_bleed: true,
            dye_bleed_um: b.bleed_um,
            ..Default::default()
        };
        (StackPassId::DyeBleed, b.bleed_um, s)
    } else if let Some(ref r) = fx.roller_marks {
        if !r.strength.is_finite() || !(0.10..=1.00).contains(&r.strength) {
            return None;
        }
        let s = StackPasses {
            roller_tracks: true,
            roller_marks_amt: r.strength,
            ..Default::default()
        };
        (StackPassId::RollerTracks, r.strength, s)
    } else if let Some(ref t) = fx.thermal_head {
        if !t.heat_banding.is_finite() || !(0.10..=1.20).contains(&t.heat_banding) {
            return None;
        }
        let s = StackPasses {
            thermal_banding: true,
            thermal_banding_amt: t.heat_banding,
            ..Default::default()
        };
        (StackPassId::ThermalBanding, t.heat_banding, s)
    } else if let Some(ref d) = fx.deboss_sheet {
        if !d.depth.is_finite() || !(0.10..=1.20).contains(&d.depth) {
            return None;
        }
        let s = StackPasses {
            deboss_relief: true,
            deboss_depth: d.depth,
            ..Default::default()
        };
        (StackPassId::DebossRelief, d.depth, s)
    } else {
        let x = fx.xerox_copy.as_ref()?;
        if !(1..=5).contains(&x.generations) {
            return None;
        }
        let gens = x.generations as f32;
        let s = StackPasses {
            xerox_recopy: true,
            xerox_generations: gens,
            ..Default::default()
        };
        (StackPassId::XeroxRecopy, gens, s)
    };

    let emitted = candidate.to_pipeline_steps();
    if emitted.len() == 1 && pipeline_step_approx_eq(step, &emitted[0], 1e-3) {
        Some((pass_id, val))
    } else {
        None
    }
}

fn shell_quote(raw: &str) -> String {
    if !raw.is_empty()
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b':' | b'='))
    {
        raw.to_string()
    } else {
        format!("'{}'", raw.replace('\'', "'\\''"))
    }
}

fn is_spec_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "yaml" | "yml" | "json"))
}

fn is_direct_cli_set_slider(id: SliderId) -> bool {
    !matches!(
        id,
        SliderId::Seed
            | SliderId::CmykPlateDrift
            | SliderId::RisoDrumDrift
            | SliderId::ScreenOpacity
            | SliderId::ScreenPlateShift
            | SliderId::StackXeroxGenerations
            | SliderId::StackDebossDepth
            | SliderId::StackDyeBleedUm
            | SliderId::StackThermalBanding
            | SliderId::StackRollerMarks
    )
}

fn format_cli_float(v: f32, decimals: usize) -> String {
    if decimals == 0 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{:.*}", decimals, v);
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    }
}

/// Holds the active preset (or custom recipe) baseline, current modified parameters,
/// and composable stack passes.
#[derive(Clone, Debug)]
pub struct ParamSession {
    pub preset_name: String,
    pub baseline: PressParams,
    pub current: PressParams,
    pub active_recipe: Option<Recipe>,
    baseline_recipe: Option<Recipe>,
    pub recipe_path: Option<PathBuf>,
    pub extra_appended_steps: Vec<PipelineStep>,
    pub stack_passes: StackPasses,
    dirty: bool,
}

impl ParamSession {
    pub fn from_preset(preset_name: &str) -> Result<Self> {
        let params =
            load_preset(preset_name).with_context(|| format!("loading preset '{preset_name}'"))?;
        let canonical = if params.name.is_empty() {
            preset_name.to_string()
        } else {
            params.name.clone()
        };
        Ok(Self {
            preset_name: canonical,
            baseline: params.clone(),
            current: params,
            active_recipe: None,
            baseline_recipe: None,
            recipe_path: None,
            extra_appended_steps: Vec::new(),
            stack_passes: StackPasses::default(),
            dirty: false,
        })
    }

    pub fn from_recipe(recipe: Recipe, recipe_path: Option<PathBuf>) -> Self {
        let name = if recipe.name.trim().is_empty() {
            "custom-recipe".to_string()
        } else {
            recipe.name.clone()
        };
        let mut params = PressParams {
            name: name.clone(),
            ..Default::default()
        };
        params.page.seed = recipe.seed;
        if recipe.dpi.is_finite() && recipe.dpi > 0.0 {
            params.page.dpi = recipe.dpi;
        }
        Self {
            preset_name: name,
            baseline: params.clone(),
            current: params,
            active_recipe: Some(recipe.clone()),
            baseline_recipe: Some(recipe),
            recipe_path,
            extra_appended_steps: Vec::new(),
            stack_passes: StackPasses::default(),
            dirty: false,
        }
    }

    pub fn is_recipe(&self) -> bool {
        self.active_recipe.is_some()
    }

    pub fn process_kind(&self) -> ProcessKind {
        ProcessKind::from_params(&self.current)
    }

    pub fn recompute_dirty(&mut self) {
        if self.stack_passes.any_enabled() {
            self.dirty = true;
            return;
        }
        if let (Some(cur_r), Some(base_r)) = (&self.active_recipe, &self.baseline_recipe) {
            self.dirty = cur_r.seed != base_r.seed || self.current.page.seed != self.baseline.page.seed;
            return;
        }
        self.dirty = match (
            serde_json::to_value(&self.current),
            serde_json::to_value(&self.baseline),
        ) {
            (Ok(cur), Ok(base)) => !json_approx_eq(&cur, &base, 1e-4),
            _ => false,
        };
    }

    /// Replace `current` (e.g. when restoring studio-saved `params` from `result.json`) and recompute `dirty`.
    pub fn set_current(&mut self, current: PressParams) {
        self.current = current;
        self.recompute_dirty();
    }

    /// Set preserved non-shortcut or customized appended steps from a loaded run.
    pub fn set_extra_appended_steps(&mut self, steps: Vec<PipelineStep>) {
        self.extra_appended_steps = steps;
    }

    /// Replace composable `stack_passes` and recompute `dirty`.
    pub fn set_stack_passes(&mut self, stack_passes: StackPasses) {
        self.stack_passes = stack_passes;
        self.recompute_dirty();
    }

    /// Toggle one composable stack pass and recompute `dirty`.
    pub fn toggle_stack_pass(&mut self, id: StackPassId) -> bool {
        let enabled = self.stack_passes.toggle(id);
        self.recompute_dirty();
        enabled
    }

    /// Clear all stack passes back to defaults and recompute `dirty`.
    pub fn reset_stack_passes(&mut self) {
        self.stack_passes.reset();
        self.recompute_dirty();
    }

    /// Sync the baseline and current seed (used when initializing from a loaded run).
    pub fn set_baseline_seed(&mut self, seed: u64) {
        self.baseline.page.seed = seed;
        self.current.page.seed = seed;
        if let Some(ref mut r) = self.baseline_recipe {
            r.seed = seed;
        }
        if let Some(ref mut r) = self.active_recipe {
            r.seed = seed;
        }
        self.recompute_dirty();
    }

    pub fn appended_steps(&self) -> Vec<PipelineStep> {
        let mut out = self.extra_appended_steps.clone();
        out.extend(self.stack_passes.to_pipeline_steps());
        out
    }

    pub fn reset(&mut self) {
        self.current = self.baseline.clone();
        self.active_recipe = self.baseline_recipe.clone();
        self.stack_passes.reset();
        self.dirty = false;
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Build an exact, shell-safe reproducible `papel render ...` CLI command.
    pub fn build_cli_command(
        &self,
        input_path: Option<&Path>,
        recipe_path: Option<&Path>,
        block: bool,
    ) -> String {
        let mut parts: Vec<String> = vec!["papel".to_string(), "render".to_string()];

        if self.active_recipe.is_some() {
            let rp = recipe_path
                .or(self.recipe_path.as_deref())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("{}.yaml", self.preset_name));
            parts.push("--recipe".to_string());
            parts.push(shell_quote(&rp));
        } else {
            parts.push("--preset".to_string());
            parts.push(shell_quote(&self.preset_name));
        }

        if let Some(inp) = input_path {
            let flag = if is_spec_file(inp) {
                "--spec"
            } else {
                "--artwork"
            };
            parts.push(flag.to_string());
            parts.push(shell_quote(&inp.to_string_lossy()));
        }

        if block {
            parts.push("--block".to_string());
        }

        parts.push("--seed".to_string());
        parts.push(self.current.page.seed.to_string());

        if self.active_recipe.is_none() {
            let baseline_session = ParamSession {
                preset_name: self.preset_name.clone(),
                baseline: self.baseline.clone(),
                current: self.baseline.clone(),
                active_recipe: None,
                baseline_recipe: None,
                recipe_path: None,
                extra_appended_steps: Vec::new(),
                stack_passes: StackPasses::default(),
                dirty: false,
            };
            let kind = self.process_kind();
            for spec in process_sliders(kind).iter().chain(core_sliders().iter()) {
                if !is_direct_cli_set_slider(spec.id) {
                    continue;
                }
                let cur_val = self.get(spec.id);
                let base_val = baseline_session.get(spec.id);
                if (cur_val - base_val).abs() > 1e-4 {
                    parts.push("--set".to_string());
                    parts.push(format!(
                        "{}={}",
                        spec.key,
                        format_cli_float(cur_val, spec.decimals)
                    ));
                }
            }

            match kind {
                ProcessKind::CmykOffset => {
                    for ink in ["C", "M", "Y", "K", "S"] {
                        let cur = self
                            .current
                            .press
                            .misregistration_um
                            .get(ink)
                            .copied()
                            .unwrap_or([0.0, 0.0]);
                        let base = self
                            .baseline
                            .press
                            .misregistration_um
                            .get(ink)
                            .copied()
                            .unwrap_or([0.0, 0.0]);
                        if (cur[0] - base[0]).abs() > 1e-3 || (cur[1] - base[1]).abs() > 1e-3 {
                            parts.push("--set".to_string());
                            parts.push(shell_quote(&format!(
                                "press.misregistration_um.{ink}=[{},{}]",
                                format_cli_float(cur[0], 1),
                                format_cli_float(cur[1], 1),
                            )));
                        }
                    }
                    if self.current.cmyk.enabled
                        && (self.current.cmyk.plate_jitter_um - self.baseline.cmyk.plate_jitter_um)
                            .abs()
                            > 1e-3
                    {
                        parts.push("--set".to_string());
                        parts.push(format!(
                            "cmyk.plate_jitter_um={}",
                            format_cli_float(self.current.cmyk.plate_jitter_um, 1)
                        ));
                    }
                }
                ProcessKind::Riso => {
                    for (i, drum) in self.current.riso.drums.iter().enumerate() {
                        let base_grain = self
                            .baseline
                            .riso
                            .drums
                            .get(i)
                            .map(|d| d.grain)
                            .unwrap_or(self.baseline.riso.ink_grain);
                        if (drum.grain - base_grain).abs() > 1e-4 {
                            parts.push("--set".to_string());
                            parts.push(format!(
                                "riso.drums.{i}.grain={}",
                                format_cli_float(drum.grain, 3)
                            ));
                        }
                        let base_v = self
                            .baseline
                            .riso
                            .drums
                            .get(i)
                            .map(|d| d.misregistration_um)
                            .unwrap_or([0.0, 0.0]);
                        if (drum.misregistration_um[0] - base_v[0]).abs() > 1e-3
                            || (drum.misregistration_um[1] - base_v[1]).abs() > 1e-3
                        {
                            parts.push("--set".to_string());
                            parts.push(shell_quote(&format!(
                                "riso.drums.{i}.misregistration_um=[{},{}]",
                                format_cli_float(drum.misregistration_um[0], 1),
                                format_cli_float(drum.misregistration_um[1], 1),
                            )));
                        }
                    }
                }
                ProcessKind::Screenprint => {
                    for (i, layer) in self.current.screenprint.layers.iter().enumerate() {
                        let base_op = self
                            .baseline
                            .screenprint
                            .layers
                            .get(i)
                            .map(|l| l.opacity)
                            .unwrap_or(0.95);
                        if (layer.opacity - base_op).abs() > 1e-4 {
                            parts.push("--set".to_string());
                            parts.push(format!(
                                "screenprint.layers.{i}.opacity={}",
                                format_cli_float(layer.opacity, 2)
                            ));
                        }
                        let base_v = self
                            .baseline
                            .screenprint
                            .layers
                            .get(i)
                            .map(|l| l.misregistration_um)
                            .unwrap_or([0.0, 0.0]);
                        if (layer.misregistration_um[0] - base_v[0]).abs() > 1e-3
                            || (layer.misregistration_um[1] - base_v[1]).abs() > 1e-3
                        {
                            parts.push("--set".to_string());
                            parts.push(shell_quote(&format!(
                                "screenprint.layers.{i}.misregistration_um=[{},{}]",
                                format_cli_float(layer.misregistration_um[0], 1),
                                format_cli_float(layer.misregistration_um[1], 1),
                            )));
                        }
                    }
                }
                _ => {}
            }
        }

        for step in &self.extra_appended_steps {
            if let Ok(step_json) = serde_json::to_string(step) {
                parts.push("--append".to_string());
                parts.push(format!("'{}'", step_json.replace('\'', "'\\''")));
            }
        }

        for append_json in self.stack_passes.to_cli_append_jsons() {
            parts.push("--append".to_string());
            parts.push(format!("'{}'", append_json.replace('\'', "'\\''")));
        }

        parts.join(" ")
    }

    pub fn get(&self, id: SliderId) -> f32 {
        match id {
            // Core
            SliderId::Seed => self.current.page.seed as f32,
            SliderId::PaperYellowing => self.current.paper.yellowing,
            SliderId::PaperGrain => self.current.paper.grain,
            SliderId::PaperFibres => self.current.paper.fibres,
            SliderId::ScanBlur => self.current.scan.blur_um,
            SliderId::ScanNoise => self.current.scan.noise,
            // CMYK / Offset
            SliderId::CmykLpi => self.current.press.lpi,
            SliderId::CmykDotGain => self.current.press.dot_gain,
            SliderId::CmykPlateDrift => cmyk_max_drift(&self.current),
            SliderId::CmykInkSpread => self.current.press.ink_spread_um,
            // Risograph
            SliderId::RisoInkGrain => self.current.riso.ink_grain,
            SliderId::RisoDrumDrift => riso_max_drift(&self.current),
            SliderId::RisoRollerMarks => self.current.riso.roller_marks,
            SliderId::RisoSmudge => self.current.riso.smudge,
            SliderId::RisoOverprint => self.current.riso.overprint_multiply,
            // Xerox
            SliderId::XeroxGenerations => self.current.xerox.generations as f32,
            SliderId::XeroxContrast => self.current.xerox.contrast,
            SliderId::XeroxSpeckle => self.current.xerox.speckle,
            SliderId::XeroxStreaks => self.current.xerox.streaks,
            SliderId::XeroxBorderShadow => self.current.xerox.border_shadow,
            // Letterpress
            SliderId::LetterpressDeboss => self.current.letterpress.deboss,
            SliderId::LetterpressLightAngle => self.current.letterpress.light_angle_deg,
            SliderId::LetterpressSquashHalo => self.current.letterpress.squash_halo,
            SliderId::LetterpressWoodgrain => self.current.letterpress.woodgrain,
            // Screenprint
            SliderId::ScreenOpacity => {
                let layers = &self.current.screenprint.layers;
                if layers.is_empty() {
                    0.95
                } else {
                    layers.iter().map(|l| l.opacity).sum::<f32>() / layers.len() as f32
                }
            }
            SliderId::ScreenMeshTooth => self.current.screenprint.mesh_roughness,
            SliderId::ScreenSqueegee => self.current.screenprint.squeegee_streak,
            SliderId::ScreenPlateShift => screen_max_shift(&self.current),
            // Mimeograph
            SliderId::MimeoBleed => self.current.mimeograph.bleed_um,
            SliderId::MimeoFiberWick => self.current.mimeograph.fiber_wick,
            SliderId::MimeoSpiritFade => self.current.mimeograph.spirit_fade,
            SliderId::MimeoEdgeWashout => self.current.mimeograph.edge_washout,
            // Thermal
            SliderId::ThermalDotPx => self.current.thermal.dot_px,
            SliderId::ThermalHeatBanding => self.current.thermal.heat_banding,
            SliderId::ThermalNozzleStreaks => self.current.thermal.nozzle_streaks,
            SliderId::ThermalFade => self.current.thermal.fade,
            // Composable Stack Passes
            SliderId::StackXeroxGenerations => self.stack_passes.xerox_generations,
            SliderId::StackDebossDepth => self.stack_passes.deboss_depth,
            SliderId::StackDyeBleedUm => self.stack_passes.dye_bleed_um,
            SliderId::StackThermalBanding => self.stack_passes.thermal_banding_amt,
            SliderId::StackRollerMarks => self.stack_passes.roller_marks_amt,
        }
    }

    pub fn set(&mut self, id: SliderId, value: f32) {
        if !value.is_finite() {
            return;
        }
        match id {
            // Core
            SliderId::Seed => {
                let seed = value.round().clamp(0.0, 100.0) as u64;
                self.current.page.seed = seed;
                if let Some(ref mut r) = self.active_recipe {
                    r.seed = seed;
                }
            }
            SliderId::PaperYellowing => {
                self.current.paper.yellowing = value.clamp(0.0, 0.5);
            }
            SliderId::PaperGrain => {
                self.current.paper.grain = value.clamp(0.0, 0.15);
            }
            SliderId::PaperFibres => {
                self.current.paper.fibres = value.clamp(0.0, 1.0);
            }
            SliderId::ScanBlur => {
                self.current.scan.blur_um = value.clamp(0.0, 100.0);
            }
            SliderId::ScanNoise => {
                self.current.scan.noise = value.clamp(0.0, 0.04);
            }

            // CMYK / Offset
            SliderId::CmykLpi => {
                self.current.press.lpi = value.clamp(35.0, 150.0);
            }
            SliderId::CmykDotGain => {
                self.current.press.dot_gain = value.clamp(0.0, 0.45);
            }
            SliderId::CmykPlateDrift => {
                let target = value.clamp(0.0, 400.0);
                let base_max = cmyk_max_drift(&self.baseline);
                self.current
                    .press
                    .misregistration_um
                    .insert("K".to_string(), [0.0, 0.0]);
                if base_max > 1e-4 {
                    let scale = target / base_max;
                    for ink in ["C", "M", "Y", "S"] {
                        let base_v = self
                            .baseline
                            .press
                            .misregistration_um
                            .get(ink)
                            .copied()
                            .unwrap_or([0.0, 0.0]);
                        self.current
                            .press
                            .misregistration_um
                            .insert(ink.to_string(), [base_v[0] * scale, base_v[1] * scale]);
                    }
                    if self.current.cmyk.enabled {
                        self.current.cmyk.plate_jitter_um =
                            self.baseline.cmyk.plate_jitter_um * scale;
                    }
                } else {
                    for (ink, dir) in CMYK_FALLBACK_DIRS {
                        self.current
                            .press
                            .misregistration_um
                            .insert(ink.to_string(), [dir[0] * target, dir[1] * target]);
                    }
                    if self.current.cmyk.enabled {
                        self.current.cmyk.plate_jitter_um = if self.baseline.cmyk.plate_jitter_um > 0.0 {
                            self.baseline.cmyk.plate_jitter_um
                        } else {
                            target * 0.12
                        };
                    }
                }
            }
            SliderId::CmykInkSpread => {
                self.current.press.ink_spread_um = value.clamp(0.0, 30.0);
            }

            // Risograph
            SliderId::RisoInkGrain => {
                let v = value.clamp(0.0, 0.6);
                self.current.riso.ink_grain = v;
                let base_grain = self.baseline.riso.ink_grain;
                if base_grain > 1e-4 {
                    let scale = v / base_grain;
                    for (i, drum) in self.current.riso.drums.iter_mut().enumerate() {
                        let base_dg = self
                            .baseline
                            .riso
                            .drums
                            .get(i)
                            .map(|d| d.grain)
                            .unwrap_or(base_grain);
                        drum.grain = (base_dg * scale).clamp(0.0, 1.0);
                    }
                } else {
                    for drum in &mut self.current.riso.drums {
                        drum.grain = v.clamp(0.0, 1.0);
                    }
                }
            }
            SliderId::RisoDrumDrift => {
                let target = value.clamp(0.0, 400.0);
                let base_max = riso_max_drift(&self.baseline);
                if base_max > 1e-4 {
                    let scale = target / base_max;
                    for (i, drum) in self.current.riso.drums.iter_mut().enumerate() {
                        let base_v = self
                            .baseline
                            .riso
                            .drums
                            .get(i)
                            .map(|d| d.misregistration_um)
                            .unwrap_or([0.0, 0.0]);
                        drum.misregistration_um = [base_v[0] * scale, base_v[1] * scale];
                    }
                } else {
                    for (i, drum) in self.current.riso.drums.iter_mut().enumerate() {
                        let dir = RISO_FALLBACK_DIRS[i % RISO_FALLBACK_DIRS.len()];
                        drum.misregistration_um = [dir[0] * target, dir[1] * target];
                    }
                }
            }
            SliderId::RisoRollerMarks => {
                self.current.riso.roller_marks = value.clamp(0.0, 0.8);
            }
            SliderId::RisoSmudge => {
                self.current.riso.smudge = value.clamp(0.0, 0.6);
            }
            SliderId::RisoOverprint => {
                self.current.riso.overprint_multiply = value.clamp(0.5, 1.0);
            }

            // Xerox
            SliderId::XeroxGenerations => {
                self.current.xerox.generations = value.round().clamp(1.0, 6.0) as u32;
            }
            SliderId::XeroxContrast => {
                self.current.xerox.contrast = value.clamp(1.0, 3.0);
            }
            SliderId::XeroxSpeckle => {
                self.current.xerox.speckle = value.clamp(0.0, 1.0);
            }
            SliderId::XeroxStreaks => {
                self.current.xerox.streaks = value.clamp(0.0, 0.8);
            }
            SliderId::XeroxBorderShadow => {
                self.current.xerox.border_shadow = value.clamp(0.0, 1.0);
            }

            // Letterpress
            SliderId::LetterpressDeboss => {
                self.current.letterpress.deboss = value.clamp(0.0, 1.0);
            }
            SliderId::LetterpressLightAngle => {
                self.current.letterpress.light_angle_deg = value.clamp(0.0, 360.0);
            }
            SliderId::LetterpressSquashHalo => {
                self.current.letterpress.squash_halo = value.clamp(0.0, 1.0);
            }
            SliderId::LetterpressWoodgrain => {
                self.current.letterpress.woodgrain = value.clamp(0.0, 0.8);
            }

            // Screenprint
            SliderId::ScreenOpacity => {
                let v = value.clamp(0.4, 1.0);
                if (v - self.get(SliderId::ScreenOpacity)).abs() <= 1e-6 {
                    return;
                }
                for layer in &mut self.current.screenprint.layers {
                    layer.opacity = v;
                }
            }
            SliderId::ScreenMeshTooth => {
                self.current.screenprint.mesh_roughness = value.clamp(0.0, 1.0);
            }
            SliderId::ScreenSqueegee => {
                self.current.screenprint.squeegee_streak = value.clamp(0.0, 0.6);
            }
            SliderId::ScreenPlateShift => {
                let target = value.clamp(0.0, 400.0);
                let base_max = screen_max_shift(&self.baseline);
                if base_max > 1e-4 {
                    let scale = target / base_max;
                    for (i, layer) in self.current.screenprint.layers.iter_mut().enumerate() {
                        let base_v = self
                            .baseline
                            .screenprint
                            .layers
                            .get(i)
                            .map(|l| l.misregistration_um)
                            .unwrap_or([0.0, 0.0]);
                        layer.misregistration_um = [base_v[0] * scale, base_v[1] * scale];
                    }
                } else {
                    for (i, layer) in self.current.screenprint.layers.iter_mut().enumerate() {
                        if i == 0 {
                            layer.misregistration_um = [0.0, 0.0];
                        } else {
                            let dir = SCREEN_FALLBACK_DIRS[(i - 1) % SCREEN_FALLBACK_DIRS.len()];
                            layer.misregistration_um = [dir[0] * target, dir[1] * target];
                        }
                    }
                }
            }

            // Mimeograph
            SliderId::MimeoBleed => {
                self.current.mimeograph.bleed_um = value.clamp(0.0, 250.0);
            }
            SliderId::MimeoFiberWick => {
                self.current.mimeograph.fiber_wick = value.clamp(0.0, 1.0);
            }
            SliderId::MimeoSpiritFade => {
                self.current.mimeograph.spirit_fade = value.clamp(0.0, 0.8);
            }
            SliderId::MimeoEdgeWashout => {
                self.current.mimeograph.edge_washout = value.clamp(0.0, 0.6);
            }

            // Thermal
            SliderId::ThermalDotPx => {
                self.current.thermal.dot_px = value.clamp(1.0, 4.0);
            }
            SliderId::ThermalHeatBanding => {
                self.current.thermal.heat_banding = value.clamp(0.0, 0.8);
            }
            SliderId::ThermalNozzleStreaks => {
                self.current.thermal.nozzle_streaks = value.clamp(0.0, 0.5);
            }
            SliderId::ThermalFade => {
                self.current.thermal.fade = value.clamp(0.0, 0.6);
            }

            // Composable Stack Passes
            SliderId::StackXeroxGenerations => {
                self.stack_passes.xerox_generations = value.round().clamp(1.0, 5.0);
            }
            SliderId::StackDebossDepth => {
                self.stack_passes.deboss_depth = value.clamp(0.10, 1.20);
            }
            SliderId::StackDyeBleedUm => {
                self.stack_passes.dye_bleed_um = value.clamp(40.0, 320.0);
            }
            SliderId::StackThermalBanding => {
                self.stack_passes.thermal_banding_amt = value.clamp(0.10, 1.20);
            }
            SliderId::StackRollerMarks => {
                self.stack_passes.roller_marks_amt = value.clamp(0.10, 1.00);
            }
        }
        self.recompute_dirty();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_preset_for_kind(kind: ProcessKind) -> &'static str {
        match kind {
            ProcessKind::CmykOffset => "cmyk-comic-1964",
            ProcessKind::Riso => "riso-pink-blue",
            ProcessKind::Xerox => "xerox-zine-1982",
            ProcessKind::Letterpress => "letterpress-broadside",
            ProcessKind::Screenprint => "screenprint-poster",
            ProcessKind::Mimeograph => "mimeograph-ditto-1968",
            ProcessKind::Thermal => "thermal-receipt",
        }
    }

    #[test]
    fn available_presets_orders_processes_first() {
        let presets = available_presets();
        assert!(!presets.is_empty(), "expected usable presets");

        let first_pub = presets.iter().position(|p| p.category != "process");
        if let Some(idx) = first_pub {
            assert!(
                presets[..idx].iter().all(|p| p.category == "process"),
                "all process presets must appear before publication presets"
            );
            assert!(
                presets[idx..].iter().all(|p| p.category != "process"),
                "no process preset may appear after publication presets"
            );
        }

        let proc_names: Vec<&str> = presets
            .iter()
            .filter(|p| p.category == "process")
            .map(|p| p.name.as_str())
            .collect();
        for (i, expected) in PROCESS_ORDER.iter().enumerate() {
            assert_eq!(proc_names.get(i).copied(), Some(*expected));
        }

        // Unusable presets (e.g. general-weekly-1962-4c) must be excluded.
        assert!(!presets.iter().any(|p| p.name == "general-weekly-1962-4c"));
    }

    #[test]
    fn slider_roundtrip_reset_and_dirty_all_processes() {
        let all_kinds = [
            ProcessKind::CmykOffset,
            ProcessKind::Riso,
            ProcessKind::Xerox,
            ProcessKind::Letterpress,
            ProcessKind::Screenprint,
            ProcessKind::Mimeograph,
            ProcessKind::Thermal,
        ];

        for kind in all_kinds {
            let preset_name = test_preset_for_kind(kind);
            let mut session = ParamSession::from_preset(preset_name)
                .unwrap_or_else(|e| panic!("failed to load {preset_name}: {e}"));
            assert_eq!(session.process_kind(), kind);
            assert!(!session.is_dirty(), "{preset_name} should start clean");
            assert!(!kind.label().is_empty());

            let sliders: Vec<SliderSpec> = core_sliders()
                .iter()
                .chain(process_sliders(kind).iter())
                .copied()
                .collect();

            for spec in sliders {
                let orig = session.get(spec.id);
                // Pick a target value inside [min, max] distinct from orig, aligned to step.
                let mid = spec.min + ((spec.max - spec.min) * 0.5 / spec.step).round() * spec.step;
                let target = if (mid - orig).abs() >= spec.step {
                    mid
                } else if (spec.max - orig).abs() >= spec.step {
                    spec.max
                } else {
                    spec.min
                };
                let target = target.clamp(spec.min, spec.max);

                session.set(spec.id, target);
                let got = session.get(spec.id);
                assert!(
                    (got - target).abs() <= 1e-3,
                    "roundtrip mismatch for {preset_name} {:?}: set {target}, got {got}",
                    spec.id
                );
                assert!(
                    session.is_dirty(),
                    "{preset_name} {:?} should be dirty after changing {orig} -> {target}",
                    spec.id
                );

                // Exercise zero/min -> max roundtrip (critical for vector-scaled drift sliders).
                session.set(spec.id, spec.min);
                assert!(
                    (session.get(spec.id) - spec.min).abs() <= 1e-3,
                    "min roundtrip mismatch for {preset_name} {:?}",
                    spec.id
                );
                session.set(spec.id, spec.max);
                assert!(
                    (session.get(spec.id) - spec.max).abs() <= 1e-3,
                    "max roundtrip mismatch for {preset_name} {:?}",
                    spec.id
                );

                session.reset();
                assert!(
                    !session.is_dirty(),
                    "{preset_name} should be clean after reset"
                );
                assert!(
                    (session.get(spec.id) - orig).abs() <= 1e-3,
                    "{preset_name} {:?} should match baseline after reset",
                    spec.id
                );
            }
        }
    }

    #[test]
    fn cmyk_plate_drift_keeps_black_anchored_and_handles_zero_baseline() {
        let mut comic = ParamSession::from_preset("cmyk-comic-1964").unwrap();
        let base_jitter = comic.baseline.cmyk.plate_jitter_um;
        let base_drift = comic.get(SliderId::CmykPlateDrift);
        assert!(base_drift > 100.0);

        comic.set(SliderId::CmykPlateDrift, 0.0);
        assert!((comic.get(SliderId::CmykPlateDrift) - 0.0).abs() <= 1e-4);
        assert_eq!(comic.current.press.misregistration_um["K"], [0.0, 0.0]);
        assert!((comic.current.cmyk.plate_jitter_um - 0.0).abs() <= 1e-4);

        // Scaling back up from 0 uses baseline directions & jitter ratio.
        comic.set(SliderId::CmykPlateDrift, base_drift * 0.5);
        assert!((comic.get(SliderId::CmykPlateDrift) - base_drift * 0.5).abs() <= 1e-3);
        assert_eq!(comic.current.press.misregistration_um["K"], [0.0, 0.0]);
        assert!((comic.current.cmyk.plate_jitter_um - base_jitter * 0.5).abs() <= 1e-3);

        // Zero-baseline preset (e.g. newspaper-1961) uses fallback directions cleanly.
        let mut news = ParamSession::from_preset("newspaper-1961").unwrap();
        assert_eq!(news.process_kind(), ProcessKind::CmykOffset);
        assert!((news.get(SliderId::CmykPlateDrift) - 0.0).abs() <= 1e-4);
        news.set(SliderId::CmykPlateDrift, 120.0);
        assert!((news.get(SliderId::CmykPlateDrift) - 120.0).abs() <= 1e-2);
        assert_eq!(news.current.press.misregistration_um["K"], [0.0, 0.0]);
    }

    #[test]
    fn screenprint_plate_shift_keeps_anchor_layer_fixed() {
        let mut sp = ParamSession::from_preset("screenprint-poster").unwrap();
        assert_eq!(sp.baseline.screenprint.layers[0].misregistration_um, [0.0, 0.0]);
        sp.set(SliderId::ScreenPlateShift, 150.0);
        assert_eq!(sp.current.screenprint.layers[0].misregistration_um, [0.0, 0.0]);
        assert!((sp.get(SliderId::ScreenPlateShift) - 150.0).abs() <= 1e-2);
    }

    #[test]
    fn format_value_formats_units_cleanly() {
        let blur = core_sliders()
            .iter()
            .find(|s| s.id == SliderId::ScanBlur)
            .unwrap();
        assert_eq!(blur.format_value(24.0), "24 µm");

        let angle = process_sliders(ProcessKind::Letterpress)
            .iter()
            .find(|s| s.id == SliderId::LetterpressLightAngle)
            .unwrap();
        assert_eq!(angle.format_value(135.0), "135°");

        let seed = core_sliders()
            .iter()
            .find(|s| s.id == SliderId::Seed)
            .unwrap();
        assert_eq!(seed.format_value(-0.0), "0");
    }

    #[test]
    fn set_current_and_cached_dirty_flag_track_modifications() {
        let mut session = ParamSession::from_preset("cmyk-offset-vintage").unwrap();
        assert!(!session.is_dirty());

        // Replacing current with an identical clone stays clean.
        let baseline_clone = session.baseline.clone();
        session.set_current(baseline_clone);
        assert!(!session.is_dirty());

        // Replacing current with studio-saved modified params marks dirty.
        let mut restored = session.baseline.clone();
        restored.scan.blur_um = 72.0;
        restored.paper.grain = 0.028;
        session.set_current(restored);
        assert!(session.is_dirty());
        assert!((session.get(SliderId::ScanBlur) - 72.0).abs() <= 1e-4);
        assert!((session.get(SliderId::PaperGrain) - 0.028).abs() <= 1e-5);

        // Dragging scan blur above 60 µm works up to 100 µm without clamping at 60.
        session.set(SliderId::ScanBlur, 85.0);
        assert!(session.is_dirty());
        assert!((session.get(SliderId::ScanBlur) - 85.0).abs() <= 1e-4);

        // Reset restores baseline and clears cached dirty flag.
        session.reset();
        assert!(!session.is_dirty());
    }

    #[test]
    fn slider_specs_and_short_labels_match_contract() {
        let grain = core_sliders()
            .iter()
            .find(|s| s.id == SliderId::PaperGrain)
            .unwrap();
        assert!((grain.step - 0.001).abs() <= 1e-6);

        let fibers = core_sliders()
            .iter()
            .find(|s| s.id == SliderId::PaperFibres)
            .unwrap();
        assert_eq!(fibers.label, "Paper Fibers");

        let blur = core_sliders()
            .iter()
            .find(|s| s.id == SliderId::ScanBlur)
            .unwrap();
        assert!((blur.max - 100.0).abs() <= 1e-6);

        let shift = process_sliders(ProcessKind::Screenprint)
            .iter()
            .find(|s| s.id == SliderId::ScreenPlateShift)
            .unwrap();
        assert!((shift.max - 400.0).abs() <= 1e-6);

        let presets = available_presets();
        let thermal = presets
            .iter()
            .find(|p| p.name == "thermal-receipt")
            .expect("thermal-receipt preset should exist");
        assert_eq!(thermal.short_label, "Thermal");
    }

    #[test]
    fn stack_passes_pipeline_steps_roundtrip_and_order() {
        let mut stack = StackPasses::default();
        assert!(!stack.any_enabled());
        assert!(stack.to_pipeline_steps().is_empty());

        stack.xerox_recopy = true;
        stack.xerox_generations = 3.0;
        stack.deboss_relief = true;
        stack.deboss_depth = 0.85;
        stack.dye_bleed = true;
        stack.dye_bleed_um = 200.0;
        stack.thermal_banding = true;
        stack.thermal_banding_amt = 0.65;
        stack.roller_tracks = true;
        stack.roller_marks_amt = 0.50;
        assert!(stack.any_enabled());
        assert_eq!(stack.enabled_count(), 5);

        let steps = stack.to_pipeline_steps();
        assert_eq!(steps.len(), 5);

        // Verify physical order: DyeBleed -> RollerMarks -> ThermalHead -> DebossSheet -> XeroxCopy
        assert!(matches!(
            &steps[0],
            PipelineStep::SheetFx(fx)
                if fx.dye_bleed.as_ref().is_some_and(|b| {
                    (b.bleed_um - 200.0).abs() < 1e-4
                        && (b.fiber_wick - (200.0 / 320.0 * 0.65)).abs() < 1e-4
                })
        ));
        assert!(matches!(
            &steps[1],
            PipelineStep::SheetFx(fx)
                if fx.roller_marks.as_ref().is_some_and(|r| {
                    (r.strength - 0.50).abs() < 1e-4 && (r.smudge - 0.275).abs() < 1e-4
                })
        ));
        assert!(matches!(
            &steps[2],
            PipelineStep::SheetFx(fx)
                if fx.thermal_head.as_ref().is_some_and(|t| {
                    (t.heat_banding - 0.65).abs() < 1e-4
                        && (t.nozzle_streaks - 0.65 * 0.75).abs() < 1e-4
                        && (t.fade - 0.65 * 0.22).abs() < 1e-4
                        && (t.dot_px - 2.2).abs() < 1e-4
                })
        ));
        assert!(matches!(
            &steps[3],
            PipelineStep::SheetFx(fx)
                if fx.deboss_sheet.as_ref().is_some_and(|d| {
                    (d.depth - 0.85).abs() < 1e-4
                        && (d.light_angle_deg - 135.0).abs() < 1e-4
                        && (d.width_um - 165.0).abs() < 1e-4
                })
        ));
        assert!(matches!(
            &steps[4],
            PipelineStep::SheetFx(fx)
                if fx.xerox_copy.as_ref().is_some_and(|x| {
                    x.generations == 3
                        && (x.contrast - 1.55).abs() < 1e-4
                        && (x.color_ghost - 0.18).abs() < 1e-4
                })
        ));

        let restored = StackPasses::from_pipeline_steps(&steps);
        assert_eq!(restored, stack);

        // Verify all emitted CLI append JSONs parse cleanly through papel::pipeline::parse_step_spec
        let jsons = stack.to_cli_append_jsons();
        assert_eq!(jsons.len(), 5);
        let parsed: Vec<PipelineStep> = jsons
            .iter()
            .map(|j| papel::pipeline::parse_step_spec(j).expect("parse append JSON"))
            .collect();
        let restored_from_json = StackPasses::from_pipeline_steps(&parsed);
        assert_eq!(restored_from_json, stack);
    }

    #[test]
    fn stack_passes_apply_cli_spec_parses_and_validates() {
        let mut s = StackPasses::default();
        s.apply_cli_spec("deboss:0.85").unwrap();
        s.apply_cli_spec("xerox:3").unwrap();
        s.apply_cli_spec("roller").unwrap();
        s.apply_cli_spec("bleed:180").unwrap();
        s.apply_cli_spec("thermal:0.65").unwrap();

        assert!(s.deboss_relief);
        assert!((s.deboss_depth - 0.85).abs() < 1e-4);
        assert!(s.xerox_recopy);
        assert!((s.xerox_generations - 3.0).abs() < 1e-4);
        assert!(s.roller_tracks);
        assert!((s.roller_marks_amt - 0.45).abs() < 1e-4);
        assert!(s.dye_bleed);
        assert!((s.dye_bleed_um - 180.0).abs() < 1e-4);
        assert!(s.thermal_banding);
        assert!((s.thermal_banding_amt - 0.65).abs() < 1e-4);

        // Clamping & error cases
        let mut s2 = StackPasses::default();
        s2.apply_cli_spec("xerox:99").unwrap();
        assert!((s2.xerox_generations - 5.0).abs() < 1e-4);
        assert!(s2.apply_cli_spec("bogus:1").is_err());
        assert!(s2.apply_cli_spec("deboss:not-a-number").is_err());
        assert!(s2.apply_cli_spec("").is_err());
    }

    #[test]
    fn build_cli_command_formats_preset_recipe_and_stack_appends() {
        let mut sess = ParamSession::from_preset("riso-pink-blue").unwrap();
        sess.set_baseline_seed(42);
        sess.toggle_stack_pass(StackPassId::DebossRelief);
        sess.set(SliderId::StackDebossDepth, 0.90);
        sess.toggle_stack_pass(StackPassId::XeroxRecopy);
        sess.set(SliderId::StackXeroxGenerations, 3.0);
        sess.set(SliderId::PaperYellowing, 0.22);

        let art_path = Path::new("/tmp/my artwork/poster.png");
        let cmd = sess.build_cli_command(Some(art_path), None, false);
        assert!(cmd.starts_with("papel render --preset riso-pink-blue"));
        assert!(cmd.contains("--artwork '/tmp/my artwork/poster.png'"));
        assert!(!cmd.contains("--block"));
        assert!(cmd.contains("--seed 42"));
        assert!(cmd.contains("--set paper.yellowing=0.22"));
        assert!(cmd.contains("--append '{\"deboss_sheet\":"));
        assert!(cmd.contains("--append '{\"xerox_copy\":"));
        assert!(cmd.contains("\"generations\":3"));

        // Spec file uses --spec, --block is emitted when requested, and custom recipe uses --recipe
        let recipe = Recipe {
            name: "hybrid-zine".to_string(),
            seed: 13,
            dpi: 300.0,
            ..Default::default()
        };
        let mut r_sess =
            ParamSession::from_recipe(recipe, Some(PathBuf::from("recipes/hybrid-zine.yaml")));
        r_sess.toggle_stack_pass(StackPassId::RollerTracks);
        let spec_path = Path::new("examples/specs/one-thing.yaml");
        let r_cmd = r_sess.build_cli_command(Some(spec_path), None, true);
        assert!(r_cmd.starts_with("papel render --recipe recipes/hybrid-zine.yaml"));
        assert!(r_cmd.contains("--spec examples/specs/one-thing.yaml"));
        assert!(r_cmd.contains(" --block "));
        assert!(r_cmd.contains("--seed 13"));
        assert!(r_cmd.contains("--append '{\"roller_marks\":"));
    }

    fn extract_cli_sets(cmd: &str) -> Vec<String> {
        let mut sets = Vec::new();
        let mut rest = cmd;
        while let Some(idx) = rest.find(" --set ") {
            rest = &rest[idx + 7..];
            if let Some(after_q) = rest.strip_prefix('\'') {
                let end = after_q.find('\'').expect("closing quote");
                sets.push(after_q[..end].to_string());
                rest = &after_q[end + 1..];
            } else {
                let end = rest.find(' ').unwrap_or(rest.len());
                sets.push(rest[..end].to_string());
                rest = &rest[end..];
            }
        }
        sets
    }

    #[test]
    fn build_cli_command_emits_block_and_indexed_overrides_that_apply_cleanly() {
        // 1. CMYK Plate Drift
        let mut cmyk = ParamSession::from_preset("cmyk-comic-1964").unwrap();
        cmyk.set(SliderId::CmykPlateDrift, 260.0);
        let cmyk_cmd = cmyk.build_cli_command(Some(Path::new("poster.png")), None, true);
        assert!(cmyk_cmd.contains("--block"));
        assert!(cmyk_cmd.contains("press.misregistration_um.C=["));
        assert!(cmyk_cmd.contains("press.misregistration_um.M=["));
        assert!(cmyk_cmd.contains("press.misregistration_um.Y=["));
        let cmyk_sets = extract_cli_sets(&cmyk_cmd);
        let mut applied_cmyk = load_preset("cmyk-comic-1964").unwrap();
        papel::model::apply_sets(&mut applied_cmyk, &cmyk_sets)
            .expect("CMYK --set overrides must apply cleanly");
        assert!((cmyk_max_drift(&applied_cmyk) - 260.0).abs() < 1.0);

        // 2. Riso Ink Grain + Drum Drift
        let mut riso = ParamSession::from_preset("riso-pink-blue").unwrap();
        riso.set(SliderId::RisoInkGrain, 0.48);
        riso.set(SliderId::RisoDrumDrift, 280.0);
        let riso_cmd = riso.build_cli_command(Some(Path::new("poster.png")), None, false);
        assert!(!riso_cmd.contains("--block"));
        assert!(riso_cmd.contains("--set riso.ink_grain=0.48"));
        assert!(riso_cmd.contains("--set riso.drums.0.grain="));
        assert!(riso_cmd.contains("riso.drums.0.misregistration_um=["));
        let riso_sets = extract_cli_sets(&riso_cmd);
        let mut applied_riso = load_preset("riso-pink-blue").unwrap();
        papel::model::apply_sets(&mut applied_riso, &riso_sets)
            .expect("Riso --set overrides must apply cleanly");
        assert!((applied_riso.riso.ink_grain - 0.48).abs() < 1e-3);
        assert!((riso_max_drift(&applied_riso) - 280.0).abs() < 1.0);
        for (i, d) in applied_riso.riso.drums.iter().enumerate() {
            assert!(
                (d.grain - riso.current.riso.drums[i].grain).abs() < 2e-3,
                "drum {i} grain mismatch"
            );
        }

        // 3. Screenprint Opacity + Plate Shift
        let mut screen = ParamSession::from_preset("screenprint-poster").unwrap();
        screen.set(SliderId::ScreenOpacity, 0.72);
        screen.set(SliderId::ScreenPlateShift, 310.0);
        let screen_cmd = screen.build_cli_command(Some(Path::new("poster.png")), None, true);
        assert!(screen_cmd.contains("--block"));
        assert!(screen_cmd.contains("--set screenprint.layers.0.opacity=0.72"));
        assert!(screen_cmd.contains("screenprint.layers.1.misregistration_um=["));
        let screen_sets = extract_cli_sets(&screen_cmd);
        let mut applied_screen = load_preset("screenprint-poster").unwrap();
        papel::model::apply_sets(&mut applied_screen, &screen_sets)
            .expect("Screenprint --set overrides must apply cleanly");
        assert!((applied_screen.screenprint.layers[0].opacity - 0.72).abs() < 1e-3);
        assert!((screen_max_shift(&applied_screen) - 310.0).abs() < 1.0);
    }

    #[test]
    fn split_pipeline_steps_preserves_non_shortcut_and_customized_steps_and_deboss_label() {
        // Distinct deboss label on StackDebossDepth vs LetterpressDeboss
        let lp_deboss = process_sliders(ProcessKind::Letterpress)
            .iter()
            .find(|s| s.id == SliderId::LetterpressDeboss)
            .unwrap();
        let stack_deboss = StackPassId::DebossRelief.slider_spec();
        assert_eq!(lp_deboss.label, "Deboss Depth");
        assert_eq!(stack_deboss.label, "Deboss Relief");
        assert_ne!(lp_deboss.label, stack_deboss.label);

        let transfer_step =
            papel::pipeline::parse_step_spec(r#"{"transfer":{"misregister":{"jitter_um":30}}}"#)
                .unwrap();
        let spirit_step =
            papel::pipeline::parse_step_spec(r#"{"spirit_fade":{"fade":0.55}}"#).unwrap();
        let custom_xerox = papel::pipeline::parse_step_spec(
            r#"{"xerox_copy":{"generations":2,"contrast":2.4,"color_ghost":0.0}}"#,
        )
        .unwrap();
        let custom_deboss = papel::pipeline::parse_step_spec(
            r#"{"deboss_sheet":{"depth":0.8,"light_angle_deg":45}}"#,
        )
        .unwrap();
        let scan_step =
            papel::pipeline::parse_step_spec(r#"{"scan":{"grey":true}}"#).unwrap();

        let mut studio_stack = StackPasses::default();
        studio_stack.apply_cli_spec("deboss:0.85").unwrap();
        studio_stack.apply_cli_spec("xerox:3").unwrap();
        let studio_steps = studio_stack.to_pipeline_steps();

        let mut combined = vec![
            transfer_step.clone(),
            spirit_step.clone(),
            custom_xerox.clone(),
            custom_deboss.clone(),
        ];
        combined.extend(studio_steps.clone());

        let (extra, extracted) = StackPasses::split_pipeline_steps(&combined);
        assert_eq!(extra.len(), 4);
        assert_eq!(extracted, studio_stack);

        // If a non-shortcut step (scan) follows a Studio step, order is preserved without extracting
        let mut after_studio = studio_steps;
        after_studio.push(scan_step);
        let (extra_after, extracted_after) = StackPasses::split_pipeline_steps(&after_studio);
        assert_eq!(extra_after.len(), 3);
        assert!(!extracted_after.any_enabled());
    }
}
