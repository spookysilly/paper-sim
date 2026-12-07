use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Deserializer, Serialize};

use crate::img::{GrayImg, RgbImg};

pub const INKS: [&str; 5] = ["K", "C", "M", "Y", "S"];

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

// ================================================================================================
// Parameter structs
// ================================================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PageParams {
    pub width_in: f32,
    pub height_in: f32,
    pub dpi: f32,
    pub seed: u64,
}

impl Default for PageParams {
    fn default() -> Self {
        Self {
            width_in: 8.5,
            height_in: 11.0,
            dpi: 300.0,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PaperParams {
    pub color: [f32; 3],
    pub yellowing: f32,
    pub edge_yellowing: f32,
    pub edge_yellowing_mm: f32,
    pub mottle: f32,
    pub mottle_mm: f32,
    pub grain: f32,
    pub grain_mm: f32,
    pub fibres: f32,
    pub fibre_length_mm: f32,
    pub fibre_contrast: f32,
    pub foxing: f32,
    pub foxing_mm: f32,
    pub speck_page_spread: f32,
    pub specks: f32,
    pub speck_mm: f32,
    pub speck_contrast: f32,
    pub flecks: f32,
    pub fleck_contrast: f32,
    pub shives: f32,
    pub shive_mm: f32,
    pub speck_clustering: f32,
    pub hairs: f32,
    pub setoff: f32,
    pub show_through: f32,
    pub show_through_mm: f32,
    pub edge_wear: f32,
    pub creases: i32,
    pub crease_strength: f32,
    pub octave_mm: Vec<f32>,
    pub octave_amp: Vec<f32>,
    #[serde(deserialize_with = "de_vec_or_null")]
    pub stock_colors: Vec<f32>,
    pub stock_spread: f32,
    pub fine_texture: f32,
    pub tint_gradient: f32,
    pub toning: f32,
    pub age_variation: f32,
    pub texture_bank: Option<String>,
    pub texture_bank_mix: f32,
}

impl Default for PaperParams {
    fn default() -> Self {
        Self {
            color: [0.925, 0.905, 0.845],
            yellowing: 0.15,
            edge_yellowing: 0.25,
            edge_yellowing_mm: 12.0,
            mottle: 0.025,
            mottle_mm: 10.0,
            grain: 0.02,
            grain_mm: 0.06,
            fibres: 0.25,
            fibre_length_mm: 1.0,
            fibre_contrast: 0.05,
            foxing: 0.0,
            foxing_mm: 1.0,
            speck_page_spread: 0.0,
            specks: 0.0,
            speck_mm: 0.12,
            speck_contrast: 0.1,
            flecks: 0.0,
            fleck_contrast: 0.05,
            shives: 0.0,
            shive_mm: 0.8,
            speck_clustering: 0.6,
            hairs: 0.0,
            setoff: 0.0,
            show_through: 0.05,
            show_through_mm: 0.25,
            edge_wear: 0.0,
            creases: 0,
            crease_strength: 0.4,
            octave_mm: vec![0.0425, 0.085, 0.17, 0.34, 0.68, 1.36, 2.72],
            octave_amp: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            stock_colors: Vec::new(),
            stock_spread: 0.0,
            fine_texture: 1.0,
            tint_gradient: 0.0,
            toning: 0.0,
            age_variation: 0.0,
            texture_bank: None,
            texture_bank_mix: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PressStageParams {
    pub process: String,
    pub screening: String,
    pub lpi: f32,
    pub angles: HashMap<String, f32>,
    pub dot_shape: String,
    pub fm_dot_um: f32,
    pub dot_gain: f32,
    pub dot_roughness_um: f32,
    pub dot_blur_um: f32,
    pub min_dot: f32,
    pub shadow_plug: f32,
    pub picture_gain_variation: f32,
    pub scan_alias: f32,
    pub grid_drift: f32,
    pub dot_noise: f32,
    pub gain_compensation: f32,
    pub ink_spread_um: f32,
    pub ink_colors: HashMap<String, [f32; 3]>,
    pub ink_density: HashMap<String, f32>,
    pub density_variation: f32,
    pub ink_grain: f32,
    pub density_variation_mm: f32,
    pub starvation: f32,
    pub starvation_dir: String,
    pub misregistration_um: HashMap<String, [f32; 2]>,
    pub slur_um: f32,
    pub slur_angle_deg: f32,
}

impl Default for PressStageParams {
    fn default() -> Self {
        let angles = HashMap::from([
            ("K".to_string(), 45.0),
            ("C".to_string(), 15.0),
            ("M".to_string(), 75.0),
            ("Y".to_string(), 0.0),
            ("S".to_string(), 15.0),
        ]);
        let ink_colors = HashMap::from([
            ("K".to_string(), [0.12, 0.11, 0.11]),
            ("C".to_string(), [0.0, 0.58, 0.84]),
            ("M".to_string(), [0.84, 0.13, 0.45]),
            ("Y".to_string(), [0.98, 0.86, 0.10]),
            ("S".to_string(), [0.80, 0.18, 0.15]),
        ]);
        let ink_density = HashMap::from([
            ("K".to_string(), 1.0),
            ("C".to_string(), 1.0),
            ("M".to_string(), 1.0),
            ("Y".to_string(), 1.0),
            ("S".to_string(), 1.0),
        ]);
        let misregistration_um = HashMap::from([
            ("K".to_string(), [0.0, 0.0]),
            ("C".to_string(), [0.0, 0.0]),
            ("M".to_string(), [0.0, 0.0]),
            ("Y".to_string(), [0.0, 0.0]),
            ("S".to_string(), [0.0, 0.0]),
        ]);
        Self {
            process: "bw".to_string(),
            screening: "am".to_string(),
            lpi: 120.0,
            angles,
            dot_shape: "round".to_string(),
            fm_dot_um: 30.0,
            dot_gain: 0.15,
            dot_roughness_um: 4.0,
            dot_blur_um: 0.0,
            min_dot: 0.0,
            shadow_plug: 0.0,
            picture_gain_variation: 0.0,
            scan_alias: 0.0,
            grid_drift: 0.0,
            dot_noise: 0.0,
            gain_compensation: 0.6,
            ink_spread_um: 10.0,
            ink_colors,
            ink_density,
            density_variation: 0.05,
            ink_grain: 0.0,
            density_variation_mm: 35.0,
            starvation: 0.0,
            starvation_dir: "y".to_string(),
            misregistration_um,
            slur_um: 0.0,
            slur_angle_deg: 90.0,
        }
    }
}

impl PressStageParams {
    /// Fill any missing ink keys in `angles`, `ink_colors`, `ink_density`, and `misregistration_um`
    /// from the defaults (mirrors Python `PressParams.from_dict`).
    pub fn merge_defaults(&mut self) {
        let def = Self::default();
        for (k, v) in def.angles {
            self.angles.entry(k).or_insert(v);
        }
        for (k, v) in def.ink_colors {
            self.ink_colors.entry(k).or_insert(v);
        }
        for (k, v) in def.ink_density {
            self.ink_density.entry(k).or_insert(v);
        }
        for (k, v) in def.misregistration_um {
            self.misregistration_um.entry(k).or_insert(v);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TypeParams {
    pub edge_roughness_um: f32,
    pub bleed_um: f32,
    pub inking_variation: f32,
    pub squash_halo: f32,
    pub baseline_wobble_um: f32,
    pub film_density: f32,
    pub solid_density: f32,
    pub weight_um: f32,
    pub impression_um: f32,
    pub impression_ink: f32,
    pub breaks: f32,
    pub fill_in: f32,
    pub ghost: f32,
    pub ghost_mm: f32,
    pub fill_by_area: bool,
    pub area_ink: f32,
    pub letter_ink: f32,
    pub damage_in_ink: bool,
    pub bold_smooth: f32,
    pub dot_variation: f32,
    pub pinhole_clustering: f32,
    pub riding: f32,
    pub edge_variation: f32,
    pub damage: f32,
    pub wander_um: f32,
    pub solid_mottle: f32,
    pub pinholes: f32,
    pub tint_offset_um: f32,
    pub tint_unevenness: f32,
}

impl Default for TypeParams {
    fn default() -> Self {
        Self {
            edge_roughness_um: 6.0,
            bleed_um: 6.0,
            inking_variation: 0.06,
            squash_halo: 0.0,
            baseline_wobble_um: 0.0,
            film_density: 1.0,
            solid_density: 1.0,
            weight_um: 0.0,
            impression_um: 0.0,
            impression_ink: 0.0,
            breaks: 0.0,
            fill_in: 0.0,
            ghost: 0.0,
            ghost_mm: 0.35,
            fill_by_area: false,
            area_ink: 0.0,
            letter_ink: 0.9,
            damage_in_ink: false,
            bold_smooth: 0.0,
            dot_variation: 0.0,
            pinhole_clustering: 0.0,
            riding: 0.0,
            edge_variation: 0.0,
            damage: 0.0,
            wander_um: 0.0,
            solid_mottle: 0.0,
            pinholes: 0.0,
            tint_offset_um: 0.0,
            tint_unevenness: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoParams {
    pub grain: f32,
    pub grain_um: f32,
    pub contrast: f32,
    pub gamma: f32,
    pub highlight_rolloff: f32,
    pub black_floor: f32,
    pub softness_mm: f32,
    pub vignette: f32,
    pub sepia: f32,
    pub border_rough_um: f32,
}

impl Default for PhotoParams {
    fn default() -> Self {
        Self {
            grain: 0.04,
            grain_um: 25.0,
            contrast: 1.0,
            gamma: 1.0,
            highlight_rolloff: 0.2,
            black_floor: 0.06,
            softness_mm: 0.04,
            vignette: 0.08,
            sepia: 0.0,
            border_rough_um: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ScanParams {
    pub noise: f32,
    pub noise_px: f32,
    pub chroma_noise: f32,
    pub blur_um: f32,
    pub skew_deg: f32,
    pub lighting_falloff: f32,
    pub lighting_angle_deg: f32,
    pub gutter: String,
    pub gutter_depth: f32,
    pub gutter_mm: f32,
    pub curl_mm: f32,
    pub black_level: f32,
    pub white_level: f32,
    pub light_blotch: f32,
    pub banding: f32,
    pub sharpen: f32,
    pub sharpen_um: f32,
    pub sharpen_share: f32,
    pub blur_jitter: f32,
    pub lighting_jitter: f32,
    pub focus_variation: f32,
    pub edge_shade: f32,
    pub edge_shade_mm: f32,
    pub exposure_jitter: f32,
    pub wb_warm: f32,
    pub wb_jitter: f32,
    #[serde(deserialize_with = "de_vec_or_null")]
    pub jpeg_choices: Vec<f32>,
    pub white_balance: [f32; 3],
    pub jpeg_quality: i32,
    pub grey: bool,
}

impl Default for ScanParams {
    fn default() -> Self {
        Self {
            noise: 0.008,
            noise_px: 0.7,
            chroma_noise: 0.3,
            blur_um: 35.0,
            skew_deg: 0.0,
            lighting_falloff: 0.04,
            lighting_angle_deg: 30.0,
            gutter: "none".to_string(),
            gutter_depth: 0.0,
            gutter_mm: 20.0,
            curl_mm: 0.0,
            black_level: 0.02,
            white_level: 0.985,
            light_blotch: 0.0,
            banding: 0.0,
            sharpen: 0.0,
            sharpen_um: 150.0,
            sharpen_share: 0.0,
            blur_jitter: 0.0,
            lighting_jitter: 0.0,
            focus_variation: 0.0,
            edge_shade: 0.0,
            edge_shade_mm: 8.0,
            exposure_jitter: 0.0,
            wb_warm: 0.0,
            wb_jitter: 0.0,
            jpeg_choices: Vec::new(),
            white_balance: [1.0, 1.0, 1.0],
            jpeg_quality: 0,
            grey: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CmykParams {
    pub enabled: bool,
    pub ucr: f32,
    pub black_start: f32,
    pub trapping: f32,
    pub ben_day: bool,
    pub keep_black_line: bool,
    pub plate_jitter_um: f32,
    pub sheen: f32,
}

impl Default for CmykParams {
    fn default() -> Self {
        Self {
            enabled: false,
            ucr: 0.35,
            black_start: 0.25,
            trapping: 0.88,
            ben_day: false,
            keep_black_line: true,
            plate_jitter_um: 0.0,
            sheen: 0.0,
        }
    }
}

impl CmykParams {
    pub fn is_disabled(&self) -> bool {
        !self.enabled
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RisoDrum {
    pub name: String,
    pub color: [f32; 3],
    pub angle: f32,
    pub lpi: f32,
    pub density: f32,
    pub misregistration_um: [f32; 2],
    pub grain: f32,
}

impl Default for RisoDrum {
    fn default() -> Self {
        Self {
            name: "ink".to_string(),
            color: [0.12, 0.33, 0.66],
            angle: 45.0,
            lpi: 72.0,
            density: 1.0,
            misregistration_um: [0.0, 0.0],
            grain: 0.35,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RisoParams {
    pub enabled: bool,
    pub drums: Vec<RisoDrum>,
    pub screening: String,
    pub overprint_multiply: f32,
    pub roller_marks: f32,
    pub smudge: f32,
    pub ink_grain: f32,
}

impl Default for RisoParams {
    fn default() -> Self {
        Self {
            enabled: false,
            drums: vec![
                RisoDrum {
                    name: "fluorescent-pink".to_string(),
                    color: [0.98, 0.24, 0.52],
                    angle: 15.0,
                    lpi: 70.0,
                    density: 1.0,
                    misregistration_um: [220.0, -140.0],
                    grain: 0.35,
                },
                RisoDrum {
                    name: "federal-blue".to_string(),
                    color: [0.12, 0.33, 0.66],
                    angle: 75.0,
                    lpi: 70.0,
                    density: 1.0,
                    misregistration_um: [-120.0, 110.0],
                    grain: 0.35,
                },
            ],
            screening: "grain".to_string(),
            overprint_multiply: 0.95,
            roller_marks: 0.25,
            smudge: 0.15,
            ink_grain: 0.22,
        }
    }
}

impl RisoParams {
    pub fn is_disabled(&self) -> bool {
        !self.enabled
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct XeroxParams {
    pub enabled: bool,
    pub generations: u32,
    pub contrast: f32,
    pub gamma: f32,
    pub threshold: f32,
    pub midtone_breakup: f32,
    pub speckle: f32,
    pub streaks: f32,
    pub border_shadow: f32,
    pub skew_per_gen_deg: f32,
    pub toner_color: [f32; 3],
    pub toner_mottle: f32,
}

impl Default for XeroxParams {
    fn default() -> Self {
        Self {
            enabled: false,
            generations: 3,
            contrast: 1.75,
            gamma: 1.05,
            threshold: 0.48,
            midtone_breakup: 0.45,
            speckle: 0.35,
            streaks: 0.30,
            border_shadow: 0.65,
            skew_per_gen_deg: 0.28,
            toner_color: [0.06, 0.06, 0.07],
            toner_mottle: 0.22,
        }
    }
}

impl XeroxParams {
    pub fn is_disabled(&self) -> bool {
        !self.enabled
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LetterpressParams {
    pub enabled: bool,
    pub deboss: f32,
    pub deboss_width_um: f32,
    pub light_angle_deg: f32,
    pub squash_halo: f32,
    pub woodgrain: f32,
    pub woodgrain_angle_deg: f32,
    pub plate_pressure_var: f32,
    pub ink_color: [f32; 3],
    pub accent_color: Option<[f32; 3]>,
}

impl Default for LetterpressParams {
    fn default() -> Self {
        Self {
            enabled: false,
            deboss: 0.75,
            deboss_width_um: 140.0,
            light_angle_deg: 135.0,
            squash_halo: 0.55,
            woodgrain: 0.35,
            woodgrain_angle_deg: 0.0,
            plate_pressure_var: 0.18,
            ink_color: [0.08, 0.075, 0.075],
            accent_color: Some([0.74, 0.14, 0.10]),
        }
    }
}

impl LetterpressParams {
    pub fn is_disabled(&self) -> bool {
        !self.enabled
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ScreenLayer {
    pub name: String,
    pub color: [f32; 3],
    pub opacity: f32,
    pub misregistration_um: [f32; 2],
}

impl Default for ScreenLayer {
    fn default() -> Self {
        Self {
            name: "layer".to_string(),
            color: [0.09, 0.12, 0.20],
            opacity: 0.94,
            misregistration_um: [0.0, 0.0],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ScreenprintParams {
    pub enabled: bool,
    pub layers: Vec<ScreenLayer>,
    pub mesh_lpi: f32,
    pub mesh_roughness: f32,
    pub squeegee_streak: f32,
    pub squeegee_angle_deg: f32,
    pub paper_threshold: f32,
    pub ink_thickness: f32,
}

impl Default for ScreenprintParams {
    fn default() -> Self {
        Self {
            enabled: false,
            layers: vec![
                ScreenLayer {
                    name: "navy".to_string(),
                    color: [0.09, 0.12, 0.20],
                    opacity: 0.96,
                    misregistration_um: [0.0, 0.0],
                },
                ScreenLayer {
                    name: "vermilion".to_string(),
                    color: [0.84, 0.22, 0.14],
                    opacity: 0.94,
                    misregistration_um: [180.0, -140.0],
                },
                ScreenLayer {
                    name: "cream".to_string(),
                    color: [0.95, 0.87, 0.58],
                    opacity: 0.95,
                    misregistration_um: [-140.0, 160.0],
                },
            ],
            mesh_lpi: 55.0,
            mesh_roughness: 0.40,
            squeegee_streak: 0.18,
            squeegee_angle_deg: 90.0,
            paper_threshold: 0.86,
            ink_thickness: 0.25,
        }
    }
}

impl ScreenprintParams {
    pub fn is_disabled(&self) -> bool {
        !self.enabled
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MimeographParams {
    pub enabled: bool,
    pub dye_color: [f32; 3],
    pub bleed_um: f32,
    pub spirit_fade: f32,
    pub edge_washout: f32,
    pub density: f32,
    pub fiber_wick: f32,
}

impl Default for MimeographParams {
    fn default() -> Self {
        Self {
            enabled: false,
            dye_color: [0.40, 0.16, 0.66],
            bleed_um: 125.0,
            spirit_fade: 0.32,
            edge_washout: 0.28,
            density: 0.95,
            fiber_wick: 0.35,
        }
    }
}

impl MimeographParams {
    pub fn is_disabled(&self) -> bool {
        !self.enabled
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ThermalParams {
    pub enabled: bool,
    pub dither: String,
    pub dot_px: f32,
    pub heat_banding: f32,
    pub nozzle_streaks: f32,
    pub fade: f32,
    pub ink_color: [f32; 3],
    pub contrast: f32,
}

impl Default for ThermalParams {
    fn default() -> Self {
        Self {
            enabled: false,
            dither: "atkinson".to_string(),
            dot_px: 2.0,
            heat_banding: 0.18,
            nozzle_streaks: 0.25,
            fade: 0.12,
            ink_color: [0.13, 0.13, 0.15],
            contrast: 1.15,
        }
    }
}

impl ThermalParams {
    pub fn is_disabled(&self) -> bool {
        !self.enabled
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PressParams {
    pub page: PageParams,
    pub paper: PaperParams,
    pub press: PressStageParams,
    #[serde(rename = "type")]
    pub r#type: TypeParams,
    pub photo: PhotoParams,
    pub scan: ScanParams,
    #[serde(default, skip_serializing_if = "CmykParams::is_disabled")]
    pub cmyk: CmykParams,
    #[serde(default, skip_serializing_if = "RisoParams::is_disabled")]
    pub riso: RisoParams,
    #[serde(default, skip_serializing_if = "XeroxParams::is_disabled")]
    pub xerox: XeroxParams,
    #[serde(default, skip_serializing_if = "LetterpressParams::is_disabled")]
    pub letterpress: LetterpressParams,
    #[serde(default, skip_serializing_if = "ScreenprintParams::is_disabled")]
    pub screenprint: ScreenprintParams,
    #[serde(default, skip_serializing_if = "MimeographParams::is_disabled")]
    pub mimeograph: MimeographParams,
    #[serde(default, skip_serializing_if = "ThermalParams::is_disabled")]
    pub thermal: ThermalParams,
    pub name: String,
    #[serde(deserialize_with = "de_vec_or_null")]
    pub aliases: Vec<String>,
    #[serde(deserialize_with = "de_value_or_empty_obj")]
    pub meta: serde_json::Value,
}

impl Default for PressParams {
    fn default() -> Self {
        Self {
            page: PageParams::default(),
            paper: PaperParams::default(),
            press: PressStageParams::default(),
            r#type: TypeParams::default(),
            photo: PhotoParams::default(),
            scan: ScanParams::default(),
            cmyk: CmykParams::default(),
            riso: RisoParams::default(),
            xerox: XeroxParams::default(),
            letterpress: LetterpressParams::default(),
            screenprint: ScreenprintParams::default(),
            mimeograph: MimeographParams::default(),
            thermal: ThermalParams::default(),
            name: String::new(),
            aliases: Vec::new(),
            meta: serde_json::json!({}),
        }
    }
}

impl PressParams {
    pub fn seed(&self) -> u64 {
        self.page.seed
    }

    pub fn active_process_name(&self) -> Option<&'static str> {
        if self.riso.enabled {
            Some("riso")
        } else if self.xerox.enabled {
            Some("xerox")
        } else if self.letterpress.enabled {
            Some("letterpress")
        } else if self.screenprint.enabled {
            Some("screenprint")
        } else if self.mimeograph.enabled {
            Some("mimeograph")
        } else if self.thermal.enabled {
            Some("thermal")
        } else if self.cmyk.enabled {
            Some("cmyk")
        } else {
            None
        }
    }

    pub fn disable_all_custom_processes(&mut self) {
        self.cmyk.enabled = false;
        self.riso.enabled = false;
        self.xerox.enabled = false;
        self.letterpress.enabled = false;
        self.screenprint.enabled = false;
        self.mimeograph.enabled = false;
        self.thermal.enabled = false;
    }

    pub fn has_custom_process(&self) -> bool {
        self.active_process_name().is_some()
    }

    pub fn merge_defaults(&mut self) {
        self.press.merge_defaults();
    }

    pub fn from_yaml(s: &str) -> Result<Self> {
        let mut prm: Self = serde_yaml::from_str(s).context("parsing PressParams YAML")?;
        prm.merge_defaults();
        Ok(prm)
    }

    pub fn from_json(s: &str) -> Result<Self> {
        let mut prm: Self = serde_json::from_str(s).context("parsing PressParams JSON")?;
        prm.merge_defaults();
        Ok(prm)
    }

    pub fn to_yaml(&self) -> Result<String> {
        serde_yaml::to_string(self).context("serializing PressParams to YAML")
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self).context("serializing PressParams to JSON")
    }
}

// ================================================================================================
// Preset discovery & loading
// ================================================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetInfo {
    pub name: String,
    pub aliases: Vec<String>,
    pub path: PathBuf,
    pub type_path: Option<PathBuf>,
    pub description: String,
    pub usable: bool,
    pub category: String,
}

/// Locate the `presets/` directory.
/// Checks `PAPEL_PRESETS` (then legacy `PAPER_SIM_PRESETS`), `./presets`, `../presets`,
/// `../../presets`, and ancestors of the current executable.
pub fn presets_dir() -> PathBuf {
    for key in ["PAPEL_PRESETS", "PAPER_SIM_PRESETS"] {
        if let Ok(env_dir) = std::env::var(key) {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
    }
    for rel in ["presets", "../presets", "../../presets"] {
        let p = PathBuf::from(rel);
        if p.is_dir() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1) {
            let p = anc.join("presets");
            if p.is_dir() {
                return p;
            }
        }
    }
    PathBuf::from("presets")
}

/// Locate the top-level `data/` directory (`filler/`, `font-pins.json`, `licenses/`, `result.schema.json`).
/// Checks `PAPEL_DATA` (then legacy `PAPER_SIM_DATA`), `./data`, `../data`, `../../data`,
/// `presets_dir()/../data`, ancestors of the current executable, and `<CARGO_MANIFEST_DIR>/../data`.
pub fn data_dir() -> PathBuf {
    for key in ["PAPEL_DATA", "PAPER_SIM_DATA"] {
        if let Ok(env_dir) = std::env::var(key) {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
    }
    for rel in ["data", "../data", "../../data"] {
        let p = PathBuf::from(rel);
        if p.is_dir() {
            return p;
        }
    }
    if let Some(p) = presets_dir().parent().map(|p| p.join("data")) {
        if p.is_dir() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1) {
            let p = anc.join("data");
            if p.is_dir() {
                return p;
            }
        }
    }
    let manifest_data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data");
    if manifest_data.is_dir() {
        return manifest_data;
    }
    PathBuf::from("data")
}

#[derive(Deserialize, Default)]
struct TypeYamlHeader {
    #[serde(default)]
    aliases: Vec<String>,
    #[serde(default)]
    description: String,
}

#[derive(Deserialize, Default)]
struct PresetYamlHeader {
    #[serde(default)]
    name: String,
    #[serde(default)]
    aliases: Vec<String>,
    #[serde(default)]
    meta: serde_json::Value,
}

fn scan_presets_dir(
    dir: &Path,
    default_category: &str,
    out: &mut Vec<PresetInfo>,
) -> Result<()> {
    let entries = std::fs::read_dir(dir)
        .with_context(|| format!("reading presets directory {}", dir.display()))?;

    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.ends_with(".yaml") || fname.ends_with(".type.yaml") {
            continue;
        }
        let stem = fname.trim_end_matches(".yaml");
        let txt = std::fs::read_to_string(&path)
            .with_context(|| format!("reading preset {}", path.display()))?;
        let hdr: PresetYamlHeader = serde_yaml::from_str(&txt)
            .with_context(|| format!("parsing preset header {}", path.display()))?;

        let canonical = if hdr.name.is_empty() {
            stem.to_string()
        } else {
            hdr.name
        };

        let mut alias_set: HashSet<String> = hdr.aliases.into_iter().collect();
        let mut description = hdr
            .meta
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let usable = hdr
            .meta
            .get("usable")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let category = hdr
            .meta
            .get("category")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(default_category)
            .to_string();

        let candidate_type = dir.join(format!("{stem}.type.yaml"));
        let type_path = if candidate_type.is_file() {
            if let Ok(ttxt) = std::fs::read_to_string(&candidate_type) {
                if let Ok(thdr) = serde_yaml::from_str::<TypeYamlHeader>(&ttxt) {
                    for a in thdr.aliases {
                        alias_set.insert(a);
                    }
                    if description.is_empty() && !thdr.description.is_empty() {
                        description = thdr.description;
                    }
                }
            }
            Some(candidate_type)
        } else {
            None
        };

        alias_set.remove(&canonical);
        let mut aliases: Vec<String> = alias_set.into_iter().collect();
        aliases.sort();

        out.push(PresetInfo {
            name: canonical,
            aliases,
            path,
            type_path,
            description,
            usable,
            category,
        });
    }

    Ok(())
}

fn category_sort_key(cat: &str) -> (u8, &str) {
    match cat {
        "publication" => (0, cat),
        "process" => (1, cat),
        other => (2, other),
    }
}

/// Scan `presets_dir()` and `presets_dir()/processes` for `*.yaml` (excluding `*.type.yaml`).
pub fn list_presets() -> Result<Vec<PresetInfo>> {
    let dir = presets_dir();
    let mut out = Vec::new();
    scan_presets_dir(&dir, "publication", &mut out)?;

    let processes_dir = dir.join("processes");
    if processes_dir.is_dir() {
        scan_presets_dir(&processes_dir, "process", &mut out)?;
    }

    out.sort_by(|a, b| {
        category_sort_key(&a.category)
            .cmp(&category_sort_key(&b.category))
            .then_with(|| a.name.cmp(&b.name))
    });
    Ok(out)
}

/// Load a preset by direct file path, canonical name, file stem, or alias.
pub fn load_preset(name_or_path: &str) -> Result<PressParams> {
    let direct = Path::new(name_or_path);
    if direct.is_file() {
        let txt = std::fs::read_to_string(direct)
            .with_context(|| format!("reading preset {}", direct.display()))?;
        let mut prm = PressParams::from_yaml(&txt)
            .with_context(|| format!("parsing preset {}", direct.display()))?;
        if prm.name.is_empty() {
            if let Some(stem) = direct.file_stem().and_then(|s| s.to_str()) {
                prm.name = stem.to_string();
            }
        }
        return Ok(prm);
    }

    let presets = list_presets()?;
    let target = name_or_path.trim();
    let matched = presets.iter().find(|info| {
        info.name == target
            || info.path.file_stem().and_then(|s| s.to_str()) == Some(target)
            || info.aliases.iter().any(|a| a == target)
    });

    let Some(info) = matched else {
        let names: Vec<&str> = presets.iter().map(|p| p.name.as_str()).collect();
        bail!(
            "unknown preset {:?} (available: {})",
            name_or_path,
            names.join(", ")
        );
    };

    let txt = std::fs::read_to_string(&info.path)
        .with_context(|| format!("reading preset {}", info.path.display()))?;
    let mut prm = PressParams::from_yaml(&txt)
        .with_context(|| format!("parsing preset {}", info.path.display()))?;
    if prm.name.is_empty() {
        prm.name = info.name.clone();
    }
    Ok(prm)
}

/// Resolve a texture bank path: checks exact path, `presets_dir()/banks/<name>.npz`,
/// and `presets_dir()/<name_or_path>`.
pub fn resolve_bank_path(name_or_path: &str) -> Option<PathBuf> {
    let p = PathBuf::from(name_or_path);
    if p.is_file() {
        return Some(p);
    }
    let dir = presets_dir();
    let in_banks = dir.join("banks").join(format!("{name_or_path}.npz"));
    if in_banks.is_file() {
        return Some(in_banks);
    }
    let in_presets = dir.join(name_or_path);
    if in_presets.is_file() {
        return Some(in_presets);
    }
    None
}

/// Resolve `prm.meta["refstats"]` paths relative to `presets_dir()`.
pub fn refstats_paths(prm: &PressParams) -> Vec<PathBuf> {
    let Some(arr) = prm.meta.get("refstats").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let dir = presets_dir();
    arr.iter()
        .filter_map(|v| v.as_str())
        .map(|s| {
            let p = Path::new(s);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                dir.join(p)
            }
        })
        .collect()
}

// ================================================================================================
// Aliases, --set overrides, and sweep axis parsing
// ================================================================================================

/// Map friendly CLI parameter aliases to canonical dotted paths.
pub fn resolve_alias(key: &str) -> String {
    let k = key.trim();
    match k {
        "halftone.lpi" | "lpi" => "press.lpi",
        "halftone.angle" => "press.angles.K",
        "halftone.dot_shape" => "press.dot_shape",
        "halftone.screening" => "press.screening",
        "dot_gain" | "halftone.dot_gain" => "press.dot_gain",
        "ink.density" => "press.ink_density.K",
        "ink.spread" => "press.ink_spread_um",
        "ink.black" => "press.ink_colors.K",
        "type.ink_bleed" => "type.bleed_um",
        "type.roughness" => "type.edge_roughness_um",
        "paper.tint" | "paper.colour" => "paper.color",
        "paper.age" => "paper.yellowing",
        "show_through" => "paper.show_through",
        "misregistration" => "press.misregistration_um",
        "scan.blur" => "scan.blur_um",
        "scan.jpeg" => "scan.jpeg_quality",
        "scan.skew" => "scan.skew_deg",
        "seed" => "page.seed",
        "dpi" => "page.dpi",
        other => other,
    }
    .to_string()
}

fn parse_f32(key: &str, raw: &str) -> Result<f32> {
    let v: f32 = raw
        .trim()
        .parse()
        .map_err(|_| anyhow!("{key}: expected a number, got {raw:?}"))?;
    if !v.is_finite() {
        bail!("{key}: number must be finite, got {raw:?}");
    }
    Ok(v)
}

fn parse_i32(key: &str, raw: &str) -> Result<i32> {
    let s = raw.trim();
    if let Ok(v) = s.parse::<i32>() {
        return Ok(v);
    }
    let f = parse_f32(key, s)?;
    Ok(f.round() as i32)
}

fn parse_u32(key: &str, raw: &str) -> Result<u32> {
    let s = raw.trim();
    if let Ok(v) = s.parse::<u32>() {
        return Ok(v);
    }
    let f = parse_f32(key, s)?;
    if f < 0.0 || f > u32::MAX as f32 {
        bail!("{key}: expected a non-negative integer, got {raw:?}");
    }
    Ok(f.round() as u32)
}

fn parse_u64(key: &str, raw: &str) -> Result<u64> {
    let s = raw.trim();
    if let Ok(v) = s.parse::<u64>() {
        return Ok(v);
    }
    let f = parse_f32(key, s)?;
    if f < 0.0 {
        bail!("{key}: expected a non-negative integer, got {raw:?}");
    }
    Ok(f.round() as u64)
}

fn parse_index(key: &str, raw: &str, len: usize, kind: &str) -> Result<usize> {
    let idx: usize = raw
        .parse()
        .map_err(|_| anyhow!("{key}: expected non-negative {kind} index, got {raw:?}"))?;
    if idx >= len {
        bail!("{key}: {kind} index {idx} out of range (have {len})");
    }
    Ok(idx)
}

fn parse_vec2_comp(key: &str, comp: &str) -> Result<usize> {
    match comp {
        "0" | "dx" => Ok(0),
        "1" | "dy" => Ok(1),
        _ => bail!("{key}: expected component 0, 1, dx, or dy"),
    }
}

fn parse_bool(key: &str, raw: &str) -> Result<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        _ => bail!("{key}: expected true or false, got {raw:?}"),
    }
}

fn parse_opt_string(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("null") || s == "~"
    {
        None
    } else {
        Some(s.trim_matches(|c| c == '"' || c == '\'').to_string())
    }
}

fn parse_choice(key: &str, raw: &str, choices: &[&str]) -> Result<String> {
    let s = raw.trim().trim_matches(|c| c == '"' || c == '\'');
    if choices.contains(&s) {
        Ok(s.to_string())
    } else {
        bail!("{key}: {s:?} is not one of {}", choices.join(", "))
    }
}

fn parse_color_from_value(key: &str, v: &serde_json::Value) -> Result<[f32; 3]> {
    if let Some(s) = v.as_str() {
        return parse_color(key, s);
    }
    if let Some(arr) = v.as_array() {
        if arr.len() != 3 {
            bail!("{key}: expected 3 colour components, got {}", arr.len());
        }
        let mut rgb = [0.0f32; 3];
        for (i, elem) in arr.iter().enumerate() {
            let x = elem
                .as_f64()
                .ok_or_else(|| anyhow!("{key}[{i}]: expected a number"))? as f32;
            if !(0.0..=255.0).contains(&x) || !x.is_finite() {
                bail!("{key}: colour component {x} must be in 0..1 or 0..255");
            }
            rgb[i] = x;
        }
        if rgb[0].max(rgb[1]).max(rgb[2]) > 1.0 {
            rgb = [rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0];
        }
        return Ok(rgb);
    }
    bail!("{key}: expected [r, g, b] or '#rrggbb'")
}

fn parse_color(key: &str, raw: &str) -> Result<[f32; 3]> {
    let s = raw.trim().trim_matches(|c| c == '"' || c == '\'');
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16)
                .map_err(|_| anyhow!("{key}: invalid hex colour {raw:?}"))?;
            let g = u8::from_str_radix(&hex[2..4], 16)
                .map_err(|_| anyhow!("{key}: invalid hex colour {raw:?}"))?;
            let b = u8::from_str_radix(&hex[4..6], 16)
                .map_err(|_| anyhow!("{key}: invalid hex colour {raw:?}"))?;
            return Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
        }
        bail!("{key}: expected #rrggbb hex colour, got {raw:?}");
    }
    if let Ok(val) = serde_yaml::from_str::<serde_json::Value>(s) {
        if val.is_array() {
            return parse_color_from_value(key, &val);
        }
    }
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() == 3 {
        let mut rgb = [0.0f32; 3];
        for (i, part) in parts.iter().enumerate() {
            let x = parse_f32(key, part)?;
            if !(0.0..=255.0).contains(&x) {
                bail!("{key}: colour component {x} must be in 0..1 or 0..255");
            }
            rgb[i] = x;
        }
        if rgb[0].max(rgb[1]).max(rgb[2]) > 1.0 {
            rgb = [rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0];
        }
        return Ok(rgb);
    }
    bail!("{key}: expected a colour as [r, g, b] or '#rrggbb', got {raw:?}")
}

fn parse_vec2_from_value(key: &str, v: &serde_json::Value) -> Result<[f32; 2]> {
    let Some(arr) = v.as_array() else {
        bail!("{key}: expected [dx, dy]");
    };
    if arr.len() != 2 {
        bail!("{key}: expected [dx, dy], got {} elements", arr.len());
    }
    let dx = arr[0]
        .as_f64()
        .ok_or_else(|| anyhow!("{key}[0]: expected a number"))? as f32;
    let dy = arr[1]
        .as_f64()
        .ok_or_else(|| anyhow!("{key}[1]: expected a number"))? as f32;
    Ok([dx, dy])
}

fn parse_vec2(key: &str, raw: &str) -> Result<[f32; 2]> {
    let s = raw.trim();
    if let Ok(val) = serde_yaml::from_str::<serde_json::Value>(s) {
        if val.is_array() {
            return parse_vec2_from_value(key, &val);
        }
    }
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() == 2 {
        return Ok([parse_f32(key, parts[0])?, parse_f32(key, parts[1])?]);
    }
    bail!("{key}: expected [dx, dy], got {raw:?}")
}

fn parse_float_list(key: &str, raw: &str) -> Result<Vec<f32>> {
    let s = raw.trim();
    if s.is_empty() || s == "[]" || s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("null")
    {
        return Ok(Vec::new());
    }
    if let Ok(val) = serde_yaml::from_str::<serde_json::Value>(s) {
        if let Some(arr) = val.as_array() {
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let x = item
                    .as_f64()
                    .ok_or_else(|| anyhow!("{key}[{i}]: expected a number"))?
                    as f32;
                out.push(x);
            }
            return Ok(out);
        }
    }
    s.split(',')
        .map(|part| parse_f32(key, part))
        .collect::<Result<Vec<f32>>>()
}

fn parse_vec3(key: &str, raw: &str) -> Result<[f32; 3]> {
    let v = parse_float_list(key, raw)?;
    if v.len() != 3 {
        bail!("{key}: expected 3 numbers, got {}", v.len());
    }
    Ok([v[0], v[1], v[2]])
}

fn validate_ink(key: &str, ink: &str) -> Result<()> {
    if !INKS.contains(&ink) {
        bail!(
            "{key}: unknown ink {ink:?}; valid inks are {}",
            INKS.join(", ")
        );
    }
    Ok(())
}

/// Apply a typed `--set key=value` override to `PressParams`.
pub fn apply_set(prm: &mut PressParams, key: &str, raw: &str) -> Result<()> {
    let path = resolve_alias(key);
    let parts: Vec<&str> = path.split('.').collect();

    match parts.as_slice() {
        // ---- page ----
        ["page", "width_in"] => prm.page.width_in = parse_f32(&path, raw)?,
        ["page", "height_in"] => prm.page.height_in = parse_f32(&path, raw)?,
        ["page", "dpi"] => prm.page.dpi = parse_f32(&path, raw)?,
        ["page", "seed"] => prm.page.seed = parse_u64(&path, raw)?,

        // ---- paper ----
        ["paper", "color"] => prm.paper.color = parse_color(&path, raw)?,
        ["paper", "yellowing"] => prm.paper.yellowing = parse_f32(&path, raw)?,
        ["paper", "edge_yellowing"] => prm.paper.edge_yellowing = parse_f32(&path, raw)?,
        ["paper", "edge_yellowing_mm"] => prm.paper.edge_yellowing_mm = parse_f32(&path, raw)?,
        ["paper", "mottle"] => prm.paper.mottle = parse_f32(&path, raw)?,
        ["paper", "mottle_mm"] => prm.paper.mottle_mm = parse_f32(&path, raw)?,
        ["paper", "grain"] => prm.paper.grain = parse_f32(&path, raw)?,
        ["paper", "grain_mm"] => prm.paper.grain_mm = parse_f32(&path, raw)?,
        ["paper", "fibres"] => prm.paper.fibres = parse_f32(&path, raw)?,
        ["paper", "fibre_length_mm"] => prm.paper.fibre_length_mm = parse_f32(&path, raw)?,
        ["paper", "fibre_contrast"] => prm.paper.fibre_contrast = parse_f32(&path, raw)?,
        ["paper", "foxing"] => prm.paper.foxing = parse_f32(&path, raw)?,
        ["paper", "foxing_mm"] => prm.paper.foxing_mm = parse_f32(&path, raw)?,
        ["paper", "speck_page_spread"] => prm.paper.speck_page_spread = parse_f32(&path, raw)?,
        ["paper", "specks"] => prm.paper.specks = parse_f32(&path, raw)?,
        ["paper", "speck_mm"] => prm.paper.speck_mm = parse_f32(&path, raw)?,
        ["paper", "speck_contrast"] => prm.paper.speck_contrast = parse_f32(&path, raw)?,
        ["paper", "flecks"] => prm.paper.flecks = parse_f32(&path, raw)?,
        ["paper", "fleck_contrast"] => prm.paper.fleck_contrast = parse_f32(&path, raw)?,
        ["paper", "shives"] => prm.paper.shives = parse_f32(&path, raw)?,
        ["paper", "shive_mm"] => prm.paper.shive_mm = parse_f32(&path, raw)?,
        ["paper", "speck_clustering"] => prm.paper.speck_clustering = parse_f32(&path, raw)?,
        ["paper", "hairs"] => prm.paper.hairs = parse_f32(&path, raw)?,
        ["paper", "setoff"] => prm.paper.setoff = parse_f32(&path, raw)?,
        ["paper", "show_through"] => prm.paper.show_through = parse_f32(&path, raw)?,
        ["paper", "show_through_mm"] => prm.paper.show_through_mm = parse_f32(&path, raw)?,
        ["paper", "edge_wear"] => prm.paper.edge_wear = parse_f32(&path, raw)?,
        ["paper", "creases"] => prm.paper.creases = parse_i32(&path, raw)?,
        ["paper", "crease_strength"] => prm.paper.crease_strength = parse_f32(&path, raw)?,
        ["paper", "octave_mm"] => prm.paper.octave_mm = parse_float_list(&path, raw)?,
        ["paper", "octave_amp"] => prm.paper.octave_amp = parse_float_list(&path, raw)?,
        ["paper", "stock_colors"] => prm.paper.stock_colors = parse_float_list(&path, raw)?,
        ["paper", "stock_spread"] => prm.paper.stock_spread = parse_f32(&path, raw)?,
        ["paper", "fine_texture"] => prm.paper.fine_texture = parse_f32(&path, raw)?,
        ["paper", "tint_gradient"] => prm.paper.tint_gradient = parse_f32(&path, raw)?,
        ["paper", "toning"] => prm.paper.toning = parse_f32(&path, raw)?,
        ["paper", "age_variation"] => prm.paper.age_variation = parse_f32(&path, raw)?,
        ["paper", "texture_bank"] => prm.paper.texture_bank = parse_opt_string(raw),
        ["paper", "texture_bank_mix"] => prm.paper.texture_bank_mix = parse_f32(&path, raw)?,

        // ---- press ----
        ["press", "process"] => {
            prm.press.process = parse_choice(&path, raw, &["bw", "spot", "process"])?;
        }
        ["press", "screening"] => {
            prm.press.screening = parse_choice(&path, raw, &["am", "fm"])?;
        }
        ["press", "lpi"] => prm.press.lpi = parse_f32(&path, raw)?,
        ["press", "angles"] => {
            if let Ok(v) = parse_f32(&path, raw) {
                for ink in INKS {
                    prm.press.angles.insert(ink.to_string(), v);
                }
            } else {
                let map: HashMap<String, f32> = serde_yaml::from_str(raw)
                    .map_err(|_| anyhow!("{path}: expected a number or ink map, got {raw:?}"))?;
                for (ink, v) in map {
                    validate_ink(&path, &ink)?;
                    prm.press.angles.insert(ink, v);
                }
            }
        }
        ["press", "angles", ink] => {
            validate_ink(&path, ink)?;
            prm.press
                .angles
                .insert((*ink).to_string(), parse_f32(&path, raw)?);
        }
        ["press", "dot_shape"] => {
            prm.press.dot_shape =
                parse_choice(&path, raw, &["round", "elliptical", "square", "line"])?;
        }
        ["press", "fm_dot_um"] => prm.press.fm_dot_um = parse_f32(&path, raw)?,
        ["press", "dot_gain"] => prm.press.dot_gain = parse_f32(&path, raw)?,
        ["press", "dot_roughness_um"] => prm.press.dot_roughness_um = parse_f32(&path, raw)?,
        ["press", "dot_blur_um"] => prm.press.dot_blur_um = parse_f32(&path, raw)?,
        ["press", "min_dot"] => prm.press.min_dot = parse_f32(&path, raw)?,
        ["press", "shadow_plug"] => prm.press.shadow_plug = parse_f32(&path, raw)?,
        ["press", "picture_gain_variation"] => {
            prm.press.picture_gain_variation = parse_f32(&path, raw)?;
        }
        ["press", "scan_alias"] => prm.press.scan_alias = parse_f32(&path, raw)?,
        ["press", "grid_drift"] => prm.press.grid_drift = parse_f32(&path, raw)?,
        ["press", "dot_noise"] => prm.press.dot_noise = parse_f32(&path, raw)?,
        ["press", "gain_compensation"] => prm.press.gain_compensation = parse_f32(&path, raw)?,
        ["press", "ink_spread_um"] => prm.press.ink_spread_um = parse_f32(&path, raw)?,
        ["press", "ink_colors"] => {
            let val: serde_json::Value = serde_yaml::from_str(raw)
                .map_err(|_| anyhow!("{path}: expected ink color map, got {raw:?}"))?;
            let Some(obj) = val.as_object() else {
                bail!("{path}: expected a mapping like {{\"K\": [0.1, 0.1, 0.1]}}");
            };
            for (ink, cval) in obj {
                validate_ink(&path, ink)?;
                let rgb = parse_color_from_value(&format!("{path}.{ink}"), cval)?;
                prm.press.ink_colors.insert(ink.clone(), rgb);
            }
        }
        ["press", "ink_colors", ink] => {
            validate_ink(&path, ink)?;
            prm.press
                .ink_colors
                .insert((*ink).to_string(), parse_color(&path, raw)?);
        }
        ["press", "ink_density"] => {
            if let Ok(v) = parse_f32(&path, raw) {
                for ink in INKS {
                    prm.press.ink_density.insert(ink.to_string(), v);
                }
            } else {
                let map: HashMap<String, f32> = serde_yaml::from_str(raw)
                    .map_err(|_| anyhow!("{path}: expected a number or ink map, got {raw:?}"))?;
                for (ink, v) in map {
                    validate_ink(&path, &ink)?;
                    prm.press.ink_density.insert(ink, v);
                }
            }
        }
        ["press", "ink_density", ink] => {
            validate_ink(&path, ink)?;
            prm.press
                .ink_density
                .insert((*ink).to_string(), parse_f32(&path, raw)?);
        }
        ["press", "density_variation"] => prm.press.density_variation = parse_f32(&path, raw)?,
        ["press", "ink_grain"] => prm.press.ink_grain = parse_f32(&path, raw)?,
        ["press", "density_variation_mm"] => {
            prm.press.density_variation_mm = parse_f32(&path, raw)?;
        }
        ["press", "starvation"] => prm.press.starvation = parse_f32(&path, raw)?,
        ["press", "starvation_dir"] => {
            prm.press.starvation_dir = parse_choice(&path, raw, &["x", "y"])?;
        }
        ["press", "misregistration_um"] => {
            let val: serde_json::Value = serde_yaml::from_str(raw)
                .map_err(|_| anyhow!("{path}: expected ink offset map, got {raw:?}"))?;
            let Some(obj) = val.as_object() else {
                bail!("{path}: expected a mapping like {{\"C\": [40, -20]}}");
            };
            for (ink, v) in obj {
                validate_ink(&path, ink)?;
                let xy = parse_vec2_from_value(&format!("{path}.{ink}"), v)?;
                prm.press.misregistration_um.insert(ink.clone(), xy);
            }
        }
        ["press", "misregistration_um", ink] => {
            validate_ink(&path, ink)?;
            prm.press
                .misregistration_um
                .insert((*ink).to_string(), parse_vec2(&path, raw)?);
        }
        ["press", "misregistration_um", ink, comp] => {
            validate_ink(&path, ink)?;
            let idx = match *comp {
                "0" | "dx" => 0,
                "1" | "dy" => 1,
                _ => bail!("{path}: expected component 0, 1, dx, or dy"),
            };
            let entry = prm
                .press
                .misregistration_um
                .entry((*ink).to_string())
                .or_insert([0.0, 0.0]);
            entry[idx] = parse_f32(&path, raw)?;
        }
        ["press", "slur_um"] => prm.press.slur_um = parse_f32(&path, raw)?,
        ["press", "slur_angle_deg"] => prm.press.slur_angle_deg = parse_f32(&path, raw)?,

        // ---- type ----
        ["type", "edge_roughness_um"] => prm.r#type.edge_roughness_um = parse_f32(&path, raw)?,
        ["type", "bleed_um"] => prm.r#type.bleed_um = parse_f32(&path, raw)?,
        ["type", "inking_variation"] => prm.r#type.inking_variation = parse_f32(&path, raw)?,
        ["type", "squash_halo"] => prm.r#type.squash_halo = parse_f32(&path, raw)?,
        ["type", "baseline_wobble_um"] => prm.r#type.baseline_wobble_um = parse_f32(&path, raw)?,
        ["type", "film_density"] => prm.r#type.film_density = parse_f32(&path, raw)?,
        ["type", "solid_density"] => prm.r#type.solid_density = parse_f32(&path, raw)?,
        ["type", "weight_um"] => prm.r#type.weight_um = parse_f32(&path, raw)?,
        ["type", "impression_um"] => prm.r#type.impression_um = parse_f32(&path, raw)?,
        ["type", "impression_ink"] => prm.r#type.impression_ink = parse_f32(&path, raw)?,
        ["type", "breaks"] => prm.r#type.breaks = parse_f32(&path, raw)?,
        ["type", "fill_in"] => prm.r#type.fill_in = parse_f32(&path, raw)?,
        ["type", "ghost"] => prm.r#type.ghost = parse_f32(&path, raw)?,
        ["type", "ghost_mm"] => prm.r#type.ghost_mm = parse_f32(&path, raw)?,
        ["type", "fill_by_area"] => prm.r#type.fill_by_area = parse_bool(&path, raw)?,
        ["type", "area_ink"] => prm.r#type.area_ink = parse_f32(&path, raw)?,
        ["type", "letter_ink"] => prm.r#type.letter_ink = parse_f32(&path, raw)?,
        ["type", "damage_in_ink"] => prm.r#type.damage_in_ink = parse_bool(&path, raw)?,
        ["type", "bold_smooth"] => prm.r#type.bold_smooth = parse_f32(&path, raw)?,
        ["type", "dot_variation"] => prm.r#type.dot_variation = parse_f32(&path, raw)?,
        ["type", "pinhole_clustering"] => prm.r#type.pinhole_clustering = parse_f32(&path, raw)?,
        ["type", "riding"] => prm.r#type.riding = parse_f32(&path, raw)?,
        ["type", "edge_variation"] => prm.r#type.edge_variation = parse_f32(&path, raw)?,
        ["type", "damage"] => prm.r#type.damage = parse_f32(&path, raw)?,
        ["type", "wander_um"] => prm.r#type.wander_um = parse_f32(&path, raw)?,
        ["type", "solid_mottle"] => prm.r#type.solid_mottle = parse_f32(&path, raw)?,
        ["type", "pinholes"] => prm.r#type.pinholes = parse_f32(&path, raw)?,
        ["type", "tint_offset_um"] => prm.r#type.tint_offset_um = parse_f32(&path, raw)?,
        ["type", "tint_unevenness"] => prm.r#type.tint_unevenness = parse_f32(&path, raw)?,

        // ---- photo ----
        ["photo", "grain"] => prm.photo.grain = parse_f32(&path, raw)?,
        ["photo", "grain_um"] => prm.photo.grain_um = parse_f32(&path, raw)?,
        ["photo", "contrast"] => prm.photo.contrast = parse_f32(&path, raw)?,
        ["photo", "gamma"] => prm.photo.gamma = parse_f32(&path, raw)?,
        ["photo", "highlight_rolloff"] => prm.photo.highlight_rolloff = parse_f32(&path, raw)?,
        ["photo", "black_floor"] => prm.photo.black_floor = parse_f32(&path, raw)?,
        ["photo", "softness_mm"] => prm.photo.softness_mm = parse_f32(&path, raw)?,
        ["photo", "vignette"] => prm.photo.vignette = parse_f32(&path, raw)?,
        ["photo", "sepia"] => prm.photo.sepia = parse_f32(&path, raw)?,
        ["photo", "border_rough_um"] => prm.photo.border_rough_um = parse_f32(&path, raw)?,

        // ---- scan ----
        ["scan", "noise"] => prm.scan.noise = parse_f32(&path, raw)?,
        ["scan", "noise_px"] => prm.scan.noise_px = parse_f32(&path, raw)?,
        ["scan", "chroma_noise"] => prm.scan.chroma_noise = parse_f32(&path, raw)?,
        ["scan", "blur_um"] => prm.scan.blur_um = parse_f32(&path, raw)?,
        ["scan", "skew_deg"] => prm.scan.skew_deg = parse_f32(&path, raw)?,
        ["scan", "lighting_falloff"] => prm.scan.lighting_falloff = parse_f32(&path, raw)?,
        ["scan", "lighting_angle_deg"] => prm.scan.lighting_angle_deg = parse_f32(&path, raw)?,
        ["scan", "gutter"] => {
            prm.scan.gutter = parse_choice(&path, raw, &["none", "left", "right"])?;
        }
        ["scan", "gutter_depth"] => prm.scan.gutter_depth = parse_f32(&path, raw)?,
        ["scan", "gutter_mm"] => prm.scan.gutter_mm = parse_f32(&path, raw)?,
        ["scan", "curl_mm"] => prm.scan.curl_mm = parse_f32(&path, raw)?,
        ["scan", "black_level"] => prm.scan.black_level = parse_f32(&path, raw)?,
        ["scan", "white_level"] => prm.scan.white_level = parse_f32(&path, raw)?,
        ["scan", "light_blotch"] => prm.scan.light_blotch = parse_f32(&path, raw)?,
        ["scan", "banding"] => prm.scan.banding = parse_f32(&path, raw)?,
        ["scan", "sharpen"] => prm.scan.sharpen = parse_f32(&path, raw)?,
        ["scan", "sharpen_um"] => prm.scan.sharpen_um = parse_f32(&path, raw)?,
        ["scan", "sharpen_share"] => prm.scan.sharpen_share = parse_f32(&path, raw)?,
        ["scan", "blur_jitter"] => prm.scan.blur_jitter = parse_f32(&path, raw)?,
        ["scan", "lighting_jitter"] => prm.scan.lighting_jitter = parse_f32(&path, raw)?,
        ["scan", "focus_variation"] => prm.scan.focus_variation = parse_f32(&path, raw)?,
        ["scan", "edge_shade"] => prm.scan.edge_shade = parse_f32(&path, raw)?,
        ["scan", "edge_shade_mm"] => prm.scan.edge_shade_mm = parse_f32(&path, raw)?,
        ["scan", "exposure_jitter"] => prm.scan.exposure_jitter = parse_f32(&path, raw)?,
        ["scan", "wb_warm"] => prm.scan.wb_warm = parse_f32(&path, raw)?,
        ["scan", "wb_jitter"] => prm.scan.wb_jitter = parse_f32(&path, raw)?,
        ["scan", "jpeg_choices"] => prm.scan.jpeg_choices = parse_float_list(&path, raw)?,
        ["scan", "white_balance"] => prm.scan.white_balance = parse_vec3(&path, raw)?,
        ["scan", "jpeg_quality"] => prm.scan.jpeg_quality = parse_i32(&path, raw)?,
        ["scan", "grey"] => prm.scan.grey = parse_bool(&path, raw)?,

        // ---- cmyk ----
        ["cmyk", "enabled"] => {
            let en = parse_bool(&path, raw)?;
            if en {
                prm.disable_all_custom_processes();
            }
            prm.cmyk.enabled = en;
        }
        ["cmyk", "ucr"] => {
            prm.cmyk.ucr = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.cmyk.enabled = true;
        }
        ["cmyk", "black_start"] => {
            prm.cmyk.black_start = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.cmyk.enabled = true;
        }
        ["cmyk", "trapping"] => {
            prm.cmyk.trapping = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.cmyk.enabled = true;
        }
        ["cmyk", "ben_day"] => {
            prm.cmyk.ben_day = parse_bool(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.cmyk.enabled = true;
        }
        ["cmyk", "keep_black_line"] => {
            prm.cmyk.keep_black_line = parse_bool(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.cmyk.enabled = true;
        }
        ["cmyk", "plate_jitter_um"] => {
            prm.cmyk.plate_jitter_um = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.cmyk.enabled = true;
        }
        ["cmyk", "sheen"] => {
            prm.cmyk.sheen = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.cmyk.enabled = true;
        }

        // ---- riso ----
        ["riso", "enabled"] => {
            let en = parse_bool(&path, raw)?;
            if en {
                prm.disable_all_custom_processes();
            }
            prm.riso.enabled = en;
        }
        ["riso", "screening"] => {
            prm.riso.screening = parse_choice(&path, raw, &["grain", "am", "fm"])?;
            prm.disable_all_custom_processes();
            prm.riso.enabled = true;
        }
        ["riso", "overprint_multiply"] => {
            prm.riso.overprint_multiply = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.riso.enabled = true;
        }
        ["riso", "roller_marks"] => {
            prm.riso.roller_marks = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.riso.enabled = true;
        }
        ["riso", "smudge"] => {
            prm.riso.smudge = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.riso.enabled = true;
        }
        ["riso", "ink_grain"] => {
            prm.riso.ink_grain = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.riso.enabled = true;
        }
        ["riso", "drums"] => {
            prm.riso.drums = serde_yaml::from_str(raw)
                .map_err(|_| anyhow!("{path}: expected list of RisoDrum objects, got {raw:?}"))?;
            prm.disable_all_custom_processes();
            prm.riso.enabled = true;
        }
        ["riso", "drums", idx_str, field] => {
            let idx = parse_index(&path, idx_str, prm.riso.drums.len(), "drum")?;
            match *field {
                "name" => {
                    prm.riso.drums[idx].name =
                        raw.trim().trim_matches(|c| c == '"' || c == '\'').to_string();
                }
                "color" => prm.riso.drums[idx].color = parse_color(&path, raw)?,
                "angle" => prm.riso.drums[idx].angle = parse_f32(&path, raw)?,
                "lpi" => prm.riso.drums[idx].lpi = parse_f32(&path, raw)?,
                "density" => prm.riso.drums[idx].density = parse_f32(&path, raw)?,
                "misregistration_um" => {
                    prm.riso.drums[idx].misregistration_um = parse_vec2(&path, raw)?;
                }
                "grain" => prm.riso.drums[idx].grain = parse_f32(&path, raw)?,
                _ => bail!("unknown parameter {key:?} (resolved: {path:?})"),
            }
            prm.disable_all_custom_processes();
            prm.riso.enabled = true;
        }
        ["riso", "drums", idx_str, "misregistration_um", comp] => {
            let idx = parse_index(&path, idx_str, prm.riso.drums.len(), "drum")?;
            let cidx = parse_vec2_comp(&path, comp)?;
            prm.riso.drums[idx].misregistration_um[cidx] = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.riso.enabled = true;
        }

        // ---- xerox ----
        ["xerox", "enabled"] => {
            let en = parse_bool(&path, raw)?;
            if en {
                prm.disable_all_custom_processes();
            }
            prm.xerox.enabled = en;
        }
        ["xerox", "generations"] => {
            let g = parse_u32(&path, raw)?;
            if !(1..=6).contains(&g) {
                bail!("{path}: generations must be in 1..=6, got {g}");
            }
            prm.xerox.generations = g;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "contrast"] => {
            prm.xerox.contrast = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "gamma"] => {
            prm.xerox.gamma = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "threshold"] => {
            prm.xerox.threshold = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "midtone_breakup"] => {
            prm.xerox.midtone_breakup = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "speckle"] => {
            prm.xerox.speckle = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "streaks"] => {
            prm.xerox.streaks = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "border_shadow"] => {
            prm.xerox.border_shadow = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "skew_per_gen_deg"] => {
            prm.xerox.skew_per_gen_deg = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "toner_color"] => {
            prm.xerox.toner_color = parse_color(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }
        ["xerox", "toner_mottle"] => {
            prm.xerox.toner_mottle = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.xerox.enabled = true;
        }

        // ---- letterpress ----
        ["letterpress", "enabled"] => {
            let en = parse_bool(&path, raw)?;
            if en {
                prm.disable_all_custom_processes();
            }
            prm.letterpress.enabled = en;
        }
        ["letterpress", "deboss"] => {
            prm.letterpress.deboss = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }
        ["letterpress", "deboss_width_um"] => {
            prm.letterpress.deboss_width_um = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }
        ["letterpress", "light_angle_deg"] => {
            prm.letterpress.light_angle_deg = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }
        ["letterpress", "squash_halo"] => {
            prm.letterpress.squash_halo = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }
        ["letterpress", "woodgrain"] => {
            prm.letterpress.woodgrain = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }
        ["letterpress", "woodgrain_angle_deg"] => {
            prm.letterpress.woodgrain_angle_deg = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }
        ["letterpress", "plate_pressure_var"] => {
            prm.letterpress.plate_pressure_var = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }
        ["letterpress", "ink_color"] => {
            prm.letterpress.ink_color = parse_color(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }
        ["letterpress", "accent_color"] => {
            prm.letterpress.accent_color = if parse_opt_string(raw).is_none() {
                None
            } else {
                Some(parse_color(&path, raw)?)
            };
            prm.disable_all_custom_processes();
            prm.letterpress.enabled = true;
        }

        // ---- screenprint ----
        ["screenprint", "enabled"] => {
            let en = parse_bool(&path, raw)?;
            if en {
                prm.disable_all_custom_processes();
            }
            prm.screenprint.enabled = en;
        }
        ["screenprint", "mesh_lpi"] => {
            prm.screenprint.mesh_lpi = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }
        ["screenprint", "mesh_roughness"] => {
            prm.screenprint.mesh_roughness = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }
        ["screenprint", "squeegee_streak"] => {
            prm.screenprint.squeegee_streak = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }
        ["screenprint", "squeegee_angle_deg"] => {
            prm.screenprint.squeegee_angle_deg = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }
        ["screenprint", "paper_threshold"] => {
            prm.screenprint.paper_threshold = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }
        ["screenprint", "ink_thickness"] => {
            prm.screenprint.ink_thickness = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }
        ["screenprint", "layers"] => {
            prm.screenprint.layers = serde_yaml::from_str(raw)
                .map_err(|_| anyhow!("{path}: expected list of ScreenLayer objects, got {raw:?}"))?;
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }
        ["screenprint", "layers", idx_str, field] => {
            let idx = parse_index(&path, idx_str, prm.screenprint.layers.len(), "layer")?;
            match *field {
                "name" => {
                    prm.screenprint.layers[idx].name =
                        raw.trim().trim_matches(|c| c == '"' || c == '\'').to_string();
                }
                "color" => prm.screenprint.layers[idx].color = parse_color(&path, raw)?,
                "opacity" => prm.screenprint.layers[idx].opacity = parse_f32(&path, raw)?,
                "misregistration_um" => {
                    prm.screenprint.layers[idx].misregistration_um = parse_vec2(&path, raw)?;
                }
                _ => bail!("unknown parameter {key:?} (resolved: {path:?})"),
            }
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }
        ["screenprint", "layers", idx_str, "misregistration_um", comp] => {
            let idx = parse_index(&path, idx_str, prm.screenprint.layers.len(), "layer")?;
            let cidx = parse_vec2_comp(&path, comp)?;
            prm.screenprint.layers[idx].misregistration_um[cidx] = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.screenprint.enabled = true;
        }

        // ---- mimeograph ----
        ["mimeograph", "enabled"] => {
            let en = parse_bool(&path, raw)?;
            if en {
                prm.disable_all_custom_processes();
            }
            prm.mimeograph.enabled = en;
        }
        ["mimeograph", "dye_color"] => {
            prm.mimeograph.dye_color = parse_color(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.mimeograph.enabled = true;
        }
        ["mimeograph", "bleed_um"] => {
            prm.mimeograph.bleed_um = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.mimeograph.enabled = true;
        }
        ["mimeograph", "spirit_fade"] => {
            prm.mimeograph.spirit_fade = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.mimeograph.enabled = true;
        }
        ["mimeograph", "edge_washout"] => {
            prm.mimeograph.edge_washout = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.mimeograph.enabled = true;
        }
        ["mimeograph", "density"] => {
            prm.mimeograph.density = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.mimeograph.enabled = true;
        }
        ["mimeograph", "fiber_wick"] => {
            prm.mimeograph.fiber_wick = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.mimeograph.enabled = true;
        }

        // ---- thermal ----
        ["thermal", "enabled"] => {
            let en = parse_bool(&path, raw)?;
            if en {
                prm.disable_all_custom_processes();
            }
            prm.thermal.enabled = en;
        }
        ["thermal", "dither"] => {
            prm.thermal.dither =
                parse_choice(&path, raw, &["atkinson", "floyd-steinberg", "bayer"])?;
            prm.disable_all_custom_processes();
            prm.thermal.enabled = true;
        }
        ["thermal", "dot_px"] => {
            prm.thermal.dot_px = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.thermal.enabled = true;
        }
        ["thermal", "heat_banding"] => {
            prm.thermal.heat_banding = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.thermal.enabled = true;
        }
        ["thermal", "nozzle_streaks"] => {
            prm.thermal.nozzle_streaks = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.thermal.enabled = true;
        }
        ["thermal", "fade"] => {
            prm.thermal.fade = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.thermal.enabled = true;
        }
        ["thermal", "ink_color"] => {
            prm.thermal.ink_color = parse_color(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.thermal.enabled = true;
        }
        ["thermal", "contrast"] => {
            prm.thermal.contrast = parse_f32(&path, raw)?;
            prm.disable_all_custom_processes();
            prm.thermal.enabled = true;
        }

        _ => bail!("unknown parameter {key:?} (resolved: {path:?})"),
    }

    Ok(())
}

/// Apply a list of `key=value` overrides.
pub fn apply_sets(prm: &mut PressParams, items: &[String]) -> Result<()> {
    for item in items {
        let Some((k, v)) = item.split_once('=') else {
            bail!("--set {item:?}: expected key=value (e.g. press.dot_gain=0.18)");
        };
        apply_set(prm, k.trim(), v)?;
    }
    Ok(())
}

fn format_sweep_float(v: f64) -> String {
    let s = format!("{v:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for ch in s.chars() {
        match ch {
            '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ']' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Parse a sweep axis: `path=start:stop:count` (linspace), `path=a,b,c`, or `path=*` (all choices),
/// validating values against `PressParams::default()`.
pub fn parse_sweep_axis(spec: &str) -> Result<(String, Vec<String>)> {
    parse_sweep_axis_with_params(spec, &PressParams::default())
}

/// Parse a sweep axis and validate every candidate value against `base` (preserving preset-specific
/// multi-drum Riso and multi-layer Screenprint counts).
pub fn parse_sweep_axis_with_params(
    spec: &str,
    base: &PressParams,
) -> Result<(String, Vec<String>)> {
    let Some((key_raw, rng_raw)) = spec.split_once('=') else {
        bail!(
            "--param {spec:?}: expected path=start:stop:count, path=a,b,c, or path=* for choices"
        );
    };
    let key = key_raw.trim().to_string();
    let resolved = resolve_alias(&key);
    let rng = rng_raw.trim();

    let values = if rng == "*" {
        let choices: &[&str] = match resolved.as_str() {
            "press.process" => &["bw", "spot", "process"],
            "press.screening" => &["am", "fm"],
            "press.dot_shape" => &["round", "elliptical", "square", "line"],
            "press.starvation_dir" => &["x", "y"],
            "scan.gutter" => &["none", "left", "right"],
            "riso.screening" => &["grain", "am", "fm"],
            "thermal.dither" => &["atkinson", "floyd-steinberg", "bayer"],
            _ => bail!("{key}: '*' only works for parameters with discrete choices"),
        };
        choices.iter().map(|s| (*s).to_string()).collect()
    } else if rng.contains(':') && !rng.contains('[') && !rng.contains('{') {
        let parts: Vec<&str> = rng.split(':').collect();
        if parts.len() != 3 {
            bail!("{key}: expected start:stop:count, got {rng:?}");
        }
        let start: f64 = parts[0]
            .trim()
            .parse()
            .map_err(|_| anyhow!("{key}: invalid start {:?}", parts[0]))?;
        let stop: f64 = parts[1]
            .trim()
            .parse()
            .map_err(|_| anyhow!("{key}: invalid stop {:?}", parts[1]))?;
        let count: usize = parts[2]
            .trim()
            .parse()
            .map_err(|_| anyhow!("{key}: invalid count {:?}", parts[2]))?;
        if count < 2 {
            bail!("{key}: sweep count must be at least 2");
        }
        let is_int = matches!(
            resolved.as_str(),
            "page.seed" | "paper.creases" | "scan.jpeg_quality" | "xerox.generations"
        );
        (0..count)
            .map(|i| {
                let v = start + (stop - start) * (i as f64) / ((count - 1) as f64);
                if is_int {
                    format!("{}", v.round() as i64)
                } else {
                    format_sweep_float(v)
                }
            })
            .collect()
    } else {
        let items = split_top_level_commas(rng);
        if items.is_empty() {
            bail!("{key}: empty sweep list");
        }
        items
    };

    // Validate every value up front against a clone of the base PressParams.
    let mut probe = base.clone();
    for v in &values {
        apply_set(&mut probe, &key, v)?;
    }

    Ok((key, values))
}

// ================================================================================================
// Artwork & RenderInfo
// ================================================================================================

#[derive(Clone, Debug)]
pub struct PhotoItem {
    pub image: RgbImg,
    pub box_px: [f32; 4],
    pub ink: Option<String>,
    pub alpha: Option<GrayImg>,
}

#[derive(Clone, Debug)]
pub struct PageArtwork {
    pub size_px: (usize, usize),
    pub dpi: f32,
    pub line: HashMap<String, GrayImg>,
    pub photo: Vec<PhotoItem>,
    pub spot: HashMap<String, GrayImg>,
    pub spot_colors: HashMap<String, [f32; 3]>,
    pub reverse: Option<GrayImg>,
    pub source_rgb: Option<RgbImg>,
    pub name: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenderInfo {
    pub size_px: (usize, usize),
    pub scale: f32,
    pub dpi: f32,
    pub timings_ms: HashMap<String, f64>,
    pub notes: Vec<String>,
}

impl RenderInfo {
    pub fn total_ms(&self) -> f64 {
        self.timings_ms.values().sum()
    }
}

/// Separable box binary erosion with `border_value = false` (matches `scipy.ndimage.binary_erosion`).
fn binary_erode_square(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let k = 2 * r + 1;
    let mut horiz = vec![false; w * h];
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        let out_row = &mut horiz[y * w..(y + 1) * w];
        // Border outside [0, w) is false, so x < r or x + r >= w can never be true.
        if w < k {
            continue;
        }
        let mut count: usize = row[0..k].iter().filter(|&&b| b).count();
        out_row[r] = count == k;
        for x in (r + 1)..(w - r) {
            if row[x - r - 1] {
                count -= 1;
            }
            if row[x + r] {
                count += 1;
            }
            out_row[x] = count == k;
        }
    }
    let mut out = vec![false; w * h];
    if h < k {
        return out;
    }
    for x in 0..w {
        let mut count: usize = (0..k).filter(|&y| horiz[y * w + x]).count();
        out[r * w + x] = count == k;
        for y in (r + 1)..(h - r) {
            if horiz[(y - r - 1) * w + x] {
                count -= 1;
            }
            if horiz[(y + r) * w + x] {
                count += 1;
            }
            out[y * w + x] = count == k;
        }
    }
    out
}

/// Separable box binary dilation with `border_value = false` (matches `scipy.ndimage.binary_dilation`).
fn binary_dilate_square(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut horiz = vec![false; w * h];
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        let out_row = &mut horiz[y * w..(y + 1) * w];
        let mut count: usize = 0;
        let init_hi = r.min(w - 1);
        for &b in &row[0..=init_hi] {
            if b {
                count += 1;
            }
        }
        out_row[0] = count > 0;
        for x in 1..w {
            if x > r && row[x - r - 1] {
                count -= 1;
            }
            if x + r < w && row[x + r] {
                count += 1;
            }
            out_row[x] = count > 0;
        }
    }
    let mut out = vec![false; w * h];
    for x in 0..w {
        let mut count: usize = 0;
        let init_hi = r.min(h - 1);
        for y in 0..=init_hi {
            if horiz[y * w + x] {
                count += 1;
            }
        }
        out[x] = count > 0;
        for y in 1..h {
            if y > r && horiz[(y - r - 1) * w + x] {
                count -= 1;
            }
            if y + r < h && horiz[(y + r) * w + x] {
                count += 1;
            }
            out[y * w + x] = count > 0;
        }
    }
    out
}

type ConnectedComponents = (Vec<u32>, Vec<usize>, Vec<(usize, usize, usize, usize)>);

/// 4-connected component labeling (matches `scipy.ndimage.label` default structure).
/// Returns `(labels, component_sizes, bboxes)` where bboxes are `(x0, y0, x1_excl, y1_excl)`.
fn label_components(mask: &[bool], w: usize, h: usize) -> ConnectedComponents {
    let mut labels = vec![0u32; w * h];
    let mut sizes = Vec::new();
    let mut bboxes = Vec::new();
    let mut queue = VecDeque::new();
    let mut cur_label = 0u32;

    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if !mask[start] || labels[start] != 0 {
                continue;
            }
            cur_label += 1;
            labels[start] = cur_label;
            queue.push_back((x, y));
            let mut size = 0usize;
            let (mut x0, mut y0, mut x1, mut y1) = (x, y, x + 1, y + 1);

            while let Some((cx, cy)) = queue.pop_front() {
                size += 1;
                if cx < x0 {
                    x0 = cx;
                }
                if cy < y0 {
                    y0 = cy;
                }
                if cx + 1 > x1 {
                    x1 = cx + 1;
                }
                if cy + 1 > y1 {
                    y1 = cy + 1;
                }
                if cx > 0 {
                    let ni = cy * w + (cx - 1);
                    if mask[ni] && labels[ni] == 0 {
                        labels[ni] = cur_label;
                        queue.push_back((cx - 1, cy));
                    }
                }
                if cx + 1 < w {
                    let ni = cy * w + (cx + 1);
                    if mask[ni] && labels[ni] == 0 {
                        labels[ni] = cur_label;
                        queue.push_back((cx + 1, cy));
                    }
                }
                if cy > 0 {
                    let ni = (cy - 1) * w + cx;
                    if mask[ni] && labels[ni] == 0 {
                        labels[ni] = cur_label;
                        queue.push_back((cx, cy - 1));
                    }
                }
                if cy + 1 < h {
                    let ni = (cy + 1) * w + cx;
                    if mask[ni] && labels[ni] == 0 {
                        labels[ni] = cur_label;
                        queue.push_back((cx, cy + 1));
                    }
                }
            }

            sizes.push(size);
            bboxes.push((x0, y0, x1, y1));
        }
    }

    (labels, sizes, bboxes)
}

impl PageArtwork {
    pub fn blank(width_px: usize, height_px: usize, dpi: f32) -> Self {
        Self {
            size_px: (width_px, height_px),
            dpi,
            line: HashMap::new(),
            photo: Vec::new(),
            spot: HashMap::new(),
            spot_colors: HashMap::new(),
            reverse: None,
            source_rgb: None,
            name: String::new(),
        }
    }

    /// Build a full-color `PageArtwork` directly from an RGBA image, composited over white.
    /// Preserves `source_rgb` for custom print processes and attaches a full-canvas `PhotoItem`
    /// plus a minimal empty `line["K"]` so legacy process presets also work without losing color.
    pub fn from_color_image(rgb: &RgbImg, alpha: &GrayImg, dpi: f32) -> Self {
        let w = rgb.w;
        let h = rgb.h;
        let n = w * h;
        assert_eq!(rgb.data.len(), n * 3, "rgb buffer length mismatch");
        assert_eq!(alpha.w, w, "alpha width mismatch");
        assert_eq!(alpha.h, h, "alpha height mismatch");
        assert_eq!(alpha.data.len(), n, "alpha buffer length mismatch");

        let rgb_scale = if rgb.data.iter().copied().fold(0.0f32, f32::max) > 1.0 {
            1.0 / 255.0
        } else {
            1.0
        };
        let al_scale = if alpha.data.iter().copied().fold(0.0f32, f32::max) > 1.0 {
            1.0 / 255.0
        } else {
            1.0
        };

        let mut comp_data = vec![1.0f32; n * 3];
        for i in 0..n {
            let r = (rgb.data[i * 3] * rgb_scale).clamp(0.0, 1.0);
            let g = (rgb.data[i * 3 + 1] * rgb_scale).clamp(0.0, 1.0);
            let b = (rgb.data[i * 3 + 2] * rgb_scale).clamp(0.0, 1.0);
            let al = (alpha.data[i] * al_scale).clamp(0.0, 1.0);
            comp_data[i * 3] = r * al + (1.0 - al);
            comp_data[i * 3 + 1] = g * al + (1.0 - al);
            comp_data[i * 3 + 2] = b * al + (1.0 - al);
        }

        let comp = RgbImg {
            w,
            h,
            data: comp_data,
        };

        let mut art = Self::blank(w, h, dpi);
        art.line.insert("K".to_string(), GrayImg::zeros(w, h));
        art.photo.push(PhotoItem {
            image: comp.clone(),
            box_px: [0.0, 0.0, w as f32, h as f32],
            ink: None,
            alpha: None,
        });
        art.source_rgb = Some(comp);
        art
    }

    /// Split a flat RGBA render into line work (near-black/flat ink) and continuous-tone photo parts.
    pub fn from_rgba(rgb: &RgbImg, alpha: &GrayImg, dpi: f32, kind: &str, ink: &str) -> Self {
        let w = rgb.w;
        let h = rgb.h;
        let n = w * h;
        assert_eq!(rgb.data.len(), n * 3, "rgb buffer length mismatch");
        assert_eq!(alpha.w, w, "alpha width mismatch");
        assert_eq!(alpha.h, h, "alpha height mismatch");
        assert_eq!(alpha.data.len(), n, "alpha buffer length mismatch");

        let rgb_scale = if rgb.data.iter().copied().fold(0.0f32, f32::max) > 1.0 {
            1.0 / 255.0
        } else {
            1.0
        };
        let al_scale = if alpha.data.iter().copied().fold(0.0f32, f32::max) > 1.0 {
            1.0 / 255.0
        } else {
            1.0
        };

        let mut cov = vec![0.0f32; n];
        let mut chroma = vec![0.0f32; n];
        let mut al_norm = vec![0.0f32; n];
        let mut comp_data = vec![1.0f32; n * 3];

        for i in 0..n {
            let r = rgb.data[i * 3] * rgb_scale;
            let g = rgb.data[i * 3 + 1] * rgb_scale;
            let b = rgb.data[i * 3 + 2] * rgb_scale;
            let al = alpha.data[i] * al_scale;
            al_norm[i] = al;
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            cov[i] = (1.0 - lum) * al;
            chroma[i] = (r.max(g).max(b) - r.min(g).min(b)) * al;
            let al_c = al.clamp(0.0, 1.0);
            comp_data[i * 3] = r.clamp(0.0, 1.0) * al_c + (1.0 - al_c);
            comp_data[i * 3 + 1] = g.clamp(0.0, 1.0) * al_c + (1.0 - al_c);
            comp_data[i * 3 + 2] = b.clamp(0.0, 1.0) * al_c + (1.0 - al_c);
        }

        let pm: Vec<bool> = match kind {
            "photo" => al_norm.iter().map(|&a| a > 0.01).collect(),
            "line" => vec![false; n],
            _ => {
                let mid: Vec<bool> = (0..n)
                    .map(|i| (cov[i] > 0.04 && cov[i] < 0.9) || chroma[i] > 0.12)
                    .collect();
                let r = ((dpi / 150.0).round() as usize).max(2);
                // binary_opening: erode then dilate
                let eroded = binary_erode_square(&mid, w, h, r);
                let mut pm = binary_dilate_square(&eroded, w, h, r);
                // binary_closing(iterations=2): 2 dilations then 2 erosions
                pm = binary_dilate_square(&pm, w, h, r);
                pm = binary_dilate_square(&pm, w, h, r);
                pm = binary_erode_square(&pm, w, h, r);
                pm = binary_erode_square(&pm, w, h, r);

                let (labels, sizes, _) = label_components(&pm, w, h);
                if !sizes.is_empty() {
                    let min_area = (dpi / 8.0) * (dpi / 8.0);
                    let keep: Vec<bool> = sizes.iter().map(|&sz| (sz as f32) >= min_area).collect();
                    for i in 0..n {
                        let lb = labels[i] as usize;
                        pm[i] = lb > 0 && keep[lb - 1];
                    }
                }
                binary_dilate_square(&pm, w, h, r)
            }
        };

        let mut art = Self::blank(w, h, dpi);
        art.source_rgb = Some(RgbImg {
            w,
            h,
            data: comp_data,
        });
        let line_data: Vec<f32> = (0..n).map(|i| if pm[i] { 0.0 } else { cov[i] }).collect();
        art.line.insert(
            ink.to_string(),
            GrayImg {
                w,
                h,
                data: line_data,
            },
        );

        if pm.iter().any(|&b| b) {
            let (labels, _, bboxes) = label_components(&pm, w, h);
            for (idx, &(x0, y0, x1, y1)) in bboxes.iter().enumerate() {
                let target_label = (idx + 1) as u32;
                let bw = x1 - x0;
                let bh = y1 - y0;
                let mut img_data = vec![1.0f32; bw * bh * 3];
                let mut matte_data = vec![0.0f32; bw * bh];

                for dy in 0..bh {
                    for dx in 0..bw {
                        let src = (y0 + dy) * w + (x0 + dx);
                        if labels[src] == target_label {
                            let dst = dy * bw + dx;
                            matte_data[dst] = al_norm[src];
                            img_data[dst * 3] = rgb.data[src * 3] * rgb_scale;
                            img_data[dst * 3 + 1] = rgb.data[src * 3 + 1] * rgb_scale;
                            img_data[dst * 3 + 2] = rgb.data[src * 3 + 2] * rgb_scale;
                        }
                    }
                }

                art.photo.push(PhotoItem {
                    image: RgbImg {
                        w: bw,
                        h: bh,
                        data: img_data,
                    },
                    box_px: [x0 as f32, y0 as f32, bw as f32, bh as f32],
                    ink: None,
                    alpha: Some(GrayImg {
                        w: bw,
                        h: bh,
                        data: matte_data,
                    }),
                });
            }
        }

        art
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_serialization_omits_disabled_process_blocks() {
        let prm = PressParams::default();
        assert!(!prm.has_custom_process());
        assert_eq!(prm.active_process_name(), None);

        let yaml = prm.to_yaml().expect("to_yaml");
        let json_str = prm.to_json().expect("to_json");
        let json_val: serde_json::Value = serde_json::from_str(&json_str).expect("parse json");
        let obj = json_val.as_object().expect("json object");

        for key in [
            "cmyk",
            "riso",
            "xerox",
            "letterpress",
            "screenprint",
            "mimeograph",
            "thermal",
        ] {
            assert!(
                !obj.contains_key(key),
                "default JSON should omit disabled process block {key:?}"
            );
            assert!(
                !yaml.contains(&format!("\n{key}:")),
                "default YAML should omit disabled process block {key:?}"
            );
        }

        // Round-trip when enabled
        let mut enabled = PressParams::default();
        enabled.riso.enabled = true;
        assert!(enabled.has_custom_process());
        assert_eq!(enabled.active_process_name(), Some("riso"));
        let enabled_yaml = enabled.to_yaml().expect("enabled to_yaml");
        assert!(enabled_yaml.contains("riso:"));
        let parsed = PressParams::from_yaml(&enabled_yaml).expect("round-trip yaml");
        assert!(parsed.riso.enabled);
        assert_eq!(parsed.riso.drums.len(), 2);
        assert_eq!(parsed.riso.drums[0].name, "fluorescent-pink");
        assert_eq!(parsed.riso.drums[1].name, "federal-blue");
    }

    #[test]
    fn test_set_overrides_all_processes_and_validation() {
        // CMYK
        let mut prm = PressParams::default();
        apply_set(&mut prm, "cmyk.ucr", "0.5").unwrap();
        assert!(prm.cmyk.enabled);
        assert!((prm.cmyk.ucr - 0.5).abs() < 1e-6);
        apply_set(&mut prm, "cmyk.black_start", "0.3").unwrap();
        apply_set(&mut prm, "cmyk.trapping", "0.82").unwrap();
        apply_set(&mut prm, "cmyk.ben_day", "true").unwrap();
        apply_set(&mut prm, "cmyk.keep_black_line", "false").unwrap();
        apply_set(&mut prm, "cmyk.plate_jitter_um", "45").unwrap();
        apply_set(&mut prm, "cmyk.sheen", "0.25").unwrap();
        assert!(prm.cmyk.ben_day);
        assert!(!prm.cmyk.keep_black_line);
        assert!((prm.cmyk.plate_jitter_um - 45.0).abs() < 1e-6);
        assert!((prm.cmyk.sheen - 0.25).abs() < 1e-6);
        apply_set(&mut prm, "cmyk.enabled", "false").unwrap();
        assert!(!prm.cmyk.enabled);

        // Riso
        let mut prm = PressParams::default();
        apply_set(&mut prm, "riso.roller_marks", "0.4").unwrap();
        assert!(prm.riso.enabled);
        assert!((prm.riso.roller_marks - 0.4).abs() < 1e-6);
        apply_set(&mut prm, "riso.screening", "fm").unwrap();
        assert_eq!(prm.riso.screening, "fm");
        apply_set(&mut prm, "riso.overprint_multiply", "0.88").unwrap();
        apply_set(&mut prm, "riso.smudge", "0.22").unwrap();
        apply_set(&mut prm, "riso.ink_grain", "0.30").unwrap();
        apply_set(&mut prm, "riso.drums.0.color", "#ff0088").unwrap();
        apply_set(&mut prm, "riso.drums.0.angle", "30").unwrap();
        apply_set(&mut prm, "riso.drums.0.lpi", "65").unwrap();
        apply_set(&mut prm, "riso.drums.0.density", "0.9").unwrap();
        apply_set(&mut prm, "riso.drums.0.misregistration_um", "[150, -90]").unwrap();
        apply_set(&mut prm, "riso.drums.1.grain", "0.5").unwrap();
        assert!((prm.riso.drums[0].color[0] - 1.0).abs() < 1e-5);
        assert!((prm.riso.drums[0].angle - 30.0).abs() < 1e-6);
        assert_eq!(prm.riso.drums[0].misregistration_um, [150.0, -90.0]);
        assert!((prm.riso.drums[1].grain - 0.5).abs() < 1e-6);
        assert!(apply_set(&mut prm, "riso.screening", "bad").is_err());
        assert!(apply_set(&mut prm, "riso.drums.9.angle", "10").is_err());

        // Xerox
        let mut prm = PressParams::default();
        apply_set(&mut prm, "xerox.generations", "4").unwrap();
        assert!(prm.xerox.enabled);
        assert_eq!(prm.xerox.generations, 4);
        apply_set(&mut prm, "xerox.contrast", "2.1").unwrap();
        apply_set(&mut prm, "xerox.gamma", "1.2").unwrap();
        apply_set(&mut prm, "xerox.threshold", "0.52").unwrap();
        apply_set(&mut prm, "xerox.midtone_breakup", "0.6").unwrap();
        apply_set(&mut prm, "xerox.speckle", "0.5").unwrap();
        apply_set(&mut prm, "xerox.streaks", "0.4").unwrap();
        apply_set(&mut prm, "xerox.border_shadow", "0.8").unwrap();
        apply_set(&mut prm, "xerox.skew_per_gen_deg", "0.35").unwrap();
        apply_set(&mut prm, "xerox.toner_color", "#111111").unwrap();
        apply_set(&mut prm, "xerox.toner_mottle", "0.3").unwrap();
        assert!(apply_set(&mut prm, "xerox.generations", "0").is_err());
        assert!(apply_set(&mut prm, "xerox.generations", "7").is_err());

        // Letterpress
        let mut prm = PressParams::default();
        apply_set(&mut prm, "letterpress.deboss", "0.8").unwrap();
        assert!(prm.letterpress.enabled);
        assert!((prm.letterpress.deboss - 0.8).abs() < 1e-6);
        apply_set(&mut prm, "letterpress.deboss_width_um", "160").unwrap();
        apply_set(&mut prm, "letterpress.light_angle_deg", "120").unwrap();
        apply_set(&mut prm, "letterpress.squash_halo", "0.6").unwrap();
        apply_set(&mut prm, "letterpress.woodgrain", "0.45").unwrap();
        apply_set(&mut prm, "letterpress.woodgrain_angle_deg", "90").unwrap();
        apply_set(&mut prm, "letterpress.plate_pressure_var", "0.25").unwrap();
        apply_set(&mut prm, "letterpress.ink_color", "[0.1, 0.1, 0.1]").unwrap();
        apply_set(&mut prm, "letterpress.accent_color", "none").unwrap();
        assert_eq!(prm.letterpress.accent_color, None);
        apply_set(&mut prm, "letterpress.accent_color", "#cc2211").unwrap();
        assert!(prm.letterpress.accent_color.is_some());

        // Screenprint
        let mut prm = PressParams::default();
        apply_set(&mut prm, "screenprint.mesh_lpi", "45").unwrap();
        assert!(prm.screenprint.enabled);
        assert!((prm.screenprint.mesh_lpi - 45.0).abs() < 1e-6);
        apply_set(&mut prm, "screenprint.mesh_roughness", "0.5").unwrap();
        apply_set(&mut prm, "screenprint.squeegee_streak", "0.25").unwrap();
        apply_set(&mut prm, "screenprint.squeegee_angle_deg", "45").unwrap();
        apply_set(&mut prm, "screenprint.paper_threshold", "0.9").unwrap();
        apply_set(&mut prm, "screenprint.ink_thickness", "0.35").unwrap();
        apply_set(&mut prm, "screenprint.layers.1.color", "#ee3322").unwrap();
        apply_set(&mut prm, "screenprint.layers.1.opacity", "0.85").unwrap();
        apply_set(
            &mut prm,
            "screenprint.layers.1.misregistration_um",
            "[210, -130]",
        )
        .unwrap();
        assert!((prm.screenprint.layers[1].opacity - 0.85).abs() < 1e-6);
        assert_eq!(
            prm.screenprint.layers[1].misregistration_um,
            [210.0, -130.0]
        );
        assert!(apply_set(&mut prm, "screenprint.layers.5.opacity", "0.5").is_err());

        // Mimeograph
        let mut prm = PressParams::default();
        apply_set(&mut prm, "mimeograph.spirit_fade", "0.4").unwrap();
        assert!(prm.mimeograph.enabled);
        assert!((prm.mimeograph.spirit_fade - 0.4).abs() < 1e-6);
        apply_set(&mut prm, "mimeograph.dye_color", "#6628aa").unwrap();
        apply_set(&mut prm, "mimeograph.bleed_um", "140").unwrap();
        apply_set(&mut prm, "mimeograph.edge_washout", "0.35").unwrap();
        apply_set(&mut prm, "mimeograph.density", "0.9").unwrap();
        apply_set(&mut prm, "mimeograph.fiber_wick", "0.4").unwrap();

        // Thermal
        let mut prm = PressParams::default();
        apply_set(&mut prm, "thermal.dither", "atkinson").unwrap();
        assert!(prm.thermal.enabled);
        assert_eq!(prm.thermal.dither, "atkinson");
        apply_set(&mut prm, "thermal.dot_px", "2.5").unwrap();
        apply_set(&mut prm, "thermal.heat_banding", "0.22").unwrap();
        apply_set(&mut prm, "thermal.nozzle_streaks", "0.3").unwrap();
        apply_set(&mut prm, "thermal.fade", "0.2").unwrap();
        apply_set(&mut prm, "thermal.ink_color", "#202026").unwrap();
        apply_set(&mut prm, "thermal.contrast", "1.3").unwrap();
        assert!(apply_set(&mut prm, "thermal.dither", "invalid").is_err());

        // Press misregistration
        apply_set(&mut prm, "press.misregistration_um.C", "[180, -120]").unwrap();
        assert_eq!(prm.press.misregistration_um.get("C"), Some(&[180.0, -120.0]));

        // Mutual exclusion when switching custom processes via apply_set
        let mut sw = PressParams::default();
        apply_set(&mut sw, "riso.roller_marks", "0.3").unwrap();
        assert_eq!(sw.active_process_name(), Some("riso"));
        assert!(sw.riso.enabled);

        // Switching via another process parameter disables the previous process
        apply_set(&mut sw, "xerox.generations", "3").unwrap();
        assert_eq!(sw.active_process_name(), Some("xerox"));
        assert!(sw.xerox.enabled && !sw.riso.enabled);

        // Switching via <proc>.enabled=true disables the previous process
        apply_set(&mut sw, "thermal.enabled", "true").unwrap();
        assert_eq!(sw.active_process_name(), Some("thermal"));
        assert!(sw.thermal.enabled && !sw.xerox.enabled);

        // Disabling an already-disabled process must NOT disable the active process
        apply_set(&mut sw, "riso.enabled", "false").unwrap();
        assert_eq!(sw.active_process_name(), Some("thermal"));
        assert!(sw.thermal.enabled);

        // Failed validation must NOT disable the active process
        assert!(apply_set(&mut sw, "xerox.generations", "0").is_err());
        assert_eq!(sw.active_process_name(), Some("thermal"));
        assert!(sw.thermal.enabled);

        // Switching to screenprint disables thermal
        apply_set(&mut sw, "screenprint.mesh_lpi", "50").unwrap();
        assert_eq!(sw.active_process_name(), Some("screenprint"));
        assert!(sw.screenprint.enabled && !sw.thermal.enabled);

        // Disabling the active process leaves no custom process active
        apply_set(&mut sw, "screenprint.enabled", "false").unwrap();
        assert_eq!(sw.active_process_name(), None);
        assert!(!sw.has_custom_process());
    }

    #[test]
    fn test_sweep_axis_process_choices_and_int_rounding() {
        let (_, dither_vals) = parse_sweep_axis("thermal.dither=*").unwrap();
        assert_eq!(dither_vals, vec!["atkinson", "floyd-steinberg", "bayer"]);

        let (_, riso_vals) = parse_sweep_axis("riso.screening=*").unwrap();
        assert_eq!(riso_vals, vec!["grain", "am", "fm"]);

        let (_, gen_vals) = parse_sweep_axis("xerox.generations=1:5:3").unwrap();
        assert_eq!(gen_vals, vec!["1", "3", "5"]);
    }

    #[test]
    fn test_from_color_image_preserves_rgb_and_composites_alpha() {
        // 2x1 image: pixel 0 is opaque crimson, pixel 1 is 50% alpha pure blue
        let rgb = RgbImg {
            w: 2,
            h: 1,
            data: vec![0.8, 0.1, 0.2, 0.0, 0.0, 1.0],
        };
        let alpha = GrayImg {
            w: 2,
            h: 1,
            data: vec![1.0, 0.5],
        };

        let art = PageArtwork::from_color_image(&rgb, &alpha, 300.0);
        assert_eq!(art.size_px, (2, 1));
        assert_eq!(art.dpi, 300.0);
        assert!(art.line.contains_key("K"));
        assert_eq!(art.photo.len(), 1);
        assert_eq!(art.photo[0].box_px, [0.0, 0.0, 2.0, 1.0]);
        assert!(art.photo[0].ink.is_none());
        assert!(art.photo[0].alpha.is_none());

        let src = art.source_rgb.as_ref().expect("source_rgb present");
        // Pixel 0: opaque [0.8, 0.1, 0.2]
        assert!((src.data[0] - 0.8).abs() < 1e-6);
        assert!((src.data[1] - 0.1).abs() < 1e-6);
        assert!((src.data[2] - 0.2).abs() < 1e-6);
        // Pixel 1: 0.5 * [0, 0, 1] + 0.5 * [1, 1, 1] = [0.5, 0.5, 1.0]
        assert!((src.data[3] - 0.5).abs() < 1e-6);
        assert!((src.data[4] - 0.5).abs() < 1e-6);
        assert!((src.data[5] - 1.0).abs() < 1e-6);

        // Also test 0..255 normalization
        let rgb_255 = RgbImg {
            w: 1,
            h: 1,
            data: vec![255.0, 127.5, 0.0],
        };
        let alpha_255 = GrayImg {
            w: 1,
            h: 1,
            data: vec![255.0],
        };
        let art2 = PageArtwork::from_color_image(&rgb_255, &alpha_255, 150.0);
        let src2 = art2.source_rgb.as_ref().expect("source_rgb present");
        assert!((src2.data[0] - 1.0).abs() < 1e-5);
        assert!((src2.data[1] - 0.5).abs() < 1e-5);
        assert!((src2.data[2] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_list_presets_includes_category() {
        let presets = list_presets().expect("list_presets");
        assert!(!presets.is_empty());
        assert!(presets.iter().any(|p| p.category == "publication"));
    }

    #[test]
    fn test_data_dir_resolves_top_level_data() {
        let d = data_dir();
        assert!(d.is_dir(), "expected data_dir '{}' to exist", d.display());
        assert!(d.join("font-pins.json").is_file());
        assert!(d.join("result.schema.json").is_file());
        assert!(d.join("licenses").is_dir());
    }
}
