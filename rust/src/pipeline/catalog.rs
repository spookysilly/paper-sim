//! Machine-readable and human-readable catalog of all composable print primitives.
//!
//! Exposed via `primitives_catalog()` and `format_primitives_text()` for
//! `papel primitives [--json]` and Studio recipe builder UIs.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrimitiveParam {
    pub name: String,
    pub ty: String,
    pub default: String,
    pub description: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrimitiveInfo {
    pub name: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shorthand: Option<String>,
    pub description: String,
    pub example_json: String,
    pub params: Vec<PrimitiveParam>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrimitiveGroup {
    pub stage: String,
    pub description: String,
    pub primitives: Vec<PrimitiveInfo>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrimitiveCatalog {
    pub version: String,
    pub groups: Vec<PrimitiveGroup>,
}

fn param(name: &str, ty: &str, default: &str, description: &str) -> PrimitiveParam {
    PrimitiveParam {
        name: name.to_string(),
        ty: ty.to_string(),
        default: default.to_string(),
        description: description.to_string(),
    }
}

/// Return the full structured catalog of composable print primitives.
pub fn primitives_catalog() -> PrimitiveCatalog {
    let groups = vec![
        PrimitiveGroup {
            stage: "substrate".to_string(),
            description: "Generate physical paper stock (fibers, grain, ageing, creases, fold).".to_string(),
            primitives: vec![PrimitiveInfo {
                name: "substrate".to_string(),
                kind: "substrate".to_string(),
                shorthand: Some("substrate".to_string()),
                description: "Procedural physical paper sheet in linear RGB with grain, pulp fibers, yellowing, creases, and optional center fold.".to_string(),
                example_json: r#"{"substrate":{"color":[0.955,0.935,0.88],"fibres":0.35,"fold":0.5}}"#.to_string(),
                params: vec![
                    param("color", "[f32; 3]", "[0.955, 0.935, 0.88]", "Base paper stock sRGB color (or '#rrggbb')"),
                    param("yellowing", "f32", "0.05", "Overall ageing/yellowing toward aged pulp"),
                    param("edge_yellowing", "f32", "0.06", "Darker oxidised yellowing near sheet margins"),
                    param("grain", "f32", "0.025", "Fine surface tooth/grain amplitude"),
                    param("fibres", "f32", "0.28", "Visible cellulose pulp fiber density"),
                    param("mottle", "f32", "0.025", "Broad paper formation cloudiness/mottle"),
                    param("creases", "i32", "0", "Number of random handling creases"),
                    param("fold", "f32", "0.0", "Physical horizontal center-fold crease strength"),
                    param("specks", "f32", "0.15", "Dark pulp inclusion specks"),
                    param("flecks", "f32", "0.05", "Light shive/bark flecks"),
                    param("hairs", "f32", "0.05", "Fine dark lint/hair inclusions"),
                    param("toning", "f32", "0.01", "Uneven paper toning patches"),
                    param("show_through", "f32", "0.0", "Faint reverse-side print show-through"),
                    param("edge_wear", "f32", "0.0", "Margin handling wear and darkening"),
                ],
            }],
        },
        PrimitiveGroup {
            stage: "separate".to_string(),
            description: "Separate active artwork sRGB into ordered printable ink plates.".to_string(),
            primitives: vec![
                PrimitiveInfo {
                    name: "cmyk".to_string(),
                    kind: "separate".to_string(),
                    shorthand: None,
                    description: "Murray-Davies 4-color CMYK separation via 17x17x17 Gauss-Newton LUT with optional crisp black keyline extraction and Ben-Day quantization.".to_string(),
                    example_json: r#"{"separate":{"mode":"cmyk","ucr":0.55,"keyline_k":true,"ben_day":0.0}}"#.to_string(),
                    params: vec![
                        param("ucr", "f32", "0.55", "Under-color removal strength (0..1)"),
                        param("gcr", "f32", "0.0", "Gray component replacement strength (0..1)"),
                        param("black_start", "Option<f32>", "null", "Darkness threshold where K plate begins"),
                        param("keyline_k", "bool", "true", "Extract crisp unscreened K_keyline plate for type and outlines"),
                        param("ben_day", "f32", "0.0", "Silver Age Ben-Day tint quantization strength on flat fills"),
                        param("ink_colors", "Map<String, [f32; 3]>", "{}", "Optional C/M/Y/K sRGB color overrides"),
                        param("ink_density", "Map<String, f32>", "{}", "Optional C/M/Y/K optical density overrides"),
                    ],
                },
                PrimitiveInfo {
                    name: "spot_drums".to_string(),
                    kind: "separate".to_string(),
                    shorthand: None,
                    description: "N-drum subtractive soy-ink separation via cached 17x17x17 Gauss-Newton LUT (Risograph style).".to_string(),
                    example_json: r#"{"separate":{"mode":"spot_drums","drums":[{"name":"pink","color":[0.98,0.24,0.52]},{"name":"teal","color":[0.02,0.52,0.54]}]}}"#.to_string(),
                    params: vec![
                        param("drums", "Vec<SpotDrumSpec>", "[]", "Ordered list of {name, color, density} spot ink drums"),
                    ],
                },
                PrimitiveInfo {
                    name: "posterize".to_string(),
                    kind: "separate".to_string(),
                    shorthand: None,
                    description: "Flat posterized CIE Lab spot-color separation with optional dark-under-light underbase trapping (silkscreen style).".to_string(),
                    example_json: r#"{"separate":{"mode":"posterize","layers":[{"name":"navy","color":[0.08,0.11,0.19]},{"name":"cream","color":[0.96,0.88,0.60]}],"underbase_trap":true}}"#.to_string(),
                    params: vec![
                        param("layers", "Vec<PosterizeLayerSpec>", "[]", "Ordered list of {name, color, opacity} opaque screen layers"),
                        param("paper_threshold", "f32", "0.90", "Luminance threshold above which low-chroma pixels stay bare paper"),
                        param("underbase_trap", "bool", "true", "Flood and trap darker layers under later lighter layers"),
                    ],
                },
                PrimitiveInfo {
                    name: "luminance".to_string(),
                    kind: "separate".to_string(),
                    shorthand: None,
                    description: "Single-ink luminance plate separation, or 2-plate primary + accent separation when accent_color is set.".to_string(),
                    example_json: r#"{"separate":{"mode":"luminance","name":"ink","color":[0.08,0.08,0.08],"accent_color":[0.74,0.15,0.10]}}"#.to_string(),
                    params: vec![
                        param("name", "String", "\"ink\"", "Primary plate name"),
                        param("color", "[f32; 3]", "[0.08, 0.08, 0.08]", "Primary ink sRGB color"),
                        param("density", "f32", "1.0", "Optical density multiplier"),
                        param("contrast", "f32", "1.0", "Symmetric tonal contrast exponent"),
                        param("gamma", "f32", "1.0", "Luminance gamma exponent"),
                        param("accent_color", "Option<[f32; 3]>", "null", "Optional second spot-accent ink sRGB color"),
                        param("accent_name", "Option<String>", "\"accent\"", "Optional name for the accent plate"),
                    ],
                },
            ],
        },
        PrimitiveGroup {
            stage: "screen".to_string(),
            description: "Convert continuous plate coverages into halftone dots, stochastic grain, 1-bit dither, or crushed tone.".to_string(),
            primitives: vec![
                PrimitiveInfo {
                    name: "am_halftone".to_string(),
                    kind: "screen".to_string(),
                    shorthand: None,
                    description: "Amplitude-modulated halftone screening with configurable LPI, dot shape, angles, and dot gain.".to_string(),
                    example_json: r#"{"screen":{"method":"am_halftone","lpi":65,"dot_shape":"round","dot_gain":0.14}}"#.to_string(),
                    params: vec![
                        param("plates", "Option<Vec<String>>", "null", "Optional plate name subset (null screens all non-unscreened plates)"),
                        param("lpi", "f32", "65.0", "Screen frequency in lines per inch"),
                        param("dot_shape", "String", "\"round\"", "Spot shape: round | elliptical | line | square"),
                        param("angle", "Option<f32>", "null", "Uniform screen angle override in degrees"),
                        param("angles", "Map<String, f32>", "{}", "Per-plate screen angles in degrees"),
                        param("dot_gain", "f32", "0.14", "Physical tone value increase at 50%"),
                        param("gain_compensation", "f32", "0.55", "Pre-press dot-gain compensation (0..1)"),
                        param("dot_roughness_um", "f32", "6.0", "Micro dot edge roughness in micrometers"),
                        param("min_dot", "f32", "0.02", "Highlight dot dropout floor"),
                        param("shadow_plug", "f32", "0.04", "Shadow dot plug-in ceiling"),
                    ],
                },
                PrimitiveInfo {
                    name: "stochastic_grain".to_string(),
                    kind: "screen".to_string(),
                    shorthand: None,
                    description: "Risograph-style organic grain-touch stencil screening with subtle rotated mesh and pinholes.".to_string(),
                    example_json: r#"{"screen":{"method":"stochastic_grain","grain":0.34,"lpi":78}}"#.to_string(),
                    params: vec![
                        param("plates", "Option<Vec<String>>", "null", "Optional plate name subset"),
                        param("grain", "f32", "0.34", "Organic grain breakup amount (0..1)"),
                        param("lpi", "f32", "78.0", "Characteristic stencil frequency in LPI"),
                    ],
                },
                PrimitiveInfo {
                    name: "dither".to_string(),
                    kind: "screen".to_string(),
                    shorthand: None,
                    description: "1-bit error-diffusion or ordered dithering resampled at physical dot pitch.".to_string(),
                    example_json: r#"{"screen":{"method":"dither","algorithm":"atkinson","dot_px":2.0,"contrast":1.15}}"#.to_string(),
                    params: vec![
                        param("plates", "Option<Vec<String>>", "null", "Optional plate name subset"),
                        param("algorithm", "String", "\"atkinson\"", "Dither algorithm: atkinson | floyd-steinberg | bayer"),
                        param("dot_px", "f32", "2.0", "Physical dot pitch in pixels"),
                        param("contrast", "f32", "1.15", "Pre-dither symmetric contrast exponent"),
                    ],
                },
                PrimitiveInfo {
                    name: "threshold_crush".to_string(),
                    kind: "screen".to_string(),
                    shorthand: None,
                    description: "Xerox-style high-contrast logistic S-curve crush with midtone grain breakup.".to_string(),
                    example_json: r#"{"screen":{"method":"threshold_crush","contrast":1.45,"threshold":0.48,"midtone_breakup":0.35}}"#.to_string(),
                    params: vec![
                        param("plates", "Option<Vec<String>>", "null", "Optional plate name subset"),
                        param("contrast", "f32", "1.45", "Logistic steepness multiplier"),
                        param("gamma", "f32", "1.15", "Pre-curve gamma"),
                        param("threshold", "f32", "0.48", "S-curve inflection point (0.15..0.85)"),
                        param("midtone_breakup", "f32", "0.35", "Midtone grain perturbation amplitude"),
                    ],
                },
                PrimitiveInfo {
                    name: "flat".to_string(),
                    kind: "screen".to_string(),
                    shorthand: None,
                    description: "Pass-through continuous coverage or optional soft threshold cut.".to_string(),
                    example_json: r#"{"screen":{"method":"flat","threshold":0.5,"softness":0.05}}"#.to_string(),
                    params: vec![
                        param("plates", "Option<Vec<String>>", "null", "Optional plate name subset"),
                        param("threshold", "Option<f32>", "null", "Optional cut threshold (null = pass-through)"),
                        param("softness", "f32", "0.05", "Smoothstep transition half-width"),
                    ],
                },
            ],
        },
        PrimitiveGroup {
            stage: "transfer".to_string(),
            description: "Apply physical plate-to-sheet transfer defects (misregistration, bleed, squash halo, mesh tooth, woodgrain).".to_string(),
            primitives: vec![
                PrimitiveInfo {
                    name: "misregister".to_string(),
                    kind: "transfer".to_string(),
                    shorthand: Some("misregister".to_string()),
                    description: "Per-plate physical registration shift and deterministic random jitter in micrometers.".to_string(),
                    example_json: r#"{"misregister":{"offsets_um":{"C":[160,-110],"M":[-120,140]},"jitter_um":25}}"#.to_string(),
                    params: vec![
                        param("offset_um", "Option<[f32; 2]>", "null", "Uniform [dx, dy] shift in micrometers"),
                        param("offsets_um", "Map<String, [f32; 2]>", "{}", "Per-plate [dx, dy] shifts in micrometers"),
                        param("jitter_um", "f32", "0.0", "Deterministic random per-plate jitter amplitude in micrometers"),
                    ],
                },
                PrimitiveInfo {
                    name: "ink_bleed".to_string(),
                    kind: "transfer".to_string(),
                    shorthand: Some("ink_bleed".to_string()),
                    description: "Dual-scale capillary ink bleed with anisotropic paper-fiber wicking and edge roughness.".to_string(),
                    example_json: r#"{"ink_bleed":{"bleed_um":110,"fiber_wick":0.35,"edge_roughness_um":6}}"#.to_string(),
                    params: vec![
                        param("bleed_um", "f32", "85.0", "Capillary bleed radius in micrometers"),
                        param("fiber_wick", "f32", "0.30", "Anisotropic horizontal paper-fiber wicking strength"),
                        param("edge_roughness_um", "f32", "6.0", "Fine edge roughness amplitude in micrometers"),
                    ],
                },
                PrimitiveInfo {
                    name: "squash_halo".to_string(),
                    kind: "transfer".to_string(),
                    shorthand: Some("squash_halo".to_string()),
                    description: "Letterpress outer-rim ink squash bead and subtle press spread (modulates plate density_mod).".to_string(),
                    example_json: r#"{"squash_halo":{"strength":0.6,"rim_width_um":45}}"#.to_string(),
                    params: vec![
                        param("strength", "f32", "0.55", "Rim bead intensity (0..1.5)"),
                        param("rim_width_um", "f32", "45.0", "Characteristic rim width in micrometers"),
                    ],
                },
                PrimitiveInfo {
                    name: "mesh_tooth".to_string(),
                    kind: "transfer".to_string(),
                    shorthand: Some("mesh_tooth".to_string()),
                    description: "Woven silkscreen mesh edge micro-serration and directional squeegee pull streaking.".to_string(),
                    example_json: r#"{"mesh_tooth":{"lpi":55,"roughness":0.42,"squeegee_streaks":0.2,"squeegee_angle_deg":90}}"#.to_string(),
                    params: vec![
                        param("lpi", "f32", "55.0", "Mesh frequency in lines per inch"),
                        param("roughness", "f32", "0.40", "Edge serration amplitude (0..1)"),
                        param("squeegee_streaks", "f32", "0.18", "Directional squeegee pull streaking (0..1)"),
                        param("squeegee_angle_deg", "f32", "90.0", "Squeegee pull direction in degrees"),
                    ],
                },
                PrimitiveInfo {
                    name: "woodgrain".to_string(),
                    kind: "transfer".to_string(),
                    shorthand: Some("woodgrain".to_string()),
                    description: "Anisotropic woodblock grain veins carved into large solid inked regions.".to_string(),
                    example_json: r#"{"woodgrain":{"strength":0.4,"min_area_px":12,"angle_deg":0}}"#.to_string(),
                    params: vec![
                        param("strength", "f32", "0.38", "Woodgrain pore strength (0..1.5)"),
                        param("min_area_px", "f32", "12.0", "Minimum solid block area threshold (keeps thin text clean)"),
                        param("angle_deg", "f32", "0.0", "Woodgrain fiber orientation in degrees"),
                    ],
                },
            ],
        },
        PrimitiveGroup {
            stage: "deposit".to_string(),
            description: "Composite separated ink plates onto the physical sheet in linear RGB.".to_string(),
            primitives: vec![
                PrimitiveInfo {
                    name: "translucent".to_string(),
                    kind: "deposit".to_string(),
                    shorthand: None,
                    description: "Murray-Davies translucent ink overprint in linear RGB with optional soy-ink grain and wet-on-wet trapping.".to_string(),
                    example_json: r#"{"deposit":{"mode":"translucent","overprint_multiply":0.95,"ink_grain":0.15,"trapping":0.85}}"#.to_string(),
                    params: vec![
                        param("clear_plates", "bool", "true", "Clear plate stack after depositing"),
                        param("overprint_multiply", "f32", "0.95", "Subtractive multiply vs lift blend (0..1)"),
                        param("ink_grain", "f32", "0.0", "Fine ink-film micro-grain amplitude"),
                        param("trapping", "f32", "0.0", "Wet-on-wet trapping efficiency (0 = off; 0.05..1.0 enables trapping)"),
                    ],
                },
                PrimitiveInfo {
                    name: "opaque".to_string(),
                    kind: "deposit".to_string(),
                    shorthand: None,
                    description: "Opaque plastisol/acrylic alpha overprint (later plates cover darker plates underneath) with raised-ink bevel and paper-tooth pinholes.".to_string(),
                    example_json: r#"{"deposit":{"mode":"opaque","ink_thickness":0.35,"light_angle_deg":135,"paper_tooth":0.08}}"#.to_string(),
                    params: vec![
                        param("clear_plates", "bool", "true", "Clear plate stack after depositing"),
                        param("ink_thickness", "f32", "0.35", "Raised ink perimeter bevel strength (0..1)"),
                        param("light_angle_deg", "f32", "135.0", "Directional lighting angle in degrees"),
                        param("paper_tooth", "f32", "0.08", "Paper-tooth texture and micro-pinhole amplitude"),
                    ],
                },
                PrimitiveInfo {
                    name: "deboss_relief".to_string(),
                    kind: "deposit".to_string(),
                    shorthand: None,
                    description: "Translucent ink transfer with platen pressure variation plus physical raking-light deboss indentation and cotton pillow rim.".to_string(),
                    example_json: r#"{"deposit":{"mode":"deboss_relief","depth":0.85,"width_um":165,"light_angle_deg":135,"plate_pressure_var":0.18}}"#.to_string(),
                    params: vec![
                        param("clear_plates", "bool", "true", "Clear plate stack after depositing"),
                        param("depth", "f32", "0.85", "Physical deboss relief depth"),
                        param("width_um", "f32", "165.0", "Bevel/indentation shoulder width in micrometers"),
                        param("light_angle_deg", "f32", "135.0", "Raking light angle in degrees (135 = top-left)"),
                        param("plate_pressure_var", "f32", "0.18", "Broad platen impression pressure variation"),
                    ],
                },
            ],
        },
        PrimitiveGroup {
            stage: "sheet_fx".to_string(),
            description: "Post-deposit physical sheet effects (composable onto any recipe or preset via --append).".to_string(),
            primitives: vec![
                PrimitiveInfo {
                    name: "roller_marks".to_string(),
                    kind: "sheet_fx".to_string(),
                    shorthand: Some("roller_marks".to_string()),
                    description: "Risograph twin vertical feed-roller tire-tread tracks and directional +y wet ink rub-off smudge.".to_string(),
                    example_json: r#"{"roller_marks":{"strength":0.28,"smudge":0.18}}"#.to_string(),
                    params: vec![
                        param("strength", "f32", "0.25", "Rubber feed-roller tire-tread track strength"),
                        param("smudge", "f32", "0.15", "Directional +y wet ink smudge strength"),
                    ],
                },
                PrimitiveInfo {
                    name: "spirit_fade".to_string(),
                    kind: "sheet_fx".to_string(),
                    shorthand: Some("spirit_fade".to_string()),
                    description: "Uneven alcohol spirit-roller fade and progressive margin washout toward sheet paper white.".to_string(),
                    example_json: r#"{"spirit_fade":{"fade":0.32,"edge_washout":0.28}}"#.to_string(),
                    params: vec![
                        param("fade", "f32", "0.32", "Uneven drum moisture fade amplitude"),
                        param("edge_washout", "f32", "0.28", "Progressive margin edge washout strength"),
                    ],
                },
                PrimitiveInfo {
                    name: "thermal_head".to_string(),
                    kind: "sheet_fx".to_string(),
                    shorthand: Some("thermal_head".to_string()),
                    description: "Horizontal thermal printhead heat-banding, vertical dead/hot nozzle streaks, and leuco-dye contrast fade.".to_string(),
                    example_json: r#"{"thermal_head":{"heat_banding":0.2,"nozzle_streaks":0.3,"fade":0.12,"dot_px":2.0}}"#.to_string(),
                    params: vec![
                        param("heat_banding", "f32", "0.18", "Horizontal printhead heat banding + hysteresis"),
                        param("nozzle_streaks", "f32", "0.25", "Vertical dead/weak and hot nozzle streaks"),
                        param("fade", "f32", "0.12", "Leuco-dye contrast fade toward warm taupe"),
                        param("dot_px", "f32", "2.0", "Thermal head dot pitch in pixels"),
                    ],
                },
                PrimitiveInfo {
                    name: "xerox_copy".to_string(),
                    kind: "sheet_fx".to_string(),
                    shorthand: Some("xerox_copy".to_string()),
                    description: "Physically re-copies the current sheet through 1..=6 Xerox photocopy generations onto fresh copy stock with auto paper-white normalization and optional chromatic ghost.".to_string(),
                    example_json: r#"{"xerox_copy":{"generations":2,"contrast":1.65,"color_ghost":0.15}}"#.to_string(),
                    params: vec![
                        param("generations", "u32", "2", "Number of photocopy generations (1..=6)"),
                        param("contrast", "f32", "1.65", "Photoconductor contrast steepness"),
                        param("gamma", "f32", "1.05", "Photoconductor gamma"),
                        param("threshold", "f32", "0.48", "S-curve threshold"),
                        param("midtone_breakup", "f32", "0.42", "Midtone toner breakup noise"),
                        param("toner_mottle", "f32", "0.22", "Electrostatic edge boost and solid hollowing"),
                        param("speckle", "f32", "0.32", "Compounding platen glass dust speckles"),
                        param("streaks", "f32", "0.28", "Vertical corona-wire streaks"),
                        param("border_shadow", "f32", "0.55", "Irregular copier lid border shadow"),
                        param("skew_per_gen_deg", "f32", "0.25", "Per-generation paper feed micro-skew in degrees"),
                        param("toner_color", "[f32; 3]", "[0.06, 0.06, 0.07]", "Xerographic toner sRGB color"),
                        param("color_ghost", "f32", "0.0", "Preserve subtle chromatic hue tint from original sheet (0..1)"),
                        param("paper_color", "Option<[f32; 3]>", "null", "Optional copy paper sRGB color (defaults to crisp off-white bond)"),
                    ],
                },
                PrimitiveInfo {
                    name: "deboss_sheet".to_string(),
                    kind: "sheet_fx".to_string(),
                    shorthand: Some("deboss_sheet".to_string()),
                    description: "Raking-light physical deboss indentation using accumulated relief_mask or auto-derived from ink darkness on the sheet.".to_string(),
                    example_json: r#"{"deboss_sheet":{"depth":0.75,"light_angle_deg":135,"width_um":165}}"#.to_string(),
                    params: vec![
                        param("depth", "f32", "0.75", "Deboss indentation depth"),
                        param("light_angle_deg", "f32", "135.0", "Raking light direction in degrees"),
                        param("width_um", "f32", "165.0", "Bevel shoulder width in micrometers"),
                    ],
                },
                PrimitiveInfo {
                    name: "dye_bleed".to_string(),
                    kind: "sheet_fx".to_string(),
                    shorthand: Some("dye_bleed".to_string()),
                    description: "Sheet-level capillary dye bleed and anisotropic paper-fiber wicking across all colored inks on the sheet.".to_string(),
                    example_json: r#"{"dye_bleed":{"bleed_um":110,"fiber_wick":0.35}}"#.to_string(),
                    params: vec![
                        param("bleed_um", "f32", "110.0", "Capillary bleed radius in micrometers"),
                        param("fiber_wick", "f32", "0.35", "Anisotropic paper-fiber wicking strength"),
                    ],
                },
                PrimitiveInfo {
                    name: "scan".to_string(),
                    kind: "sheet_fx".to_string(),
                    shorthand: Some("scan".to_string()),
                    description: "Flatbed scanner optics, lighting falloff, fold relief shading, sensor noise, optional grayscale collapse, and JPEG roundtrip.".to_string(),
                    example_json: r#"{"scan":{"blur_um":18,"noise":0.005,"skew_deg":0.2}}"#.to_string(),
                    params: vec![
                        param("blur_um", "f32", "18.0", "Scanner optics blur in micrometers"),
                        param("noise", "f32", "0.005", "Luma sensor noise amplitude"),
                        param("noise_px", "f32", "0.7", "Sensor noise correlation radius in pixels"),
                        param("chroma_noise", "f32", "0.20", "Relative chroma noise ratio"),
                        param("skew_deg", "f32", "0.0", "Page skew angle on scanner glass in degrees"),
                        param("lighting_falloff", "f32", "0.04", "Directional illumination falloff + vignette"),
                        param("lighting_angle_deg", "f32", "30.0", "Illumination gradient angle in degrees"),
                        param("edge_shade", "f32", "0.04", "Scanner lid edge shading"),
                        param("jpeg_quality", "i32", "0", "Optional JPEG re-compression quality (0 = off, 1..=100)"),
                        param("grey", "bool", "false", "Collapse final scan to grayscale"),
                    ],
                },
            ],
        },
        PrimitiveGroup {
            stage: "flatten".to_string(),
            description: "Snapshot the current rendered sheet back into active artwork_rgb for multi-stage physical chains (e.g. Riso -> flatten -> Xerox).".to_string(),
            primitives: vec![PrimitiveInfo {
                name: "flatten".to_string(),
                kind: "flatten".to_string(),
                shorthand: Some("flatten".to_string()),
                description: "Snapshots current sheet (sRGB) into artwork_rgb and clears plates and relief_mask so subsequent separate/screen/deposit steps re-process the physical print.".to_string(),
                example_json: r#""flatten""#.to_string(),
                params: vec![],
            }],
        },
    ];

    PrimitiveCatalog {
        version: "1.0".to_string(),
        groups,
    }
}

/// Format a `PrimitiveCatalog` into a clean human-readable reference for CLI output.
pub fn format_primitives_text(catalog: &PrimitiveCatalog) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Composable Print Primitives (v{})\n",
        catalog.version
    ));
    out.push_str("=================================\n\n");

    for group in &catalog.groups {
        out.push_str(&format!(
            "[{}] — {}\n",
            group.stage.to_uppercase(),
            group.description
        ));
        for prim in &group.primitives {
            if let Some(ref sh) = prim.shorthand {
                out.push_str(&format!("  • {} (shorthand: {})\n", prim.name, sh));
            } else {
                out.push_str(&format!("  • {}\n", prim.name));
            }
            out.push_str(&format!("    {}\n", prim.description));
            out.push_str(&format!("    example: {}\n", prim.example_json));
            for p in &prim.params {
                out.push_str(&format!(
                    "      - {:<20} {:<20} default={:<18} {}\n",
                    p.name, p.ty, p.default, p.description
                ));
            }
        }
        out.push('\n');
    }
    out
}
