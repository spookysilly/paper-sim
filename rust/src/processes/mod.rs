//! Multi-process physical print simulation engines:
//! - Enhanced 4-color vintage CMYK offset & Ben-Day comic (`cmyk`)
//! - Multi-drum Risograph stencil & translucent soy-ink overprint (`riso`)
//! - Multi-generation Xerox / photocopy zine (`xerox`)
//! - Physical Letterpress / Woodblock deboss relief & ink squash (`letterpress`)
//! - Opaque Silkscreen / Screenprint posterization & mesh edge (`screenprint`)
//! - Aniline-purple spirit-duplicator Mimeograph / Ditto (`mimeograph`)
//! - 1-bit dithered Direct-Thermal receipt printer (`thermal`)

pub mod cmyk;
pub mod letterpress;
pub mod mimeograph;
pub mod riso;
pub mod screenprint;
pub mod thermal;
pub mod xerox;

use rayon::prelude::*;

use crate::img::{luminance_rgb, resize_cov, resize_gray_lanczos, resize_rgb_lanczos, GrayImg, RgbImg};
use crate::model::{PageArtwork, PressParams};

/// Shared rendering context passed to each print process engine.
pub struct ProcessCtx<'a> {
    pub artwork: &'a PageArtwork,
    pub params: &'a PressParams,
    pub dpi: f32,
    pub ppmm: f32,
    pub scale: f32,
    pub seed: i64,
    pub block: bool,
}

/// Produce a full-resolution `(w, h)` sRGB `[0..1]` composite of `artwork` over white paper.
/// Uses `artwork.source_rgb` directly when present (preserving full RGB color for `--artwork`),
/// otherwise composites `photo`, `spot`, and `line` layers cleanly (for `--spec` layouts).
pub fn composite_artwork_rgb(artwork: &PageArtwork, w: usize, h: usize, scale: f32) -> RgbImg {
    if let Some(ref src) = artwork.source_rgb {
        let mut out = if src.w == w && src.h == h {
            src.clone()
        } else {
            resize_rgb_lanczos(src, w, h)
        };
        out.data.par_iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        return out;
    }

    let mut out = RgbImg::filled(w, h, [1.0, 1.0, 1.0]);

    // 1. Composite continuous-tone photos
    for it in &artwork.photo {
        let [bx, by, bw, bh] = it.box_px;
        let x0 = (bx * scale).round() as isize;
        let y0 = (by * scale).round() as isize;
        let x1 = ((bx + bw) * scale).round() as isize;
        let y1 = ((by + bh) * scale).round() as isize;
        let x0c = x0.max(0) as usize;
        let y0c = y0.max(0) as usize;
        let x1c = x1.min(w as isize).max(0) as usize;
        let y1c = y1.min(h as isize).max(0) as usize;
        if x1c <= x0c || y1c <= y0c {
            continue;
        }
        let target_w = (x1 - x0) as usize;
        let target_h = (y1 - y0) as usize;
        let img = if it.image.w != target_w || it.image.h != target_h {
            resize_rgb_lanczos(&it.image, target_w, target_h)
        } else {
            it.image.clone()
        };
        let alpha = it.alpha.as_ref().map(|a| {
            if a.w != target_w || a.h != target_h {
                resize_gray_lanczos(a, target_w, target_h)
            } else {
                a.clone()
            }
        });
        let sy0 = (y0c as isize - y0) as usize;
        let sx0 = (x0c as isize - x0) as usize;
        let copy_w = x1c - x0c;
        let copy_h = y1c - y0c;
        for dy in 0..copy_h {
            let dst_y = y0c + dy;
            let src_y = sy0 + dy;
            for dx in 0..copy_w {
                let dst_x = x0c + dx;
                let src_x = sx0 + dx;
                let a = alpha
                    .as_ref()
                    .map(|am| am.get(src_x, src_y).clamp(0.0, 1.0))
                    .unwrap_or(1.0);
                if a <= 1e-5 {
                    continue;
                }
                let sp = img.get(src_x, src_y);
                let dp = out.get(dst_x, dst_y);
                let oma = 1.0 - a;
                out.set(
                    dst_x,
                    dst_y,
                    [
                        (dp[0] * oma + sp[0].clamp(0.0, 1.0) * a).clamp(0.0, 1.0),
                        (dp[1] * oma + sp[1].clamp(0.0, 1.0) * a).clamp(0.0, 1.0),
                        (dp[2] * oma + sp[2].clamp(0.0, 1.0) * a).clamp(0.0, 1.0),
                    ],
                );
            }
        }
    }

    // 2. Composite spot and line layers over the canvas
    let default_color = |ink: &str| -> [f32; 3] {
        match ink {
            "C" => [0.0, 0.58, 0.84],
            "M" => [0.84, 0.13, 0.45],
            "Y" => [0.98, 0.86, 0.10],
            "S" => [0.80, 0.18, 0.15],
            _ => [0.04, 0.04, 0.04],
        }
    };

    let mut spot_keys: Vec<&String> = artwork.spot.keys().collect();
    spot_keys.sort();
    let mut line_keys: Vec<&String> = artwork.line.keys().collect();
    line_keys.sort();
    let ordered_layers = spot_keys
        .into_iter()
        .map(|k| (k, &artwork.spot[k]))
        .chain(line_keys.into_iter().map(|k| (k, &artwork.line[k])));

    for (ink, layer) in ordered_layers {
        let cov = if layer.w == w && layer.h == h {
            layer.clone()
        } else {
            resize_cov(layer, w, h)
        };
        let col = artwork
            .spot_colors
            .get(ink)
            .copied()
            .unwrap_or_else(|| default_color(ink));
        out.data
            .par_chunks_exact_mut(3)
            .zip(cov.data.par_iter())
            .for_each(|(px, &c)| {
                let cv = c.clamp(0.0, 1.0);
                if cv > 1e-5 {
                    px[0] *= 1.0 - cv * (1.0 - col[0]);
                    px[1] *= 1.0 - cv * (1.0 - col[1]);
                    px[2] *= 1.0 - cv * (1.0 - col[2]);
                }
            });
    }

    out
}

/// Convert sRGB `[0..1]` artwork to perceptual luminance `[0..1]`.
pub fn artwork_luminance(rgb: &RgbImg) -> GrayImg {
    let data: Vec<f32> = rgb
        .data
        .par_chunks_exact(3)
        .map(|px| luminance_rgb([px[0], px[1], px[2]]).clamp(0.0, 1.0))
        .collect();
    GrayImg {
        w: rgb.w,
        h: rgb.h,
        data,
    }
}

/// Dispatch to the active custom print process engine.
pub fn render_process(paper_lin: RgbImg, ctx: &ProcessCtx<'_>, notes: &mut Vec<String>) -> RgbImg {
    match ctx.params.active_process_name() {
        Some("riso") => riso::render(paper_lin, ctx, notes),
        Some("xerox") => xerox::render(paper_lin, ctx, notes),
        Some("letterpress") => letterpress::render(paper_lin, ctx, notes),
        Some("screenprint") => screenprint::render(paper_lin, ctx, notes),
        Some("mimeograph") => mimeograph::render(paper_lin, ctx, notes),
        Some("thermal") => thermal::render(paper_lin, ctx, notes),
        Some("cmyk") => cmyk::render(paper_lin, ctx, notes),
        _ => paper_lin,
    }
}
