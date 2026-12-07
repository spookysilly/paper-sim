//! Core image buffers, deterministic RNG, color math, filtering, morphology,
//! distance transforms, resampling, raster drawing, and image/NPZ I/O.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use image::{DynamicImage, GrayImage, ImageFormat, RgbImage};
use jpeg_encoder::{ColorType as JpegColorType, Encoder as JpegEncoder, SamplingFactor};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Poisson, StandardNormal};
use rayon::prelude::*;

// ============================================================================
// 1. Image Buffers
// ============================================================================

#[derive(Clone, Debug)]
pub struct GrayImg {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>, // row-major, len == w * h
}

#[derive(Clone, Debug)]
pub struct RgbImg {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>, // row-major interleaved RGB, len == w * h * 3
}

impl GrayImg {
    pub fn zeros(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h],
        }
    }

    pub fn filled(w: usize, h: usize, val: f32) -> Self {
        Self {
            w,
            h,
            data: vec![val; w * h],
        }
    }

    pub fn from_vec(w: usize, h: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            data.len(),
            w * h,
            "GrayImg::from_vec length mismatch: got {}, expected {} * {} = {}",
            data.len(),
            w,
            h,
            w * h
        );
        Self { w, h, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }

    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize) -> f32 {
        if self.w == 0 || self.h == 0 {
            return 0.0;
        }
        let cx = x.clamp(0, (self.w - 1) as isize) as usize;
        let cy = y.clamp(0, (self.h - 1) as isize) as usize;
        self.data[cy * self.w + cx]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: f32) {
        self.data[y * self.w + x] = v;
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[f32] {
        let start = y * self.w;
        &self.data[start..start + self.w]
    }

    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        let start = y * self.w;
        &mut self.data[start..start + self.w]
    }

    pub fn min(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        if self.data.len() >= 8192 {
            self.data
                .par_iter()
                .copied()
                .reduce(|| f32::INFINITY, f32::min)
        } else {
            self.data.iter().copied().fold(f32::INFINITY, f32::min)
        }
    }

    pub fn max(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        if self.data.len() >= 8192 {
            self.data
                .par_iter()
                .copied()
                .reduce(|| f32::NEG_INFINITY, f32::max)
        } else {
            self.data.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        }
    }

    pub fn mean(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let sum: f64 = if self.data.len() >= 8192 && self.w > 0 {
            let row_sums: Vec<f64> = self
                .data
                .par_chunks(self.w)
                .map(|row| row.iter().map(|&v| v as f64).sum())
                .collect();
            row_sums.into_iter().sum()
        } else {
            self.data.iter().map(|&v| v as f64).sum()
        };
        (sum / self.data.len() as f64) as f32
    }

    pub fn std(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        // Single-pass shifted (sum, sum2) for numerical stability and half the memory traffic
        let v0 = self.data[0] as f64;
        let (sum, sum2) = if self.data.len() >= 8192 && self.w > 0 {
            let row_sums: Vec<(f64, f64)> = self
                .data
                .par_chunks(self.w)
                .map(|row| {
                    let mut s = 0.0_f64;
                    let mut s2 = 0.0_f64;
                    for &v in row {
                        let d = v as f64 - v0;
                        s += d;
                        s2 += d * d;
                    }
                    (s, s2)
                })
                .collect();
            row_sums
                .into_iter()
                .fold((0.0_f64, 0.0_f64), |(a1, a2), (b1, b2)| (a1 + b1, a2 + b2))
        } else {
            self.data.iter().fold((0.0_f64, 0.0_f64), |(s, s2), &v| {
                let d = v as f64 - v0;
                (s + d, s2 + d * d)
            })
        };
        let inv_n = 1.0 / self.data.len() as f64;
        let mean_d = sum * inv_n;
        let var = (sum2 * inv_n - mean_d * mean_d).max(0.0);
        var.sqrt() as f32
    }

    pub fn any_nonzero(&self) -> bool {
        self.data.iter().any(|&v| v != 0.0)
    }
}

impl RgbImg {
    pub fn zeros(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h * 3],
        }
    }

    pub fn filled(w: usize, h: usize, val: [f32; 3]) -> Self {
        let n = w * h;
        let mut data = vec![0.0f32; n * 3];
        if n >= 4096 {
            data.par_chunks_exact_mut(3).for_each(|px| {
                px.copy_from_slice(&val);
            });
        } else {
            for px in data.chunks_exact_mut(3) {
                px.copy_from_slice(&val);
            }
        }
        Self { w, h, data }
    }

    pub fn from_vec(w: usize, h: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            data.len(),
            w * h * 3,
            "RgbImg::from_vec length mismatch: got {}, expected {} * {} * 3 = {}",
            data.len(),
            w,
            h,
            w * h * 3
        );
        Self { w, h, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [f32; 3] {
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, rgb: [f32; 3]) {
        let i = (y * self.w + x) * 3;
        self.data[i] = rgb[0];
        self.data[i + 1] = rgb[1];
        self.data[i + 2] = rgb[2];
    }

    pub fn channel(&self, c: usize) -> GrayImg {
        assert!(c < 3, "RgbImg::channel index out of range: {}", c);
        let n = self.w * self.h;
        let mut out = vec![0.0f32; n];
        if n >= 4096 {
            out.par_iter_mut()
                .zip(self.data.par_chunks_exact(3))
                .for_each(|(dst, px)| {
                    *dst = px[c];
                });
        } else {
            for (dst, px) in out.iter_mut().zip(self.data.chunks_exact(3)) {
                *dst = px[c];
            }
        }
        GrayImg {
            w: self.w,
            h: self.h,
            data: out,
        }
    }

    pub fn from_channels(r: &GrayImg, g: &GrayImg, b: &GrayImg) -> Self {
        assert_eq!((r.w, r.h), (g.w, g.h), "R and G channel dimension mismatch");
        assert_eq!((r.w, r.h), (b.w, b.h), "R and B channel dimension mismatch");
        let n = r.w * r.h;
        let mut data = vec![0.0f32; n * 3];
        if n >= 4096 {
            data.par_chunks_exact_mut(3)
                .enumerate()
                .for_each(|(i, px)| {
                    px[0] = r.data[i];
                    px[1] = g.data[i];
                    px[2] = b.data[i];
                });
        } else {
            for (i, px) in data.chunks_exact_mut(3).enumerate() {
                px[0] = r.data[i];
                px[1] = g.data[i];
                px[2] = b.data[i];
            }
        }
        Self {
            w: r.w,
            h: r.h,
            data,
        }
    }
}

// ============================================================================
// 2. Deterministic RNG
// ============================================================================

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn rng_for(seed: i64, stage: &str) -> ChaCha8Rng {
    let s = (seed & 0x7FFF_FFFF) as u64;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, &b) in stage.as_bytes().iter().enumerate() {
        h ^= (b as u64).wrapping_mul((i as u64) + 1);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    let mut state = s ^ h.rotate_left(17) ^ 0x517c_c1b7_2722_0a95;
    let mut key = [0u8; 32];
    for chunk in key.chunks_exact_mut(8) {
        state = splitmix64(state ^ s.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        chunk.copy_from_slice(&state.to_le_bytes());
    }
    ChaCha8Rng::from_seed(key)
}

#[inline]
pub fn rand_normal(rng: &mut impl Rng) -> f32 {
    StandardNormal.sample(rng)
}

pub fn rand_poisson(rng: &mut impl Rng, lambda: f64) -> usize {
    if !lambda.is_finite() || lambda <= 0.0 {
        return 0;
    }
    if lambda > 1.0e7 {
        let z: f64 = StandardNormal.sample(rng);
        let v = (lambda + lambda.sqrt() * z).round();
        return if v <= 0.0 { 0 } else { v as usize };
    }
    match Poisson::new(lambda) {
        Ok(dist) => {
            let v: f64 = dist.sample(rng);
            if v <= 0.0 {
                0
            } else {
                v.round() as usize
            }
        }
        Err(_) => 0,
    }
}

// ============================================================================
// 3. Color & Math
// ============================================================================

#[inline]
pub fn srgb_to_linear_val(v: f32) -> f32 {
    let a = v.clamp(0.0, 1.0);
    if a <= 0.04045 {
        a / 12.92
    } else {
        ((a + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_val(v: f32) -> f32 {
    let a = v.clamp(0.0, 1.0);
    if a <= 0.0031308 {
        a * 12.92
    } else {
        1.055 * a.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn srgb_to_linear_rgb(c: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_val(c[0]),
        srgb_to_linear_val(c[1]),
        srgb_to_linear_val(c[2]),
    ]
}

#[inline]
pub fn linear_to_srgb_rgb(c: [f32; 3]) -> [f32; 3] {
    [
        linear_to_srgb_val(c[0]),
        linear_to_srgb_val(c[1]),
        linear_to_srgb_val(c[2]),
    ]
}

pub fn srgb_to_linear_img(img: &RgbImg) -> RgbImg {
    let data: Vec<f32> = img
        .data
        .par_iter()
        .map(|&v| srgb_to_linear_val(v))
        .collect();
    RgbImg {
        w: img.w,
        h: img.h,
        data,
    }
}

pub fn linear_to_srgb_img(img: &RgbImg) -> RgbImg {
    let data: Vec<f32> = img
        .data
        .par_iter()
        .map(|&v| linear_to_srgb_val(v))
        .collect();
    RgbImg {
        w: img.w,
        h: img.h,
        data,
    }
}

#[inline]
pub fn luminance_rgb(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

pub fn luminance_img(img: &RgbImg) -> GrayImg {
    let data: Vec<f32> = img
        .data
        .par_chunks_exact(3)
        .map(|px| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2])
        .collect();
    GrayImg {
        w: img.w,
        h: img.h,
        data,
    }
}

/// CIE Lab conversion for D65 sRGB input in `0..=1`.
pub fn rgb_to_lab(rgb: [f64; 3]) -> [f64; 3] {
    let lin = [
        if rgb[0] <= 0.04045 {
            rgb[0] / 12.92
        } else {
            ((rgb[0].clamp(0.0, 1.0) + 0.055) / 1.055).powf(2.4)
        },
        if rgb[1] <= 0.04045 {
            rgb[1] / 12.92
        } else {
            ((rgb[1].clamp(0.0, 1.0) + 0.055) / 1.055).powf(2.4)
        },
        if rgb[2] <= 0.04045 {
            rgb[2] / 12.92
        } else {
            ((rgb[2].clamp(0.0, 1.0) + 0.055) / 1.055).powf(2.4)
        },
    ];
    let x = (0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]) / 0.95047;
    let y = (0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2]) / 1.0;
    let z = (0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]) / 1.08883;

    let eps = (6.0_f64 / 29.0).powi(3);
    let denom = 3.0 * (6.0_f64 / 29.0).powi(2);
    let f = |t: f64| {
        if t > eps {
            t.cbrt()
        } else {
            t / denom + 4.0 / 29.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIEDE2000 colour difference between two CIE Lab triples.
pub fn delta_e2000(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);

    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let cb = (c1 + c2) * 0.5;
    let pow25_7 = 25.0_f64.powi(7);
    let cb7 = cb.powi(7);
    let g = 0.5 * (1.0 - (cb7 / (cb7 + pow25_7)).sqrt());

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = a1p.hypot(b1);
    let c2p = a2p.hypot(b2);
    let h1p = b1.atan2(a1p).to_degrees().rem_euclid(360.0);
    let h2p = b2.atan2(a2p).to_degrees().rem_euclid(360.0);

    let dlp = l2 - l1;
    let dcp = c2p - c1p;
    let mut dhp = h2p - h1p;
    if dhp > 180.0 {
        dhp -= 360.0;
    } else if dhp < -180.0 {
        dhp += 360.0;
    }
    if c1p * c2p == 0.0 {
        dhp = 0.0;
    }
    let dhp_big = 2.0 * (c1p * c2p).sqrt() * (dhp * 0.5).to_radians().sin();

    let lbp = (l1 + l2) * 0.5;
    let cbp = (c1p + c2p) * 0.5;
    let hbp = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() > 180.0 {
        (h1p + h2p + 360.0) * 0.5
    } else {
        (h1p + h2p) * 0.5
    };

    let t = 1.0 - 0.17 * (hbp - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hbp).to_radians().cos()
        + 0.32 * (3.0 * hbp + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hbp - 63.0).to_radians().cos();
    let dth = 30.0 * (-((hbp - 275.0) / 25.0).powi(2)).exp();
    let cbp7 = cbp.powi(7);
    let rc = 2.0 * (cbp7 / (cbp7 + pow25_7)).sqrt();
    let lbp50 = lbp - 50.0;
    let sl = 1.0 + 0.015 * lbp50 * lbp50 / (20.0 + lbp50 * lbp50).sqrt();
    let sc = 1.0 + 0.045 * cbp;
    let sh = 1.0 + 0.015 * cbp * t;
    let rt = -(2.0 * dth).to_radians().sin() * rc;

    let dl = dlp / sl;
    let dc = dcp / sc;
    let dh = dhp_big / sh;
    (dl * dl + dc * dc + dh * dh + rt * dc * dh)
        .max(0.0)
        .sqrt()
}

/// Complementary error function `erfc(z)` for `z >= 0` using Abramowitz & Stegun 7.1.26
/// (max absolute error < 1.5e-7; preserves exponential tail decay).
#[inline]
fn erfc_nonneg(z: f64) -> f64 {
    if z > 27.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    poly * (-z * z).exp()
}

/// Standard normal CDF `0.5 * erfc(-x / sqrt(2))`, accurate to `< 1e-7`.
#[inline]
pub fn ndtr(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let xd = x as f64;
    let z = xd.abs() * std::f64::consts::FRAC_1_SQRT_2;
    let res = if xd >= 0.0 {
        1.0 - 0.5 * erfc_nonneg(z)
    } else {
        0.5 * erfc_nonneg(z)
    };
    res as f32
}

/// Inverse standard normal CDF via Peter Acklam's rational approximation (accurate to `< 1.15e-9`).
pub fn ndtri(p: f64) -> f64 {
    if p.is_nan() {
        return f64::NAN;
    }
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.38357751867269e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

// ============================================================================
// 4. Filtering & Convolutions
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BorderMode {
    Reflect,
    Wrap,
    Nearest,
    Constant(f32),
}

#[inline]
fn reflect_index(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let p = (2 * n) as isize;
    let m = i.rem_euclid(p) as usize;
    if m < n {
        m
    } else {
        2 * n - 1 - m
    }
}

#[inline]
fn wrap_index(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    i.rem_euclid(n as isize) as usize
}

#[inline]
fn clamp_index(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    i.clamp(0, (n - 1) as isize) as usize
}

#[inline]
fn map_index(i: isize, n: usize, mode: BorderMode) -> Option<usize> {
    if i >= 0 && (i as usize) < n {
        return Some(i as usize);
    }
    match mode {
        BorderMode::Reflect => Some(reflect_index(i, n)),
        BorderMode::Wrap => Some(wrap_index(i, n)),
        BorderMode::Nearest => Some(clamp_index(i, n)),
        BorderMode::Constant(_) => None,
    }
}

#[inline]
fn sample_1d(slice: &[f32], i: isize, mode: BorderMode) -> f32 {
    match map_index(i, slice.len(), mode) {
        Some(idx) => slice[idx],
        None => match mode {
            BorderMode::Constant(c) => c,
            _ => unreachable!(),
        },
    }
}

fn gaussian_kernel_1d(sigma: f32, truncate: f32) -> Vec<f32> {
    let radius = (truncate * sigma + 0.5) as usize;
    if radius == 0 {
        return vec![1.0];
    }
    let len = 2 * radius + 1;
    let inv2s2 = -0.5_f64 / ((sigma as f64) * (sigma as f64));
    let mut k = vec![0.0_f64; len];
    let mut sum = 0.0_f64;
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - radius as isize) as f64;
        let w = (d * d * inv2s2).exp();
        *slot = w;
        sum += w;
    }
    k.into_iter().map(|w| (w / sum) as f32).collect()
}

fn convolve_1d_into(src: &[f32], dst: &mut [f32], kernel: &[f32], mode: BorderMode) {
    let n = src.len();
    debug_assert_eq!(dst.len(), n);
    let r = kernel.len() / 2;
    if n == 0 {
        return;
    }
    if r == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let left_end = r.min(n);
    for (i, slot) in dst[..left_end].iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (ki, &kw) in kernel.iter().enumerate() {
            let idx = i as isize + ki as isize - r as isize;
            acc += kw * sample_1d(src, idx, mode);
        }
        *slot = acc;
    }
    if n > 2 * r {
        let dst_mid = &mut dst[r..(n - r)];
        let is_sym = kernel.len() == 2 * r + 1 && (0..r).all(|d| kernel[d] == kernel[2 * r - d]);
        if is_sym {
            let kc = kernel[r];
            for (d_val, &s_val) in dst_mid.iter_mut().zip(&src[r..(n - r)]) {
                *d_val = kc * s_val;
            }
            for d in 1..=r {
                let kw = kernel[r - d];
                let left = &src[(r - d)..(n - r - d)];
                let right = &src[(r + d)..(n - r + d)];
                for ((d_val, &sl), &sr) in dst_mid.iter_mut().zip(left).zip(right) {
                    *d_val += kw * (sl + sr);
                }
            }
        } else {
            dst_mid.fill(0.0);
            for (ki, &kw) in kernel.iter().enumerate() {
                let slice = &src[ki..(ki + n - 2 * r)];
                for (d_val, &s_val) in dst_mid.iter_mut().zip(slice) {
                    *d_val += kw * s_val;
                }
            }
        }
    }
    let right_start = n.saturating_sub(r).max(left_end);
    for (off, slot) in dst[right_start..n].iter_mut().enumerate() {
        let i = right_start + off;
        let mut acc = 0.0f32;
        for (ki, &kw) in kernel.iter().enumerate() {
            let idx = i as isize + ki as isize - r as isize;
            acc += kw * sample_1d(src, idx, mode);
        }
        *slot = acc;
    }
}

pub fn gaussian_filter_1d(data: &[f32], sigma: f32, mode: BorderMode) -> Vec<f32> {
    if data.is_empty() || sigma <= 1e-4 {
        return data.to_vec();
    }
    let kernel = gaussian_kernel_1d(sigma, 4.0);
    let mut out = vec![0.0f32; data.len()];
    convolve_1d_into(data, &mut out, &kernel, mode);
    out
}

pub fn gaussian_filter_gray(
    img: &GrayImg,
    sigma_y: f32,
    sigma_x: f32,
    mode: BorderMode,
) -> GrayImg {
    if img.w == 0 || img.h == 0 || (sigma_y <= 1e-4 && sigma_x <= 1e-4) {
        return img.clone();
    }
    let w = img.w;
    let h = img.h;

    // Horizontal pass
    let horiz = if sigma_x > 1e-4 {
        let kx = gaussian_kernel_1d(sigma_x, 4.0);
        let mut tmp = vec![0.0f32; w * h];
        tmp.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &img.data[y * w..(y + 1) * w];
                convolve_1d_into(src_row, dst_row, &kx, mode);
            });
        tmp
    } else {
        img.data.clone()
    };

    if sigma_y <= 1e-4 {
        return GrayImg { w, h, data: horiz };
    }

    // Vertical pass: row-parallel unit-stride multiply-add for cache locality & SIMD
    let ky = gaussian_kernel_1d(sigma_y, 4.0);
    let ry = ky.len() / 2;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            for (ki, &kw) in ky.iter().enumerate() {
                let sy = y as isize + ki as isize - ry as isize;
                match map_index(sy, h, mode) {
                    Some(row_idx) => {
                        let src_row = &horiz[row_idx * w..(row_idx + 1) * w];
                        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                            *d += kw * s;
                        }
                    }
                    None => {
                        if let BorderMode::Constant(c) = mode {
                            if c != 0.0 {
                                let add = kw * c;
                                for d in dst_row.iter_mut() {
                                    *d += add;
                                }
                            }
                        }
                    }
                }
            }
        });

    GrayImg { w, h, data: out }
}

pub fn gaussian_filter_rgb(
    img: &RgbImg,
    sigma_y: f32,
    sigma_x: f32,
    mode: BorderMode,
) -> RgbImg {
    if img.w == 0 || img.h == 0 || (sigma_y <= 1e-4 && sigma_x <= 1e-4) {
        return img.clone();
    }
    let w = img.w;
    let h = img.h;
    let stride = w * 3;

    // Horizontal pass on interleaved RGB rows
    let horiz = if sigma_x > 1e-4 {
        let kx = gaussian_kernel_1d(sigma_x, 4.0);
        let rx = kx.len() / 2;
        let mut tmp = vec![0.0f32; stride * h];
        tmp.par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &img.data[y * stride..(y + 1) * stride];
                let left_end = rx.min(w);
                for x in 0..left_end {
                    let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                    for (ki, &kw) in kx.iter().enumerate() {
                        let ix = x as isize + ki as isize - rx as isize;
                        match map_index(ix, w, mode) {
                            Some(sx) => {
                                let p = sx * 3;
                                r += kw * src_row[p];
                                g += kw * src_row[p + 1];
                                b += kw * src_row[p + 2];
                            }
                            None => {
                                if let BorderMode::Constant(c) = mode {
                                    let add = kw * c;
                                    r += add;
                                    g += add;
                                    b += add;
                                }
                            }
                        }
                    }
                    let dp = x * 3;
                    dst_row[dp] = r;
                    dst_row[dp + 1] = g;
                    dst_row[dp + 2] = b;
                }
                if w > 2 * rx {
                    for x in rx..(w - rx) {
                        let base = x - rx;
                        let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                        for (ki, &kw) in kx.iter().enumerate() {
                            let p = (base + ki) * 3;
                            r += kw * src_row[p];
                            g += kw * src_row[p + 1];
                            b += kw * src_row[p + 2];
                        }
                        let dp = x * 3;
                        dst_row[dp] = r;
                        dst_row[dp + 1] = g;
                        dst_row[dp + 2] = b;
                    }
                }
                let right_start = w.saturating_sub(rx).max(left_end);
                for x in right_start..w {
                    let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                    for (ki, &kw) in kx.iter().enumerate() {
                        let ix = x as isize + ki as isize - rx as isize;
                        match map_index(ix, w, mode) {
                            Some(sx) => {
                                let p = sx * 3;
                                r += kw * src_row[p];
                                g += kw * src_row[p + 1];
                                b += kw * src_row[p + 2];
                            }
                            None => {
                                if let BorderMode::Constant(c) = mode {
                                    let add = kw * c;
                                    r += add;
                                    g += add;
                                    b += add;
                                }
                            }
                        }
                    }
                    let dp = x * 3;
                    dst_row[dp] = r;
                    dst_row[dp + 1] = g;
                    dst_row[dp + 2] = b;
                }
            });
        tmp
    } else {
        img.data.clone()
    };

    if sigma_y <= 1e-4 {
        return RgbImg { w, h, data: horiz };
    }

    // Vertical pass: row-parallel across stride floats
    let ky = gaussian_kernel_1d(sigma_y, 4.0);
    let ry = ky.len() / 2;
    let mut out = vec![0.0f32; stride * h];
    out.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(y, dst_row)| {
            for (ki, &kw) in ky.iter().enumerate() {
                let sy = y as isize + ki as isize - ry as isize;
                match map_index(sy, h, mode) {
                    Some(row_idx) => {
                        let src_row = &horiz[row_idx * stride..(row_idx + 1) * stride];
                        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                            *d += kw * s;
                        }
                    }
                    None => {
                        if let BorderMode::Constant(c) = mode {
                            if c != 0.0 {
                                let add = kw * c;
                                for d in dst_row.iter_mut() {
                                    *d += add;
                                }
                            }
                        }
                    }
                }
            }
        });

    RgbImg { w, h, data: out }
}

/// True 2D 32x32 cache-blocked parallel transpose: `(h x w)` -> `(w x h)`.
fn transpose_tiled<T: Copy + Default + Send + Sync>(src: &[T], w: usize, h: usize) -> Vec<T> {
    const TILE: usize = 32;
    let mut dst = vec![T::default(); w * h];
    if w == 0 || h == 0 {
        return dst;
    }
    dst.par_chunks_mut(TILE * h)
        .enumerate()
        .for_each(|(bx, dst_strip)| {
            let x0 = bx * TILE;
            let dx_len = (w - x0).min(TILE);
            let mut tile = [[T::default(); TILE]; TILE];
            let mut y0 = 0;
            while y0 < h {
                let dy_len = (h - y0).min(TILE);
                for dy in 0..dy_len {
                    let srow = &src[(y0 + dy) * w + x0..(y0 + dy) * w + x0 + dx_len];
                    for (dx, &val) in srow.iter().enumerate() {
                        tile[dx][dy] = val;
                    }
                }
                for (dx, trow) in tile.iter().take(dx_len).enumerate() {
                    dst_strip[dx * h + y0..dx * h + y0 + dy_len].copy_from_slice(&trow[..dy_len]);
                }
                y0 += TILE;
            }
        });
    dst
}

fn transpose_f32(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    transpose_tiled(src, w, h)
}

fn uniform_1d_reflect(src: &[f32], dst: &mut [f32], size: usize) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let left = (size / 2) as isize;
    let right = (size - 1 - (size / 2)) as isize;
    let inv = 1.0_f64 / (size as f64);

    let mut sum = 0.0_f64;
    for k in -left..=right {
        sum += src[reflect_index(k, n)] as f64;
    }
    dst[0] = (sum * inv) as f32;
    for i in 0..(n - 1) {
        let out_idx = reflect_index(i as isize - left, n);
        let in_idx = reflect_index(i as isize + right + 1, n);
        sum += src[in_idx] as f64 - src[out_idx] as f64;
        dst[i + 1] = (sum * inv) as f32;
    }
}

pub fn uniform_filter_gray(img: &GrayImg, size: usize) -> GrayImg {
    if size <= 1 || img.w == 0 || img.h == 0 {
        return img.clone();
    }
    let w = img.w;
    let h = img.h;

    let mut horiz = vec![0.0f32; w * h];
    horiz
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            uniform_1d_reflect(&img.data[y * w..(y + 1) * w], dst_row, size);
        });

    let trans = transpose_f32(&horiz, w, h);
    let mut trans_out = vec![0.0f32; w * h];
    trans_out
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst_col)| {
            uniform_1d_reflect(&trans[x * h..(x + 1) * h], dst_col, size);
        });

    let out = transpose_f32(&trans_out, h, w);
    GrayImg { w, h, data: out }
}

fn minmax_1d_reflect(src: &[f32], dst: &mut [f32], size: usize, is_max: bool) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let left = (size / 2) as isize;
    let total = n + size - 1;
    let mut dq: VecDeque<(usize, f32)> = VecDeque::with_capacity(size + 1);

    for k in 0..total {
        let val = src[reflect_index(k as isize - left, n)];
        if is_max {
            while let Some(&(_, back)) = dq.back() {
                if back <= val {
                    dq.pop_back();
                } else {
                    break;
                }
            }
        } else {
            while let Some(&(_, back)) = dq.back() {
                if back >= val {
                    dq.pop_back();
                } else {
                    break;
                }
            }
        }
        dq.push_back((k, val));
        if k + 1 >= size {
            let win_start = k + 1 - size;
            while let Some(&(idx, _)) = dq.front() {
                if idx < win_start {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            dst[win_start] = dq.front().unwrap().1;
        }
    }
}

#[inline]
fn combine_ext(a: f32, b: f32, is_max: bool) -> f32 {
    if is_max {
        a.max(b)
    } else {
        a.min(b)
    }
}

/// Fast transpose-free, deque-free 3x3 reflect-border min/max filter.
fn minmax_filter_gray_3x3(img: &GrayImg, is_max: bool) -> GrayImg {
    let w = img.w;
    let h = img.h;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each_init(
            || vec![0.0f32; w],
            |row_buf, (y, dst_row)| {
                let y0 = reflect_index(y as isize - 1, h);
                let y2 = reflect_index(y as isize + 1, h);
                let r0 = &img.data[y0 * w..(y0 + 1) * w];
                let r1 = &img.data[y * w..(y + 1) * w];
                let r2 = &img.data[y2 * w..(y2 + 1) * w];

                if is_max {
                    for x in 0..w {
                        row_buf[x] = r0[x].max(r1[x]).max(r2[x]);
                    }
                    if w == 1 {
                        dst_row[0] = row_buf[0];
                    } else {
                        dst_row[0] = row_buf[0].max(row_buf[1]);
                        for x in 1..(w - 1) {
                            dst_row[x] = row_buf[x - 1].max(row_buf[x]).max(row_buf[x + 1]);
                        }
                        dst_row[w - 1] = row_buf[w - 2].max(row_buf[w - 1]);
                    }
                } else {
                    for x in 0..w {
                        row_buf[x] = r0[x].min(r1[x]).min(r2[x]);
                    }
                    if w == 1 {
                        dst_row[0] = row_buf[0];
                    } else {
                        dst_row[0] = row_buf[0].min(row_buf[1]);
                        for x in 1..(w - 1) {
                            dst_row[x] = row_buf[x - 1].min(row_buf[x]).min(row_buf[x + 1]);
                        }
                        dst_row[w - 1] = row_buf[w - 2].min(row_buf[w - 1]);
                    }
                }
            },
        );
    GrayImg { w, h, data: out }
}

/// Fast transpose-free, deque-free 5x5 reflect-border min/max filter.
fn minmax_filter_gray_5x5(img: &GrayImg, is_max: bool) -> GrayImg {
    let w = img.w;
    let h = img.h;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each_init(
            || vec![0.0f32; w],
            |row_buf, (y, dst_row)| {
                let y0 = reflect_index(y as isize - 2, h);
                let y1 = reflect_index(y as isize - 1, h);
                let y3 = reflect_index(y as isize + 1, h);
                let y4 = reflect_index(y as isize + 2, h);
                let r0 = &img.data[y0 * w..(y0 + 1) * w];
                let r1 = &img.data[y1 * w..(y1 + 1) * w];
                let r2 = &img.data[y * w..(y + 1) * w];
                let r3 = &img.data[y3 * w..(y3 + 1) * w];
                let r4 = &img.data[y4 * w..(y4 + 1) * w];

                if is_max {
                    for x in 0..w {
                        row_buf[x] = r0[x].max(r1[x]).max(r2[x]).max(r3[x]).max(r4[x]);
                    }
                } else {
                    for x in 0..w {
                        row_buf[x] = r0[x].min(r1[x]).min(r2[x]).min(r3[x]).min(r4[x]);
                    }
                }

                if w < 5 {
                    for (x, slot) in dst_row.iter_mut().enumerate() {
                        let mut acc = row_buf[reflect_index(x as isize - 2, w)];
                        for dx in -1..=2isize {
                            acc = combine_ext(acc, row_buf[reflect_index(x as isize + dx, w)], is_max);
                        }
                        *slot = acc;
                    }
                } else if is_max {
                    // x = 0: reflect(-2)=-2->1, reflect(-1)->0, 0, 1, 2 => max(0, 1, 2)
                    dst_row[0] = row_buf[0].max(row_buf[1]).max(row_buf[2]);
                    // x = 1: reflect(-1)->0, 0, 1, 2, 3 => max(0, 1, 2, 3)
                    dst_row[1] = row_buf[0].max(row_buf[1]).max(row_buf[2]).max(row_buf[3]);
                    for x in 2..(w - 2) {
                        dst_row[x] = row_buf[x - 2]
                            .max(row_buf[x - 1])
                            .max(row_buf[x])
                            .max(row_buf[x + 1])
                            .max(row_buf[x + 2]);
                    }
                    dst_row[w - 2] = row_buf[w - 4]
                        .max(row_buf[w - 3])
                        .max(row_buf[w - 2])
                        .max(row_buf[w - 1]);
                    dst_row[w - 1] = row_buf[w - 3].max(row_buf[w - 2]).max(row_buf[w - 1]);
                } else {
                    dst_row[0] = row_buf[0].min(row_buf[1]).min(row_buf[2]);
                    dst_row[1] = row_buf[0].min(row_buf[1]).min(row_buf[2]).min(row_buf[3]);
                    for x in 2..(w - 2) {
                        dst_row[x] = row_buf[x - 2]
                            .min(row_buf[x - 1])
                            .min(row_buf[x])
                            .min(row_buf[x + 1])
                            .min(row_buf[x + 2]);
                    }
                    dst_row[w - 2] = row_buf[w - 4]
                        .min(row_buf[w - 3])
                        .min(row_buf[w - 2])
                        .min(row_buf[w - 1]);
                    dst_row[w - 1] = row_buf[w - 3].min(row_buf[w - 2]).min(row_buf[w - 1]);
                }
            },
        );
    GrayImg { w, h, data: out }
}

fn minmax_filter_gray(img: &GrayImg, size: usize, is_max: bool) -> GrayImg {
    if size <= 1 || img.w == 0 || img.h == 0 {
        return img.clone();
    }
    if size == 3 {
        return minmax_filter_gray_3x3(img, is_max);
    }
    if size == 5 {
        return minmax_filter_gray_5x5(img, is_max);
    }
    let w = img.w;
    let h = img.h;

    let mut horiz = vec![0.0f32; w * h];
    horiz
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            minmax_1d_reflect(&img.data[y * w..(y + 1) * w], dst_row, size, is_max);
        });

    let trans = transpose_f32(&horiz, w, h);
    let mut trans_out = vec![0.0f32; w * h];
    trans_out
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst_col)| {
            minmax_1d_reflect(&trans[x * h..(x + 1) * h], dst_col, size, is_max);
        });

    let out = transpose_f32(&trans_out, h, w);
    GrayImg { w, h, data: out }
}

pub fn min_filter_gray(img: &GrayImg, size: usize) -> GrayImg {
    minmax_filter_gray(img, size, false)
}

pub fn max_filter_gray(img: &GrayImg, size: usize) -> GrayImg {
    minmax_filter_gray(img, size, true)
}

pub fn median_filter_gray(img: &GrayImg, size: usize) -> GrayImg {
    if size <= 1 || img.w == 0 || img.h == 0 {
        return img.clone();
    }
    let w = img.w;
    let h = img.h;
    // Fall back to uniform filter for huge images with large kernels
    if w * h >= 4_000_000 && size > 9 {
        return uniform_filter_gray(img, size);
    }

    let left = (size / 2) as isize;
    let right = (size - 1 - (size / 2)) as isize;
    let n_elem = size * size;
    let mid = n_elem / 2;

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let mut buf = vec![0.0f32; n_elem];
            for (x, slot) in dst_row.iter_mut().enumerate() {
                let mut idx = 0;
                for dy in -left..=right {
                    let sy = reflect_index(y as isize + dy, h);
                    let srow = &img.data[sy * w..(sy + 1) * w];
                    for dx in -left..=right {
                        let sx = reflect_index(x as isize + dx, w);
                        buf[idx] = srow[sx];
                        idx += 1;
                    }
                }
                let (_, med, _) = buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                if n_elem % 2 == 1 {
                    *slot = *med;
                } else {
                    let m_hi = *med;
                    let m_lo = buf[..mid]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    *slot = 0.5 * (m_lo + m_hi);
                }
            }
        });

    GrayImg { w, h, data: out }
}

/// Returns `(gy, gx)` matching `scipy.ndimage.sobel(img, 0)` and `sobel(img, 1)` (reflect border).
pub fn sobel_gray(img: &GrayImg) -> (GrayImg, GrayImg) {
    let w = img.w;
    let h = img.h;
    if w == 0 || h == 0 {
        return (GrayImg::zeros(w, h), GrayImg::zeros(w, h));
    }

    let mut gy = vec![0.0f32; w * h];
    let mut gx = vec![0.0f32; w * h];

    gy.par_chunks_exact_mut(w)
        .zip(gx.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (gy_row, gx_row))| {
            let ym1 = reflect_index(y as isize - 1, h);
            let yp1 = reflect_index(y as isize + 1, h);
            let r_top = &img.data[ym1 * w..(ym1 + 1) * w];
            let r_mid = &img.data[y * w..(y + 1) * w];
            let r_bot = &img.data[yp1 * w..(yp1 + 1) * w];

            for x in 0..w {
                let xm1 = reflect_index(x as isize - 1, w);
                let xp1 = reflect_index(x as isize + 1, w);

                let tl = r_top[xm1];
                let tc = r_top[x];
                let tr = r_top[xp1];
                let ml = r_mid[xm1];
                let mr = r_mid[xp1];
                let bl = r_bot[xm1];
                let bc = r_bot[x];
                let br = r_bot[xp1];

                gy_row[x] = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
                gx_row[x] = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            }
        });

    (GrayImg { w, h, data: gy }, GrayImg { w, h, data: gx })
}

/// Returns `(gy, gx)` matching `np.gradient(img)` (central differences interior, one-sided borders).
pub fn gradient_gray(img: &GrayImg) -> (GrayImg, GrayImg) {
    let w = img.w;
    let h = img.h;
    if w == 0 || h == 0 {
        return (GrayImg::zeros(w, h), GrayImg::zeros(w, h));
    }

    let mut gy = vec![0.0f32; w * h];
    let mut gx = vec![0.0f32; w * h];

    gy.par_chunks_exact_mut(w)
        .zip(gx.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (gy_row, gx_row))| {
            let r_cur = &img.data[y * w..(y + 1) * w];

            // gy
            if h > 1 {
                if y == 0 {
                    let r_next = &img.data[w..2 * w];
                    for x in 0..w {
                        gy_row[x] = r_next[x] - r_cur[x];
                    }
                } else if y == h - 1 {
                    let r_prev = &img.data[(h - 2) * w..(h - 1) * w];
                    for x in 0..w {
                        gy_row[x] = r_cur[x] - r_prev[x];
                    }
                } else {
                    let r_prev = &img.data[(y - 1) * w..y * w];
                    let r_next = &img.data[(y + 1) * w..(y + 2) * w];
                    for x in 0..w {
                        gy_row[x] = 0.5 * (r_next[x] - r_prev[x]);
                    }
                }
            }

            // gx
            if w > 1 {
                gx_row[0] = r_cur[1] - r_cur[0];
                for x in 1..(w - 1) {
                    gx_row[x] = 0.5 * (r_cur[x + 1] - r_cur[x - 1]);
                }
                gx_row[w - 1] = r_cur[w - 1] - r_cur[w - 2];
            }
        });

    (GrayImg { w, h, data: gy }, GrayImg { w, h, data: gx })
}

// ============================================================================
// 5. Morphology, Distance Transform & Connected Components
// ============================================================================

/// Square `(2r+1) x (2r+1)` binary erosion in O(N) via separable 1D box count (border_value = false).
pub fn binary_erosion(mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    assert_eq!(mask.len(), w * h);
    if radius == 0 || w == 0 || h == 0 {
        return mask.to_vec();
    }
    let k = 2 * radius + 1;
    if k > w || k > h {
        return vec![false; w * h];
    }

    // Horizontal pass
    let mut horiz = vec![false; w * h];
    horiz
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &mask[y * w..(y + 1) * w];
            let mut cnt = src_row.iter().take(radius.min(w - 1) + 1).filter(|&&v| v).count();
            dst_row[0] = cnt == k;
            for x in 0..(w - 1) {
                let leave = x as isize - radius as isize;
                if leave >= 0 && src_row[leave as usize] {
                    cnt -= 1;
                }
                let enter = x + radius + 1;
                if enter < w && src_row[enter] {
                    cnt += 1;
                }
                dst_row[x + 1] = cnt == k;
            }
        });

    // Vertical pass via cache-blocked parallel transpose
    let trans = transpose_tiled(&horiz, w, h);
    let mut trans_out = vec![false; w * h];
    trans_out
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst_col)| {
            let src_col = &trans[x * h..(x + 1) * h];
            let mut cnt = src_col.iter().take(radius.min(h - 1) + 1).filter(|&&v| v).count();
            dst_col[0] = cnt == k;
            for y in 0..(h - 1) {
                let leave = y as isize - radius as isize;
                if leave >= 0 && src_col[leave as usize] {
                    cnt -= 1;
                }
                let enter = y + radius + 1;
                if enter < h && src_col[enter] {
                    cnt += 1;
                }
                dst_col[y + 1] = cnt == k;
            }
        });
    transpose_tiled(&trans_out, h, w)
}

/// Square `(2r+1) x (2r+1)` binary dilation in O(N) via separable 1D box count (border_value = false).
pub fn binary_dilation(mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    assert_eq!(mask.len(), w * h);
    if radius == 0 || w == 0 || h == 0 {
        return mask.to_vec();
    }
    let k = 2 * radius + 1;
    binary_dilation_rect(mask, w, h, k, k)
}

/// Rectangular `ky x kx` binary dilation in O(N) (border_value = false).
pub fn binary_dilation_rect(mask: &[bool], w: usize, h: usize, ky: usize, kx: usize) -> Vec<bool> {
    assert_eq!(mask.len(), w * h);
    if w == 0 || h == 0 || (kx <= 1 && ky <= 1) {
        return mask.to_vec();
    }

    let horiz = if kx > 1 {
        let lx = (kx / 2) as isize;
        let rx = (kx - 1 - kx / 2) as isize;
        let mut tmp = vec![false; w * h];
        tmp.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &mask[y * w..(y + 1) * w];
                let mut cnt = src_row
                    .iter()
                    .take((rx as usize).min(w - 1) + 1)
                    .filter(|&&v| v)
                    .count();
                dst_row[0] = cnt > 0;
                for x in 0..(w - 1) {
                    let leave = x as isize - lx;
                    if leave >= 0 && (leave as usize) < w && src_row[leave as usize] {
                        cnt -= 1;
                    }
                    let enter = x as isize + rx + 1;
                    if enter >= 0 && (enter as usize) < w && src_row[enter as usize] {
                        cnt += 1;
                    }
                    dst_row[x + 1] = cnt > 0;
                }
            });
        tmp
    } else {
        mask.to_vec()
    };

    if ky <= 1 {
        return horiz;
    }

    let ly = (ky / 2) as isize;
    let ry = (ky - 1 - ky / 2) as isize;
    let trans = transpose_tiled(&horiz, w, h);
    let mut trans_out = vec![false; w * h];
    trans_out
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst_col)| {
            let src_col = &trans[x * h..(x + 1) * h];
            let mut cnt = src_col
                .iter()
                .take((ry as usize).min(h - 1) + 1)
                .filter(|&&v| v)
                .count();
            dst_col[0] = cnt > 0;
            for y in 0..(h - 1) {
                let leave = y as isize - ly;
                if leave >= 0 && (leave as usize) < h && src_col[leave as usize] {
                    cnt -= 1;
                }
                let enter = y as isize + ry + 1;
                if enter >= 0 && (enter as usize) < h && src_col[enter as usize] {
                    cnt += 1;
                }
                dst_col[y + 1] = cnt > 0;
            }
        });
    transpose_tiled(&trans_out, h, w)
}

/// Exact L1 (Manhattan) distance from each pixel to the nearest `false` pixel
/// (treating out-of-bounds pixels as `false`, matching `border_value=0`).
/// `0` on `false` pixels, `>= 1` on `true` pixels; `d > iterations` is bit-identical
/// to `binary_erosion_iter(mask, w, h, iterations)`.
pub fn l1_distance_inside(mask: &[bool], w: usize, h: usize) -> Vec<u32> {
    assert_eq!(mask.len(), w * h);
    if w == 0 || h == 0 {
        return Vec::new();
    }

    // Pass 1: 1D horizontal L1 distance per row in parallel (out-of-bounds = false -> dist 0)
    let mut horiz = vec![0u32; w * h];
    horiz
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &mask[y * w..(y + 1) * w];
            let mut d = 0u32;
            for x in 0..w {
                if !src_row[x] {
                    d = 0;
                } else {
                    d += 1;
                }
                dst_row[x] = d;
            }
            let mut d = 0u32;
            for x in (0..w).rev() {
                if !src_row[x] {
                    d = 0;
                } else {
                    d += 1;
                }
                if d < dst_row[x] {
                    dst_row[x] = d;
                }
            }
        });

    // Pass 2: 1D vertical L1 distance per column in parallel (out-of-bounds = false -> dist 0)
    let mut trans = transpose_tiled(&horiz, w, h);
    trans.par_chunks_exact_mut(h).for_each(|col| {
        let mut prev = 0u32;
        for val in col.iter_mut() {
            let d = (*val).min(prev + 1);
            *val = d;
            prev = d;
        }
        let mut next = 0u32;
        for val in col.iter_mut().rev() {
            let d = (*val).min(next + 1);
            *val = d;
            next = d;
        }
    });

    transpose_tiled(&trans, h, w)
}

/// Exact L1 (Manhattan) distance from each pixel to the nearest `true` pixel
/// (treating out-of-bounds pixels as `false`).
/// `0` on `true` pixels, `>= 1` on `false` pixels (`w + h + 2` if no `true` pixel exists);
/// `d <= iterations` is bit-identical to `binary_dilation_iter(mask, w, h, iterations)`.
pub fn l1_distance_outside(mask: &[bool], w: usize, h: usize) -> Vec<u32> {
    assert_eq!(mask.len(), w * h);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let inf = (w + h + 2) as u32;

    // Pass 1: 1D horizontal L1 distance to nearest `true` per row in parallel
    let mut horiz = vec![inf; w * h];
    horiz
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &mask[y * w..(y + 1) * w];
            let mut d = inf;
            for x in 0..w {
                if src_row[x] {
                    d = 0;
                } else if d < inf {
                    d += 1;
                }
                dst_row[x] = d;
            }
            let mut d = inf;
            for x in (0..w).rev() {
                if src_row[x] {
                    d = 0;
                } else if d < inf {
                    d += 1;
                }
                if d < dst_row[x] {
                    dst_row[x] = d;
                }
            }
        });

    // Pass 2: 1D vertical L1 distance per column in parallel
    let mut trans = transpose_tiled(&horiz, w, h);
    trans.par_chunks_exact_mut(h).for_each(|col| {
        let mut prev = inf;
        for val in col.iter_mut() {
            let d = (*val).min(prev.saturating_add(1));
            *val = d;
            prev = d;
        }
        let mut next = inf;
        for val in col.iter_mut().rev() {
            let d = (*val).min(next.saturating_add(1));
            *val = d;
            next = d;
        }
    });

    transpose_tiled(&trans, h, w)
}

/// 4-connected cross binary erosion iterated `iterations` times (exact O(N) via separable L1
/// distance transform, with zero-extra-buffer 1-pass fast path for `iterations == 1`,
/// matching `scipy.ndimage.binary_erosion(m, iterations=k)` with `border_value=0`).
pub fn binary_erosion_iter(mask: &[bool], w: usize, h: usize, iterations: usize) -> Vec<bool> {
    assert_eq!(mask.len(), w * h);
    if iterations == 0 || w == 0 || h == 0 {
        return mask.to_vec();
    }
    if iterations == 1 {
        let mut out = vec![false; w * h];
        if w < 3 || h < 3 {
            return out;
        }
        out.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                if y == 0 || y + 1 == h {
                    return;
                }
                let up = &mask[(y - 1) * w..y * w];
                let cur = &mask[y * w..(y + 1) * w];
                let dn = &mask[(y + 1) * w..(y + 2) * w];
                for x in 1..(w - 1) {
                    dst_row[x] = cur[x] && cur[x - 1] && cur[x + 1] && up[x] && dn[x];
                }
            });
        return out;
    }
    let dist = l1_distance_inside(mask, w, h);
    let thr = iterations.min(u32::MAX as usize) as u32;
    dist.par_iter().map(|&d| d > thr).collect()
}

/// 4-connected cross binary dilation iterated `iterations` times (exact O(N) via separable L1
/// distance transform, with zero-extra-buffer 1-pass fast path for `iterations == 1`,
/// matching `scipy.ndimage.binary_dilation(m, iterations=k)` with `border_value=0`).
pub fn binary_dilation_iter(mask: &[bool], w: usize, h: usize, iterations: usize) -> Vec<bool> {
    assert_eq!(mask.len(), w * h);
    if iterations == 0 || w == 0 || h == 0 {
        return mask.to_vec();
    }
    if iterations == 1 {
        let mut out = vec![false; w * h];
        out.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let cur = &mask[y * w..(y + 1) * w];
                let up = if y > 0 {
                    Some(&mask[(y - 1) * w..y * w])
                } else {
                    None
                };
                let dn = if y + 1 < h {
                    Some(&mask[(y + 1) * w..(y + 2) * w])
                } else {
                    None
                };
                if w == 1 {
                    dst_row[0] =
                        cur[0] || up.is_some_and(|r| r[0]) || dn.is_some_and(|r| r[0]);
                    return;
                }
                dst_row[0] =
                    cur[0] || cur[1] || up.is_some_and(|r| r[0]) || dn.is_some_and(|r| r[0]);
                for x in 1..(w - 1) {
                    dst_row[x] = cur[x]
                        || cur[x - 1]
                        || cur[x + 1]
                        || up.is_some_and(|r| r[x])
                        || dn.is_some_and(|r| r[x]);
                }
                dst_row[w - 1] = cur[w - 1]
                    || cur[w - 2]
                    || up.is_some_and(|r| r[w - 1])
                    || dn.is_some_and(|r| r[w - 1]);
            });
        return out;
    }
    let dist = l1_distance_outside(mask, w, h);
    let thr = iterations.min(u32::MAX as usize) as u32;
    dist.par_iter().map(|&d| d <= thr).collect()
}

pub fn binary_opening(mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    let e = binary_erosion(mask, w, h, radius);
    if !e.par_iter().any(|&v| v) {
        return e;
    }
    binary_dilation(&e, w, h, radius)
}

pub fn binary_closing(mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    let d = binary_dilation(mask, w, h, radius);
    binary_erosion(&d, w, h, radius)
}

/// Fill interior holes of a binary mask via fast scanline flood-fill from border `false` pixels.
pub fn binary_fill_holes(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    assert_eq!(mask.len(), w * h);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let n = w * h;
    assert!(n <= u32::MAX as usize, "binary_fill_holes image too large");
    let mut exterior = vec![false; n];
    let mut stack: Vec<u32> = Vec::with_capacity(2 * (w + h));

    // Seed all border pixels that are false
    for x in 0..w {
        if !mask[x] {
            stack.push(x as u32);
        }
        let bot = (h - 1) * w + x;
        if !mask[bot] {
            stack.push(bot as u32);
        }
    }
    for y in 1..h.saturating_sub(1) {
        let left = y * w;
        if !mask[left] {
            stack.push(left as u32);
        }
        let right = y * w + (w - 1);
        if !mask[right] {
            stack.push(right as u32);
        }
    }

    while let Some(idx_u32) = stack.pop() {
        let idx = idx_u32 as usize;
        if exterior[idx] || mask[idx] {
            continue;
        }
        let y = idx / w;
        let x = idx - y * w;
        let row = y * w;

        let mut lx = x;
        while lx > 0 && !mask[row + lx - 1] && !exterior[row + lx - 1] {
            lx -= 1;
        }
        let mut rx = x;
        while rx + 1 < w && !mask[row + rx + 1] && !exterior[row + rx + 1] {
            rx += 1;
        }
        exterior[row + lx..=row + rx].fill(true);

        if y > 0 {
            let up = (y - 1) * w;
            let mut in_run = false;
            for cx in lx..=rx {
                let open = !mask[up + cx] && !exterior[up + cx];
                if open && !in_run {
                    stack.push((up + cx) as u32);
                    in_run = true;
                } else if !open {
                    in_run = false;
                }
            }
        }
        if y + 1 < h {
            let dn = (y + 1) * w;
            let mut in_run = false;
            for cx in lx..=rx {
                let open = !mask[dn + cx] && !exterior[dn + cx];
                if open && !in_run {
                    stack.push((dn + cx) as u32);
                    in_run = true;
                } else if !open {
                    in_run = false;
                }
            }
        }
    }

    exterior.par_iter().map(|&ext| !ext).collect()
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012) from `u32` horizontal
/// distances (`u32::MAX` = infinite), outputting `sqrt(d^2)` as `f32`.
fn edt_1d_u32_to_f32(
    src_dist: &[u32],
    dst: &mut [f32],
    f_sq: &mut [f64],
    v: &mut [usize],
    z: &mut [f64],
) {
    let n = src_dist.len();
    if n == 0 {
        return;
    }
    let mut k: usize = 0;
    let mut found_any = false;
    for (q, &sd) in src_dist.iter().enumerate() {
        if sd == u32::MAX {
            f_sq[q] = f64::INFINITY;
            continue;
        }
        let sd_f = sd as f64;
        let fq = sd_f * sd_f;
        f_sq[q] = fq;
        if !found_any {
            v[0] = q;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
            k = 0;
            found_any = true;
            continue;
        }
        let qf = q as f64;
        loop {
            let vk = v[k];
            let vkf = vk as f64;
            let s = ((fq + qf * qf) - (f_sq[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    if !found_any {
        dst.fill(0.0);
        return;
    }

    let mut k = 0usize;
    for (q, slot) in dst.iter_mut().enumerate() {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let dq = qf - v[k] as f64;
        let d2 = dq * dq + f_sq[v[k]];
        *slot = if d2.is_finite() {
            d2.max(0.0).sqrt() as f32
        } else {
            0.0
        };
    }
}

/// Exact O(N) 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher), parallelized with rayon.
/// Matches `scipy.ndimage.distance_transform_edt(mask)`: distance from each `true` pixel to nearest `false`.
pub fn distance_transform_edt(mask: &[bool], w: usize, h: usize) -> GrayImg {
    assert_eq!(mask.len(), w * h);
    if w == 0 || h == 0 {
        return GrayImg::zeros(w, h);
    }

    // Pass 1: 2-pass linear scan for horizontal distance to nearest `false` per row (zero per-row allocs)
    let mut horiz = vec![u32::MAX; w * h];
    horiz
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &mask[y * w..(y + 1) * w];
            let mut d = u32::MAX;
            for x in 0..w {
                if !src_row[x] {
                    d = 0;
                } else {
                    d = d.saturating_add(1);
                }
                dst_row[x] = d;
            }
            let mut d = u32::MAX;
            for x in (0..w).rev() {
                if !src_row[x] {
                    d = 0;
                } else {
                    d = d.saturating_add(1);
                }
                if d < dst_row[x] {
                    dst_row[x] = d;
                }
            }
        });

    // Tiled cache-blocked transpose (h x w -> w x h) of u32 (half the bandwidth of f64)
    let trans = transpose_tiled(&horiz, w, h);

    // Pass 2: vertical parabolic lower envelope with per-thread scratch reuse (for_each_init)
    let mut trans_out = vec![0.0_f32; w * h];
    trans_out
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each_init(
            || (vec![0.0_f64; h], vec![0usize; h], vec![0.0_f64; h + 1]),
            |(f_sq, v, z), (x, dst_col)| {
                let src_col = &trans[x * h..(x + 1) * h];
                edt_1d_u32_to_f32(src_col, dst_col, f_sq, v, z);
            },
        );

    let out = transpose_f32(&trans_out, h, w);
    GrayImg { w, h, data: out }
}

/// Connected components labeling (1-based labels, 0 = background).
/// Returns `(labels, num_labels)` in deterministic row-major first-appearance order.
pub fn connected_components(mask: &[bool], w: usize, h: usize, conn8: bool) -> (Vec<u32>, u32) {
    assert_eq!(mask.len(), w * h);
    if w == 0 || h == 0 {
        return (Vec::new(), 0);
    }

    let mut labels = vec![0u32; w * h];
    let mut parent: Vec<u32> = vec![0]; // 1-indexed; parent[0] unused

    #[inline]
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }

    #[inline]
    fn union(parent: &mut [u32], a: u32, b: u32) -> u32 {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra == rb {
            ra
        } else if ra < rb {
            parent[rb as usize] = ra;
            ra
        } else {
            parent[ra as usize] = rb;
            rb
        }
    }

    // Pass 1
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if !mask[idx] {
                continue;
            }
            let mut n_labels = [0u32; 4];
            let mut n_cnt = 0usize;

            if x > 0 {
                let l = labels[idx - 1];
                if l != 0 {
                    n_labels[n_cnt] = l;
                    n_cnt += 1;
                }
            }
            if y > 0 {
                let l = labels[idx - w];
                if l != 0 {
                    n_labels[n_cnt] = l;
                    n_cnt += 1;
                }
                if conn8 {
                    if x > 0 {
                        let l = labels[idx - w - 1];
                        if l != 0 {
                            n_labels[n_cnt] = l;
                            n_cnt += 1;
                        }
                    }
                    if x + 1 < w {
                        let l = labels[idx - w + 1];
                        if l != 0 {
                            n_labels[n_cnt] = l;
                            n_cnt += 1;
                        }
                    }
                }
            }

            if n_cnt == 0 {
                let new_lab = parent.len() as u32;
                parent.push(new_lab);
                labels[idx] = new_lab;
            } else {
                let mut root = find(&mut parent, n_labels[0]);
                for &nl in &n_labels[1..n_cnt] {
                    root = union(&mut parent, root, nl);
                }
                labels[idx] = root;
            }
        }
    }

    // Build dense 1..=num_labels remap
    let mut remap = vec![0u32; parent.len()];
    let mut num_labels = 0u32;
    for i in 1..parent.len() {
        let r = find(&mut parent, i as u32);
        if remap[r as usize] == 0 {
            num_labels += 1;
            remap[r as usize] = num_labels;
        }
        remap[i] = remap[r as usize];
    }

    // Pass 2 (parallel)
    labels.par_iter_mut().for_each(|l| {
        if *l != 0 {
            *l = remap[*l as usize];
        }
    });

    (labels, num_labels)
}

/// 1-indexed component bounding boxes `(x0, y0, x1, y1)` with exclusive end coordinates.
pub fn component_bboxes(
    labels: &[u32],
    w: usize,
    h: usize,
    num_labels: u32,
) -> Vec<Option<(usize, usize, usize, usize)>> {
    assert_eq!(labels.len(), w * h);
    let mut bboxes: Vec<Option<(usize, usize, usize, usize)>> = vec![None; num_labels as usize + 1];
    for y in 0..h {
        let row = &labels[y * w..(y + 1) * w];
        for (x, &lab) in row.iter().enumerate() {
            if lab == 0 || (lab as usize) > num_labels as usize {
                continue;
            }
            let slot = &mut bboxes[lab as usize];
            match slot {
                Some((x0, y0, x1, y1)) => {
                    if x < *x0 {
                        *x0 = x;
                    }
                    if y < *y0 {
                        *y0 = y;
                    }
                    if x + 1 > *x1 {
                        *x1 = x + 1;
                    }
                    if y + 1 > *y1 {
                        *y1 = y + 1;
                    }
                }
                None => {
                    *slot = Some((x, y, x + 1, y + 1));
                }
            }
        }
    }
    bboxes
}

// ============================================================================
// 6. Resampling, Warping & Noise
// ============================================================================

/// Bilinear resize matching PIL BILINEAR center alignment `(x + 0.5) * src / dst - 0.5`.
pub fn resize_bilinear_gray(img: &GrayImg, new_w: usize, new_h: usize) -> GrayImg {
    if new_w == img.w && new_h == img.h {
        return img.clone();
    }
    if new_w == 0 || new_h == 0 || img.w == 0 || img.h == 0 {
        return GrayImg::zeros(new_w, new_h);
    }

    let sw = img.w;
    let sh = img.h;
    let scale_x = sw as f32 / new_w as f32;
    let scale_y = sh as f32 / new_h as f32;

    // Precompute x interpolation weights
    let x_map: Vec<(usize, usize, f32)> = (0..new_w)
        .map(|x| {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            (x0, x1, fx)
        })
        .collect();

    let mut out = vec![0.0f32; new_w * new_h];
    out.par_chunks_exact_mut(new_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - y0 as f32;
            let row0 = &img.data[y0 * sw..(y0 + 1) * sw];
            let row1 = &img.data[y1 * sw..(y1 + 1) * sw];
            let wy0 = 1.0 - fy;

            for (x, &(x0, x1, fx)) in x_map.iter().enumerate() {
                let wx0 = 1.0 - fx;
                let v0 = row0[x0] * wx0 + row0[x1] * fx;
                let v1 = row1[x0] * wx0 + row1[x1] * fx;
                dst_row[x] = v0 * wy0 + v1 * fy;
            }
        });

    GrayImg {
        w: new_w,
        h: new_h,
        data: out,
    }
}

/// Compute Pillow `Image.BOX` 1D resampling spans `(lo, hi, inv_count)` for `in_n -> out_n`.
fn pil_box_spans(in_n: usize, out_n: usize) -> Vec<(usize, usize, f32)> {
    let scale = in_n as f64 / out_n as f64;
    let filterscale = scale.max(1.0);
    let support = 0.5 * filterscale;
    let ss = 1.0 / filterscale;
    (0..out_n)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5).max(0.0) as usize).min(in_n);
            let xmax = ((center + support + 0.5).max(0.0) as usize).min(in_n);
            let mut lo = xmax;
            let mut hi = xmin;
            for x in xmin..xmax {
                let d = (x as f64 - center + 0.5) * ss;
                if d > -0.5 && d <= 0.5 {
                    if lo == xmax {
                        lo = x;
                    }
                    hi = x + 1;
                }
            }
            if lo < hi {
                (lo, hi, (1.0 / (hi - lo) as f64) as f32)
            } else {
                let j = (center.floor() as isize).clamp(0, in_n as isize - 1) as usize;
                (j, j + 1, 1.0)
            }
        })
        .collect()
}

/// Box resampling matching `PIL.Image.BOX` exactly (separable horizontal then vertical, Rayon-parallel).
pub fn resize_box_gray(img: &GrayImg, new_w: usize, new_h: usize) -> GrayImg {
    if new_w == img.w && new_h == img.h {
        return img.clone();
    }
    if new_w == 0 || new_h == 0 || img.w == 0 || img.h == 0 {
        return GrayImg::zeros(new_w, new_h);
    }

    let sw = img.w;
    let sh = img.h;

    let horiz = if new_w != sw {
        let x_spans = pil_box_spans(sw, new_w);
        let mut tmp = vec![0.0f32; sh * new_w];
        tmp.par_chunks_exact_mut(new_w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &img.data[y * sw..(y + 1) * sw];
                for (dst, &(lo, hi, inv)) in dst_row.iter_mut().zip(x_spans.iter()) {
                    if hi - lo == 1 {
                        *dst = src_row[lo];
                    } else {
                        let mut acc = 0.0_f64;
                        for &v in &src_row[lo..hi] {
                            acc += v as f64;
                        }
                        *dst = (acc * inv as f64) as f32;
                    }
                }
            });
        tmp
    } else {
        img.data.clone()
    };

    if new_h == sh {
        return GrayImg {
            w: new_w,
            h: new_h,
            data: horiz,
        };
    }

    let y_spans = pil_box_spans(sh, new_h);
    let mut out = vec![0.0f32; new_h * new_w];
    out.par_chunks_exact_mut(new_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let (lo, hi, inv) = y_spans[y];
            if hi - lo == 1 {
                dst_row.copy_from_slice(&horiz[lo * new_w..(lo + 1) * new_w]);
            } else {
                let r0 = &horiz[lo * new_w..(lo + 1) * new_w];
                dst_row.copy_from_slice(r0);
                for i in (lo + 1)..hi {
                    let ri = &horiz[i * new_w..(i + 1) * new_w];
                    for (d, &s) in dst_row.iter_mut().zip(ri.iter()) {
                        *d += s;
                    }
                }
                for d in dst_row.iter_mut() {
                    *d *= inv;
                }
            }
        });

    GrayImg {
        w: new_w,
        h: new_h,
        data: out,
    }
}

#[inline]
fn sinc_f64(x: f64) -> f64 {
    let x = x * std::f64::consts::PI;
    if x == 0.0 {
        1.0
    } else {
        x.sin() / x
    }
}

#[inline]
fn lanczos3_f64(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc_f64(x) * sinc_f64(x / 3.0)
    } else {
        0.0
    }
}

/// Precomputed 1D Lanczos-3 resampling table matching `PIL.Image.LANCZOS`.
struct LanczosTable {
    /// For each output coordinate: `(xmin, weight_offset, count)`.
    entries: Vec<(usize, usize, usize)>,
    weights: Vec<f32>,
}

impl LanczosTable {
    fn new(in_n: usize, out_n: usize) -> Self {
        let scale = in_n as f64 / out_n as f64;
        let filterscale = scale.max(1.0);
        let support = 3.0 * filterscale;
        let ss = 1.0 / filterscale;
        let est_taps = (2.0 * support).ceil() as usize + 2;

        let mut entries = Vec::with_capacity(out_n);
        let mut weights = Vec::with_capacity(out_n * est_taps);
        let mut tmp_w = Vec::with_capacity(est_taps);

        for xx in 0..out_n {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5).max(0.0) as usize).min(in_n);
            let xmax = ((center + support + 0.5).max(0.0) as usize).min(in_n);
            tmp_w.clear();
            let mut sum = 0.0_f64;
            for x in xmin..xmax {
                let w = lanczos3_f64((x as f64 - center + 0.5) * ss);
                tmp_w.push(w);
                sum += w;
            }
            let offset = weights.len();
            if sum != 0.0 {
                let inv = 1.0 / sum;
                for &w in &tmp_w {
                    weights.push((w * inv) as f32);
                }
                entries.push((xmin, offset, tmp_w.len()));
            } else {
                let j = (center.floor() as isize).clamp(0, in_n as isize - 1) as usize;
                weights.push(1.0);
                entries.push((j, offset, 1));
            }
        }

        Self { entries, weights }
    }
}

/// Separable Lanczos-3 (`a = 3.0`) grayscale resize matching `PIL.Image.LANCZOS`, Rayon-parallel.
pub fn resize_gray_lanczos(img: &GrayImg, nw: usize, nh: usize) -> GrayImg {
    if nw == img.w && nh == img.h {
        return img.clone();
    }
    if nw == 0 || nh == 0 || img.w == 0 || img.h == 0 {
        return GrayImg::zeros(nw, nh);
    }

    let sw = img.w;
    let sh = img.h;

    let horiz = if nw != sw {
        let tx = LanczosTable::new(sw, nw);
        let mut tmp = vec![0.0f32; sh * nw];
        tmp.par_chunks_exact_mut(nw)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &img.data[y * sw..(y + 1) * sw];
                for (dst, &(xmin, off, cnt)) in dst_row.iter_mut().zip(tx.entries.iter()) {
                    let ws = &tx.weights[off..off + cnt];
                    let ss = &src_row[xmin..xmin + cnt];
                    let mut acc = 0.0f32;
                    for (&w, &s) in ws.iter().zip(ss.iter()) {
                        acc += w * s;
                    }
                    *dst = acc;
                }
            });
        tmp
    } else {
        img.data.clone()
    };

    if nh == sh {
        return GrayImg {
            w: nw,
            h: nh,
            data: horiz,
        };
    }

    let ty = LanczosTable::new(sh, nh);
    let mut out = vec![0.0f32; nh * nw];
    out.par_chunks_exact_mut(nw)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let (ymin, off, cnt) = ty.entries[y];
            let ws = &ty.weights[off..off + cnt];
            for (k, &w) in ws.iter().enumerate() {
                let src_row = &horiz[(ymin + k) * nw..(ymin + k + 1) * nw];
                for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                    *d += w * s;
                }
            }
        });

    GrayImg {
        w: nw,
        h: nh,
        data: out,
    }
}

/// Separable Lanczos-3 (`a = 3.0`) RGB resize matching `PIL.Image.LANCZOS`, Rayon-parallel.
pub fn resize_rgb_lanczos(img: &RgbImg, nw: usize, nh: usize) -> RgbImg {
    if nw == img.w && nh == img.h {
        return img.clone();
    }
    if nw == 0 || nh == 0 || img.w == 0 || img.h == 0 {
        return RgbImg::zeros(nw, nh);
    }

    let sw = img.w;
    let sh = img.h;
    let dst_stride = nw * 3;
    let src_stride = sw * 3;

    let horiz = if nw != sw {
        let tx = LanczosTable::new(sw, nw);
        let mut tmp = vec![0.0f32; sh * dst_stride];
        tmp.par_chunks_exact_mut(dst_stride)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &img.data[y * src_stride..(y + 1) * src_stride];
                for (dst_px, &(xmin, off, cnt)) in
                    dst_row.chunks_exact_mut(3).zip(tx.entries.iter())
                {
                    let ws = &tx.weights[off..off + cnt];
                    let mut r = 0.0f32;
                    let mut g = 0.0f32;
                    let mut b = 0.0f32;
                    for (k, &w) in ws.iter().enumerate() {
                        let p = (xmin + k) * 3;
                        r += w * src_row[p];
                        g += w * src_row[p + 1];
                        b += w * src_row[p + 2];
                    }
                    dst_px[0] = r;
                    dst_px[1] = g;
                    dst_px[2] = b;
                }
            });
        tmp
    } else {
        img.data.clone()
    };

    if nh == sh {
        return RgbImg {
            w: nw,
            h: nh,
            data: horiz,
        };
    }

    let ty = LanczosTable::new(sh, nh);
    let mut out = vec![0.0f32; nh * dst_stride];
    out.par_chunks_exact_mut(dst_stride)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let (ymin, off, cnt) = ty.entries[y];
            let ws = &ty.weights[off..off + cnt];
            for (k, &w) in ws.iter().enumerate() {
                let src_row = &horiz[(ymin + k) * dst_stride..(ymin + k + 1) * dst_stride];
                for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                    *d += w * s;
                }
            }
        });

    RgbImg {
        w: nw,
        h: nh,
        data: out,
    }
}

/// Resize coverage map: box when shrinking, bilinear when enlarging (matches `simulate._resize_cov`).
pub fn resize_cov(img: &GrayImg, new_w: usize, new_h: usize) -> GrayImg {
    if img.w == new_w && img.h == new_h {
        return img.clone();
    }
    if new_w < img.w || new_h < img.h {
        resize_box_gray(img, new_w, new_h)
    } else {
        resize_bilinear_gray(img, new_w, new_h)
    }
}

pub fn resize_rgb(img: &RgbImg, new_w: usize, new_h: usize) -> RgbImg {
    if img.w == new_w && img.h == new_h {
        return img.clone();
    }
    let r = resize_cov(&img.channel(0), new_w, new_h);
    let g = resize_cov(&img.channel(1), new_w, new_h);
    let b = resize_cov(&img.channel(2), new_w, new_h);
    RgbImg::from_channels(&r, &g, &b)
}

/// Average `f x f` blocks (crops remainder).
pub fn block_mean_gray(img: &GrayImg, f: usize) -> GrayImg {
    if f <= 1 || img.w == 0 || img.h == 0 {
        return img.clone();
    }
    let nw = img.w / f;
    let nh = img.h / f;
    if nw == 0 || nh == 0 {
        return GrayImg::zeros(nw, nh);
    }
    let inv = 1.0f32 / ((f * f) as f32);
    let mut out = vec![0.0f32; nw * nh];
    out.par_chunks_exact_mut(nw)
        .enumerate()
        .for_each(|(by, dst_row)| {
            let y0 = by * f;
            for (bx, slot) in dst_row.iter_mut().enumerate() {
                let x0 = bx * f;
                let mut sum = 0.0f32;
                for dy in 0..f {
                    let srow = &img.data[(y0 + dy) * img.w..(y0 + dy + 1) * img.w];
                    for &v in &srow[x0..x0 + f] {
                        sum += v;
                    }
                }
                *slot = sum * inv;
            }
        });
    GrayImg {
        w: nw,
        h: nh,
        data: out,
    }
}

pub fn block_mean_rgb(img: &RgbImg, f: usize) -> RgbImg {
    if f <= 1 || img.w == 0 || img.h == 0 {
        return img.clone();
    }
    let nw = img.w / f;
    let nh = img.h / f;
    if nw == 0 || nh == 0 {
        return RgbImg::zeros(nw, nh);
    }
    let inv = 1.0f32 / ((f * f) as f32);
    let mut out = vec![0.0f32; nw * nh * 3];
    out.par_chunks_exact_mut(nw * 3)
        .enumerate()
        .for_each(|(by, dst_row)| {
            let y0 = by * f;
            for bx in 0..nw {
                let x0 = bx * f;
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for dy in 0..f {
                    let row_base = (y0 + dy) * img.w;
                    for dx in 0..f {
                        let p = (row_base + x0 + dx) * 3;
                        r += img.data[p];
                        g += img.data[p + 1];
                        b += img.data[p + 2];
                    }
                }
                let dp = bx * 3;
                dst_row[dp] = r * inv;
                dst_row[dp + 1] = g * inv;
                dst_row[dp + 2] = b * inv;
            }
        });
    RgbImg {
        w: nw,
        h: nh,
        data: out,
    }
}

#[inline]
pub fn sample_bilinear_gray(img: &GrayImg, y: f32, x: f32, mode: BorderMode) -> f32 {
    let w = img.w;
    let h = img.h;
    if w == 0 || h == 0 {
        return 0.0;
    }

    match mode {
        BorderMode::Constant(c) => {
            if y < 0.0 || x < 0.0 || y > (h - 1) as f32 || x > (w - 1) as f32 {
                return c;
            }
            let y0 = (y.floor() as usize).min(h - 1);
            let x0 = (x.floor() as usize).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let x1 = (x0 + 1).min(w - 1);
            let fy = y - y0 as f32;
            let fx = x - x0 as f32;
            let v00 = img.data[y0 * w + x0];
            let v01 = img.data[y0 * w + x1];
            let v10 = img.data[y1 * w + x0];
            let v11 = img.data[y1 * w + x1];
            let v0 = v00 + (v01 - v00) * fx;
            let v1 = v10 + (v11 - v10) * fx;
            v0 + (v1 - v0) * fy
        }
        BorderMode::Nearest => {
            let yc = y.clamp(0.0, (h - 1) as f32);
            let xc = x.clamp(0.0, (w - 1) as f32);
            let y0 = yc.floor() as usize;
            let x0 = xc.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let x1 = (x0 + 1).min(w - 1);
            let fy = yc - y0 as f32;
            let fx = xc - x0 as f32;
            let v00 = img.data[y0 * w + x0];
            let v01 = img.data[y0 * w + x1];
            let v10 = img.data[y1 * w + x0];
            let v11 = img.data[y1 * w + x1];
            let v0 = v00 + (v01 - v00) * fx;
            let v1 = v10 + (v11 - v10) * fx;
            v0 + (v1 - v0) * fy
        }
        BorderMode::Reflect | BorderMode::Wrap => {
            let y0i = y.floor() as isize;
            let x0i = x.floor() as isize;
            let fy = y - y0i as f32;
            let fx = x - x0i as f32;
            let (y0, y1, x0, x1) = match mode {
                BorderMode::Reflect => (
                    reflect_index(y0i, h),
                    reflect_index(y0i + 1, h),
                    reflect_index(x0i, w),
                    reflect_index(x0i + 1, w),
                ),
                BorderMode::Wrap => (
                    wrap_index(y0i, h),
                    wrap_index(y0i + 1, h),
                    wrap_index(x0i, w),
                    wrap_index(x0i + 1, w),
                ),
                _ => unreachable!(),
            };
            let v00 = img.data[y0 * w + x0];
            let v01 = img.data[y0 * w + x1];
            let v10 = img.data[y1 * w + x0];
            let v11 = img.data[y1 * w + x1];
            let v0 = v00 + (v01 - v00) * fx;
            let v1 = v10 + (v11 - v10) * fx;
            v0 + (v1 - v0) * fy
        }
    }
}

/// Shift image by `(dx, dy)` matching `scipy.ndimage.shift(a, (dy, dx), order=1)` (`out[y,x] = in[y-dy, x-dx]`).
pub fn shift_gray(img: &GrayImg, dx: f32, dy: f32, mode: BorderMode) -> GrayImg {
    if (dx == 0.0 && dy == 0.0) || img.w == 0 || img.h == 0 {
        return img.clone();
    }
    let w = img.w;
    let h = img.h;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = y as f32 - dy;
            for (x, slot) in dst_row.iter_mut().enumerate() {
                *slot = sample_bilinear_gray(img, sy, x as f32 - dx, mode);
            }
        });
    GrayImg { w, h, data: out }
}

/// Gaussian-filtered white noise with zero mean and unit std.
/// Uses independent `(fy, fx)` downsampling, deterministic parallel per-row `ChaCha8Rng` substreams,
/// direct bilinear upsampling to `(w, h)`, and single-pass parallel normalization.
pub fn smooth_noise(
    h: usize,
    w: usize,
    sigma_px: f32,
    aniso: (f32, f32),
    rng: &mut impl Rng,
) -> GrayImg {
    if h == 0 || w == 0 {
        return GrayImg::zeros(w, h);
    }
    let sy = sigma_px * aniso.0;
    let sx = sigma_px * aniso.1;
    let fy = ((sy / 2.5).floor() as usize).max(1);
    let fx = ((sx / 2.5).floor() as usize).max(1);
    let h_s = (h.div_ceil(fy) + 2).max(2);
    let w_s = (w.div_ceil(fx) + 2).max(2);

    // Parallel deterministic noise generation via per-row ChaCha8Rng substreams
    let base_seed: u64 = rng.gen();
    let mut n = GrayImg::zeros(w_s, h_s);
    n.data
        .par_chunks_exact_mut(w_s)
        .enumerate()
        .for_each(|(y, row)| {
            let mut row_rng = ChaCha8Rng::seed_from_u64(base_seed);
            row_rng.set_stream(y as u64);
            for v in row.iter_mut() {
                *v = rand_normal(&mut row_rng);
            }
        });

    let sy_s = sy / (fy as f32);
    let sx_s = sx / (fx as f32);
    if sy_s > 0.15 || sx_s > 0.15 {
        n = gaussian_filter_gray(&n, sy_s, sx_s, BorderMode::Wrap);
    }

    // Upsample directly to (w, h) without oversized intermediate allocation + sequential crop
    let mut out = if fx == 1 && fy == 1 {
        let mut data = vec![0.0f32; w * h];
        data.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &n.data[y * w_s..y * w_s + w];
                dst_row.copy_from_slice(src_row);
            });
        GrayImg { w, h, data }
    } else {
        let inv_fx = 1.0f32 / (fx as f32);
        let inv_fy = 1.0f32 / (fy as f32);
        let max_x = (w_s - 1) as f32;
        let max_y = (h_s - 1) as f32;

        let x_map: Vec<(usize, usize, f32)> = (0..w)
            .map(|x| {
                let sx_coord = ((x as f32 + 0.5) * inv_fx - 0.5).clamp(0.0, max_x);
                let x0 = sx_coord.floor() as usize;
                let x1 = (x0 + 1).min(w_s - 1);
                let frac_x = sx_coord - x0 as f32;
                (x0, x1, frac_x)
            })
            .collect();

        let mut data = vec![0.0f32; w * h];
        data.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let sy_coord = ((y as f32 + 0.5) * inv_fy - 0.5).clamp(0.0, max_y);
                let y0 = sy_coord.floor() as usize;
                let y1 = (y0 + 1).min(h_s - 1);
                let frac_y = sy_coord - y0 as f32;
                let wy0 = 1.0 - frac_y;
                let row0 = &n.data[y0 * w_s..(y0 + 1) * w_s];
                let row1 = &n.data[y1 * w_s..(y1 + 1) * w_s];

                for (dst, &(x0, x1, frac_x)) in dst_row.iter_mut().zip(x_map.iter()) {
                    let wx0 = 1.0 - frac_x;
                    let v0 = row0[x0] * wx0 + row0[x1] * frac_x;
                    let v1 = row1[x0] * wx0 + row1[x1] * frac_x;
                    *dst = v0 * wy0 + v1 * frac_y;
                }
            });
        GrayImg { w, h, data }
    };

    // Deterministic per-row parallel (sum, sum2) reduction, accumulated sequentially in row order 0..h
    if w == 0 || h == 0 {
        return out;
    }
    let row_sums: Vec<(f64, f64)> = out
        .data
        .par_chunks(w)
        .map(|row| {
            let mut s = 0.0_f64;
            let mut s2 = 0.0_f64;
            for &v in row {
                let vd = v as f64;
                s += vd;
                s2 += vd * vd;
            }
            (s, s2)
        })
        .collect();
    let mut sum = 0.0_f64;
    let mut sum2 = 0.0_f64;
    for (rs, rs2) in row_sums {
        sum += rs;
        sum2 += rs2;
    }
    let inv_n = 1.0 / (out.data.len() as f64);
    let mean = sum * inv_n;
    let var = (sum2 * inv_n - mean * mean).max(0.0);
    let std = var.sqrt() as f32;
    let mean_f32 = mean as f32;
    let inv_s = if std > 1e-8 { 1.0 / std } else { 1.0 };
    out.data.par_iter_mut().for_each(|v| {
        *v = (*v - mean_f32) * inv_s;
    });
    out
}

// ============================================================================
// 7. Drawing Helpers
// ============================================================================

/// Draw a 1-px aliased Bresenham polyline with max blending, matching Pillow `ImageDraw.line(..., width=1)`.
pub fn draw_polyline_aliased_max(img: &mut GrayImg, pts: &[(f32, f32)], val: f32) {
    if pts.is_empty() || img.w == 0 || img.h == 0 {
        return;
    }
    let w = img.w;
    let h = img.h;

    if pts.len() == 1 {
        let x = pts[0].0.round() as isize;
        let y = pts[0].1.round() as isize;
        if x >= 0 && (x as usize) < w && y >= 0 && (y as usize) < h {
            let slot = &mut img.data[(y as usize) * w + (x as usize)];
            if val > *slot {
                *slot = val;
            }
        }
        return;
    }

    for seg in pts.windows(2) {
        let mut x0 = seg[0].0.round() as isize;
        let mut y0 = seg[0].1.round() as isize;
        let x1 = seg[1].0.round() as isize;
        let y1 = seg[1].1.round() as isize;

        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx: isize = if x0 < x1 { 1 } else { -1 };
        let sy: isize = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;

        loop {
            if x0 >= 0 && (x0 as usize) < w && y0 >= 0 && (y0 as usize) < h {
                let slot = &mut img.data[(y0 as usize) * w + (x0 as usize)];
                if val > *slot {
                    *slot = val;
                }
            }
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }
}

/// Draw an anti-aliased polyline of stroke width `width` using max blending.
pub fn draw_polyline_max(img: &mut GrayImg, pts: &[(f32, f32)], val: f32, width: f32) {
    if pts.is_empty() || img.w == 0 || img.h == 0 {
        return;
    }
    let w = img.w;
    let h = img.h;
    let half = (width * 0.5).max(0.5);
    let rad = half + 0.5;

    let draw_disk = |img: &mut GrayImg, cx: f32, cy: f32| {
        let y0 = (cy - rad).floor().max(0.0) as isize;
        let y1 = (cy + rad).ceil().min((h - 1) as f32) as isize;
        let x0 = (cx - rad).floor().max(0.0) as isize;
        let x1 = (cx + rad).ceil().min((w - 1) as f32) as isize;
        for py in y0..=y1 {
            let dy = py as f32 - cy;
            let row = (py as usize) * w;
            for px in x0..=x1 {
                let dx = px as f32 - cx;
                let d = dx.hypot(dy);
                let cov = (rad - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let nv = val * cov;
                    let slot = &mut img.data[row + px as usize];
                    if nv > *slot {
                        *slot = nv;
                    }
                }
            }
        }
    };

    if pts.len() == 1 {
        draw_disk(img, pts[0].0, pts[0].1);
        return;
    }

    for seg in pts.windows(2) {
        let (x0, y0) = seg[0];
        let (x1, y1) = seg[1];
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = dx * dx + dy * dy;
        if len2 < 1e-8 {
            draw_disk(img, x0, y0);
            continue;
        }
        let inv_len2 = 1.0 / len2;

        let min_y = (y0.min(y1) - rad).floor().max(0.0) as isize;
        let max_y = (y0.max(y1) + rad).ceil().min((h - 1) as f32) as isize;
        let seg_x_lo = x0.min(x1) - rad;
        let seg_x_hi = x0.max(x1) + rad;

        for py in min_y..=max_y {
            let yf = py as f32;
            let (xs_lo, xs_hi) = if dy.abs() < 1e-4 {
                (seg_x_lo, seg_x_hi)
            } else {
                let ta = ((yf - rad - y0) / dy).clamp(0.0, 1.0);
                let tb = ((yf + rad - y0) / dy).clamp(0.0, 1.0);
                let xa = x0 + ta * dx;
                let xb = x0 + tb * dx;
                (xa.min(xb) - rad, xa.max(xb) + rad)
            };

            let px0 = xs_lo.floor().max(0.0) as isize;
            let px1 = xs_hi.ceil().min((w - 1) as f32) as isize;
            if px0 > px1 {
                continue;
            }
            let row = (py as usize) * w;
            for px in px0..=px1 {
                let xf = px as f32;
                let t = (((xf - x0) * dx + (yf - y0) * dy) * inv_len2).clamp(0.0, 1.0);
                let cx = x0 + t * dx;
                let cy = y0 + t * dy;
                let d = (xf - cx).hypot(yf - cy);
                let cov = (rad - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let nv = val * cov;
                    let slot = &mut img.data[row + px as usize];
                    if nv > *slot {
                        *slot = nv;
                    }
                }
            }
        }
    }
}

/// Scanline polygon rasterizer (even-odd fill rule).
pub fn draw_polygon_fill(img: &mut GrayImg, pts: &[(f32, f32)], val: f32) {
    let n = pts.len();
    if n < 3 || img.w == 0 || img.h == 0 {
        return;
    }
    let w = img.w;
    let h = img.h;

    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(_, y) in pts {
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let y0 = min_y.floor().max(0.0) as isize;
    let y1 = max_y.ceil().min((h - 1) as f32) as isize;
    if y0 > y1 {
        return;
    }

    let mut xs: Vec<f32> = Vec::with_capacity(n);
    for py in y0..=y1 {
        let yf = py as f32 + 0.5;
        xs.clear();
        for i in 0..n {
            let (ax, ay) = pts[i];
            let (bx, by) = pts[(i + 1) % n];
            if (ay <= yf && by > yf) || (by <= yf && ay > yf) {
                let t = (yf - ay) / (by - ay);
                xs.push(ax + t * (bx - ax));
            }
        }
        if xs.len() < 2 {
            continue;
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        let row = (py as usize) * w;
        for pair in xs.chunks_exact(2) {
            let xa = pair[0];
            let xb = pair[1];
            if xb <= xa || xb < 0.0 || xa >= w as f32 {
                continue;
            }
            let x_start = xa.floor().max(0.0) as usize;
            let x_end = (xb - 1e-6).floor().max(0.0).min((w - 1) as f32) as usize;
            if x_start <= x_end {
                for x in x_start..=x_end {
                    img.data[row + x] = val;
                }
            }
        }
    }
}

/// Filled axis-aligned ellipse rasterizer.
pub fn draw_ellipse_fill(img: &mut GrayImg, cx: f32, cy: f32, rx: f32, ry: f32, val: f32) {
    if rx <= 0.0 || ry <= 0.0 || img.w == 0 || img.h == 0 {
        return;
    }
    let w = img.w;
    let h = img.h;
    let inv_rx = 1.0 / rx;
    let inv_ry = 1.0 / ry;

    let y0 = (cy - ry).floor().max(0.0) as isize;
    let y1 = (cy + ry).ceil().min((h - 1) as f32) as isize;
    let x0 = (cx - rx).floor().max(0.0) as isize;
    let x1 = (cx + rx).ceil().min((w - 1) as f32) as isize;

    for py in y0..=y1 {
        let dy = (py as f32 - cy) * inv_ry;
        let dy2 = dy * dy;
        if dy2 > 1.0 {
            continue;
        }
        let row = (py as usize) * w;
        for px in x0..=x1 {
            let dx = (px as f32 - cx) * inv_rx;
            if dx * dx + dy2 <= 1.0 {
                img.data[row + px as usize] = val;
            }
        }
    }
}

// ============================================================================
// 8. Image I/O, JPEG Roundtrip, .f32 & .npz Bank Reader
// ============================================================================

pub fn load_rgb_image(path: &Path) -> Result<RgbImg> {
    let dyn_img = image::open(path)
        .with_context(|| format!("failed to open RGB image '{}'", path.display()))?;
    Ok(dynamic_to_rgb(&dyn_img))
}

pub fn load_rgba_image(path: &Path) -> Result<(RgbImg, GrayImg)> {
    let dyn_img = image::open(path)
        .with_context(|| format!("failed to open RGBA image '{}'", path.display()))?;
    match dyn_img {
        DynamicImage::ImageLuma16(buf) => {
            let w = buf.width() as usize;
            let h = buf.height() as usize;
            let raw = buf.into_raw();
            let max_v = raw.iter().copied().max().unwrap_or(0);
            let inv = if max_v > 255 {
                1.0 / 65535.0
            } else {
                1.0 / 255.0
            };
            let mut rgb = Vec::with_capacity(w * h * 3);
            for &v in &raw {
                let f = v as f32 * inv;
                rgb.push(f);
                rgb.push(f);
                rgb.push(f);
            }
            Ok((RgbImg { w, h, data: rgb }, GrayImg::filled(w, h, 1.0)))
        }
        DynamicImage::ImageRgb16(buf) => {
            let w = buf.width() as usize;
            let h = buf.height() as usize;
            let data = buf
                .into_raw()
                .into_iter()
                .map(|v| v as f32 / 65535.0)
                .collect();
            Ok((RgbImg { w, h, data }, GrayImg::filled(w, h, 1.0)))
        }
        DynamicImage::ImageRgba16(buf) => {
            let w = buf.width() as usize;
            let h = buf.height() as usize;
            let raw = buf.into_raw();
            let mut rgb = Vec::with_capacity(w * h * 3);
            let mut alpha = Vec::with_capacity(w * h);
            for px in raw.chunks_exact(4) {
                rgb.push(px[0] as f32 / 65535.0);
                rgb.push(px[1] as f32 / 65535.0);
                rgb.push(px[2] as f32 / 65535.0);
                alpha.push(px[3] as f32 / 65535.0);
            }
            Ok((RgbImg { w, h, data: rgb }, GrayImg { w, h, data: alpha }))
        }
        other => {
            let rgba = other.to_rgba8();
            let w = rgba.width() as usize;
            let h = rgba.height() as usize;
            let raw = rgba.into_raw();
            let mut rgb = Vec::with_capacity(w * h * 3);
            let mut alpha = Vec::with_capacity(w * h);
            for px in raw.chunks_exact(4) {
                rgb.push(px[0] as f32 / 255.0);
                rgb.push(px[1] as f32 / 255.0);
                rgb.push(px[2] as f32 / 255.0);
                alpha.push(px[3] as f32 / 255.0);
            }
            Ok((RgbImg { w, h, data: rgb }, GrayImg { w, h, data: alpha }))
        }
    }
}

fn dynamic_to_rgb(dyn_img: &DynamicImage) -> RgbImg {
    match dyn_img {
        DynamicImage::ImageLuma16(buf) => {
            let w = buf.width() as usize;
            let h = buf.height() as usize;
            let raw = buf.as_raw();
            let max_v = raw.iter().copied().max().unwrap_or(0);
            let inv = if max_v > 255 {
                1.0 / 65535.0
            } else {
                1.0 / 255.0
            };
            let mut data = Vec::with_capacity(w * h * 3);
            for &v in raw {
                let f = v as f32 * inv;
                data.push(f);
                data.push(f);
                data.push(f);
            }
            RgbImg { w, h, data }
        }
        DynamicImage::ImageRgb16(buf) => {
            let w = buf.width() as usize;
            let h = buf.height() as usize;
            let data = buf
                .as_raw()
                .iter()
                .map(|&v| v as f32 / 65535.0)
                .collect();
            RgbImg { w, h, data }
        }
        DynamicImage::ImageRgba16(buf) => {
            let w = buf.width() as usize;
            let h = buf.height() as usize;
            let mut data = Vec::with_capacity(w * h * 3);
            for px in buf.as_raw().chunks_exact(4) {
                data.push(px[0] as f32 / 65535.0);
                data.push(px[1] as f32 / 65535.0);
                data.push(px[2] as f32 / 65535.0);
            }
            RgbImg { w, h, data }
        }
        other => {
            let rgb = other.to_rgb8();
            let w = rgb.width() as usize;
            let h = rgb.height() as usize;
            let raw = rgb.into_raw();
            let mut data = vec![0.0f32; raw.len()];
            data.par_chunks_mut(4096 * 3)
                .zip(raw.par_chunks(4096 * 3))
                .for_each(|(dst, src)| {
                    const INV255: f32 = 1.0 / 255.0;
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s as f32 * INV255;
                    }
                });
            RgbImg { w, h, data }
        }
    }
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

pub fn save_rgb_image(path: &Path, img: &RgbImg, quality: u8) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory '{}'", parent.display())
            })?;
        }
    }

    let mut u8_rgb = vec![0u8; img.data.len()];
    u8_rgb
        .par_chunks_mut(4096 * 3)
        .zip(img.data.par_chunks(4096 * 3))
        .for_each(|(dst, src)| {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = f32_to_u8(s);
            }
        });
    let is_grey = u8_rgb
        .par_chunks_exact(3)
        .all(|px| px[0] == px[1] && px[1] == px[2]);

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let w = img.w as u32;
    let h = img.h as u32;

    if ext == "jpg" || ext == "jpeg" {
        let w16 = u16::try_from(img.w)
            .map_err(|_| anyhow!("JPEG width {} exceeds 65535", img.w))?;
        let h16 = u16::try_from(img.h)
            .map_err(|_| anyhow!("JPEG height {} exceeds 65535", img.h))?;
        let q = quality.clamp(1, 100);
        let file = File::create(path)
            .with_context(|| format!("failed to create JPEG file '{}'", path.display()))?;
        let mut writer = BufWriter::new(file);
        let mut enc = JpegEncoder::new(&mut writer, q);
        if is_grey {
            let mut luma = vec![0u8; img.w * img.h];
            luma.par_chunks_mut(4096)
                .zip(u8_rgb.par_chunks(4096 * 3))
                .for_each(|(dst, src)| {
                    for (d, px) in dst.iter_mut().zip(src.chunks_exact(3)) {
                        *d = px[0];
                    }
                });
            enc.encode(&luma, w16, h16, JpegColorType::Luma)
                .with_context(|| format!("failed to encode grayscale JPEG '{}'", path.display()))?;
        } else {
            enc.set_sampling_factor(if q >= 90 {
                SamplingFactor::F_1_1
            } else {
                SamplingFactor::F_2_2
            });
            enc.encode(&u8_rgb, w16, h16, JpegColorType::Rgb)
                .with_context(|| format!("failed to encode RGB JPEG '{}'", path.display()))?;
        }
        writer.flush()?;
    } else if is_grey {
        let mut luma = vec![0u8; img.w * img.h];
        luma.par_chunks_mut(4096)
            .zip(u8_rgb.par_chunks(4096 * 3))
            .for_each(|(dst, src)| {
                for (d, px) in dst.iter_mut().zip(src.chunks_exact(3)) {
                    *d = px[0];
                }
            });
        let gray_img = GrayImage::from_raw(w, h, luma)
            .ok_or_else(|| anyhow!("invalid GrayImage dimensions {}x{}", w, h))?;
        gray_img
            .save(path)
            .with_context(|| format!("failed to save grayscale image '{}'", path.display()))?;
    } else {
        let rgb_img = RgbImage::from_raw(w, h, u8_rgb)
            .ok_or_else(|| anyhow!("invalid RgbImage dimensions {}x{}", w, h))?;
        rgb_img
            .save(path)
            .with_context(|| format!("failed to save RGB image '{}'", path.display()))?;
    }

    Ok(())
}

pub fn jpeg_roundtrip(img: &RgbImg, quality: u8, grey: bool) -> RgbImg {
    if img.w == 0 || img.h == 0 {
        return img.clone();
    }
    let (Ok(w16), Ok(h16)) = (u16::try_from(img.w), u16::try_from(img.h)) else {
        return img.clone();
    };
    let q = quality.clamp(1, 100);
    let mut buf: Vec<u8> = Vec::with_capacity((img.w * img.h) / 2 + 1024);

    let encode_ok = {
        let mut enc = JpegEncoder::new(&mut buf, q);
        if grey {
            let mut luma = vec![0u8; img.w * img.h];
            luma.par_chunks_mut(4096)
                .zip(img.data.par_chunks(4096 * 3))
                .for_each(|(dst, src)| {
                    for (d, px) in dst.iter_mut().zip(src.chunks_exact(3)) {
                        let avg = (f32_to_u8(px[0]) as f32
                            + f32_to_u8(px[1]) as f32
                            + f32_to_u8(px[2]) as f32)
                            / 3.0;
                        *d = avg.round().clamp(0.0, 255.0) as u8;
                    }
                });
            enc.encode(&luma, w16, h16, JpegColorType::Luma).is_ok()
        } else {
            let mut rgb = vec![0u8; img.data.len()];
            rgb.par_chunks_mut(4096 * 3)
                .zip(img.data.par_chunks(4096 * 3))
                .for_each(|(dst, src)| {
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = f32_to_u8(s);
                    }
                });
            enc.set_sampling_factor(SamplingFactor::F_2_2);
            enc.encode(&rgb, w16, h16, JpegColorType::Rgb).is_ok()
        }
    };

    if !encode_ok {
        return img.clone();
    }

    match image::load_from_memory_with_format(&buf, ImageFormat::Jpeg) {
        Ok(decoded) => dynamic_to_rgb(&decoded),
        Err(_) => img.clone(),
    }
}

pub fn load_f32_gray(path: &Path, w: usize, h: usize) -> Result<GrayImg> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read f32 file '{}'", path.display()))?;
    let expected = w * h * 4;
    if bytes.len() != expected {
        bail!(
            "f32 file '{}' has {} bytes, expected {} ({}x{}x4)",
            path.display(),
            bytes.len(),
            expected,
            w,
            h
        );
    }
    let mut data = Vec::with_capacity(w * h);
    for chunk in bytes.chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(GrayImg { w, h, data })
}

pub fn save_f32_gray(path: &Path, img: &GrayImg) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory '{}'", parent.display())
            })?;
        }
    }
    let file = File::create(path)
        .with_context(|| format!("failed to create f32 file '{}'", path.display()))?;
    let mut writer = BufWriter::new(file);
    for &v in &img.data {
        writer.write_all(&v.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

#[derive(Clone, Debug)]
pub struct TextureBank {
    pub patches: Vec<RgbImg>,
    pub ppmm: Option<f32>,
}

enum NpyData {
    U8(Vec<u8>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

struct NpyArray {
    shape: Vec<usize>,
    data: NpyData,
}

impl NpyArray {
    fn as_scalar_f32(&self) -> Result<f32> {
        match &self.data {
            NpyData::F32(v) if !v.is_empty() => Ok(v[0]),
            NpyData::F64(v) if !v.is_empty() => Ok(v[0] as f32),
            NpyData::U8(v) if !v.is_empty() => Ok(v[0] as f32),
            _ => bail!("empty scalar NPY array"),
        }
    }
}

fn parse_npy(bytes: &[u8]) -> Result<NpyArray> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("invalid NPY magic header");
    }
    let major = bytes[6];
    let (hdr_start, hdr_len) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (10usize, len)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                bail!("truncated NPY v2/v3 header");
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (12usize, len)
        }
        _ => bail!("unsupported NPY major version {}", major),
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        bail!("truncated NPY header payload");
    }
    let hdr = std::str::from_utf8(&bytes[hdr_start..data_start])
        .context("NPY header is not valid UTF-8")?;

    // Extract 'descr' value
    let descr = extract_py_quoted_field(hdr, "descr")
        .ok_or_else(|| anyhow!("missing 'descr' in NPY header: {}", hdr))?;

    // Extract 'fortran_order'
    if hdr.contains("'fortran_order': True") || hdr.contains("\"fortran_order\": True") {
        bail!("Fortran-order NPY arrays are not supported");
    }

    // Extract 'shape' tuple
    let shape = extract_py_shape(hdr)
        .ok_or_else(|| anyhow!("missing 'shape' in NPY header: {}", hdr))?;
    let elem_count: usize = shape.iter().copied().product();
    let payload = &bytes[data_start..];

    let data = match descr.as_str() {
        "|u1" | "<u1" | ">u1" | "u1" => {
            if payload.len() < elem_count {
                bail!("truncated u8 NPY payload");
            }
            NpyData::U8(payload[..elem_count].to_vec())
        }
        "<f4" | "=f4" | "|f4" => {
            if payload.len() < elem_count * 4 {
                bail!("truncated <f4 NPY payload");
            }
            let mut out = Vec::with_capacity(elem_count);
            for c in payload[..elem_count * 4].chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            NpyData::F32(out)
        }
        ">f4" => {
            if payload.len() < elem_count * 4 {
                bail!("truncated >f4 NPY payload");
            }
            let mut out = Vec::with_capacity(elem_count);
            for c in payload[..elem_count * 4].chunks_exact(4) {
                out.push(f32::from_be_bytes([c[0], c[1], c[2], c[3]]));
            }
            NpyData::F32(out)
        }
        "<f8" | "=f8" | "|f8" => {
            if payload.len() < elem_count * 8 {
                bail!("truncated <f8 NPY payload");
            }
            let mut out = Vec::with_capacity(elem_count);
            for c in payload[..elem_count * 8].chunks_exact(8) {
                out.push(f64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]));
            }
            NpyData::F64(out)
        }
        ">f8" => {
            if payload.len() < elem_count * 8 {
                bail!("truncated >f8 NPY payload");
            }
            let mut out = Vec::with_capacity(elem_count);
            for c in payload[..elem_count * 8].chunks_exact(8) {
                out.push(f64::from_be_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]));
            }
            NpyData::F64(out)
        }
        other => bail!("unsupported NPY dtype '{}'", other),
    };

    Ok(NpyArray { shape, data })
}

fn extract_py_quoted_field(hdr: &str, key: &str) -> Option<String> {
    let key_sq = format!("'{}'", key);
    let key_dq = format!("\"{}\"", key);
    let pos = hdr.find(&key_sq).or_else(|| hdr.find(&key_dq))?;
    let after_colon = hdr[pos..].split_once(':')?.1.trim_start();
    let quote = after_colon.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let rest = &after_colon[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_string())
}

fn extract_py_shape(hdr: &str) -> Option<Vec<usize>> {
    let pos = hdr.find("'shape'").or_else(|| hdr.find("\"shape\""))?;
    let after_colon = hdr[pos..].split_once(':')?.1;
    let lparen = after_colon.find('(')?;
    let rparen = after_colon[lparen + 1..].find(')')?;
    let inner = after_colon[lparen + 1..lparen + 1 + rparen].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        dims.push(p.parse::<usize>().ok()?);
    }
    Some(dims)
}

fn read_zip_npy(archive: &mut zip::ZipArchive<File>, name: &str) -> Result<Option<NpyArray>> {
    let mut file = match archive.by_name(name) {
        Ok(f) => f,
        Err(zip::result::ZipError::FileNotFound) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let mut buf = Vec::with_capacity(file.size() as usize);
    file.read_to_end(&mut buf)?;
    Ok(Some(parse_npy(&buf)?))
}

/// Load a NumPy `.npz` texture bank (`patches_u8.npy` + `lo.npy` + `step.npy`, or `patches.npy`),
/// subtracting each patch's per-channel mean.
pub fn load_npz_bank(path: &Path) -> Result<TextureBank> {
    let file = File::open(path)
        .with_context(|| format!("failed to open NPZ bank '{}'", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("failed to read ZIP archive '{}'", path.display()))?;

    let (shape, flat_f32): (Vec<usize>, Vec<f32>) =
        if let Some(patches_u8) = read_zip_npy(&mut archive, "patches_u8.npy")? {
            let lo = read_zip_npy(&mut archive, "lo.npy")?
                .ok_or_else(|| anyhow!("NPZ bank missing lo.npy"))?
                .as_scalar_f32()?;
            let step = read_zip_npy(&mut archive, "step.npy")?
                .ok_or_else(|| anyhow!("NPZ bank missing step.npy"))?
                .as_scalar_f32()?;
            let raw = match patches_u8.data {
                NpyData::U8(v) => v,
                _ => bail!("patches_u8.npy is not uint8"),
            };
            let vals = raw.into_iter().map(|b| (b as f32) * step + lo).collect();
            (patches_u8.shape, vals)
        } else if let Some(patches_f) = read_zip_npy(&mut archive, "patches.npy")? {
            let vals = match patches_f.data {
                NpyData::F32(v) => v,
                NpyData::F64(v) => v.into_iter().map(|x| x as f32).collect(),
                NpyData::U8(v) => v.into_iter().map(|x| x as f32).collect(),
            };
            (patches_f.shape, vals)
        } else {
            bail!(
                "NPZ bank '{}' contains neither patches_u8.npy nor patches.npy",
                path.display()
            );
        };

    if shape.len() != 4 || shape[3] != 3 {
        bail!("expected patch array shape (N, H, W, 3), got {:?}", shape);
    }
    let (n, ph, pw) = (shape[0], shape[1], shape[2]);
    let patch_len = ph * pw * 3;
    let npix = (ph * pw) as f64;

    let mut patches = Vec::with_capacity(n);
    for i in 0..n {
        let mut data = flat_f32[i * patch_len..(i + 1) * patch_len].to_vec();
        // Subtract per-patch channel mean
        if npix > 0.0 {
            let (mut sr, mut sg, mut sb) = (0.0_f64, 0.0_f64, 0.0_f64);
            for px in data.chunks_exact(3) {
                sr += px[0] as f64;
                sg += px[1] as f64;
                sb += px[2] as f64;
            }
            let mr = (sr / npix) as f32;
            let mg = (sg / npix) as f32;
            let mb = (sb / npix) as f32;
            for px in data.chunks_exact_mut(3) {
                px[0] -= mr;
                px[1] -= mg;
                px[2] -= mb;
            }
        }
        patches.push(RgbImg {
            w: pw,
            h: ph,
            data,
        });
    }

    let ppmm = match read_zip_npy(&mut archive, "ppmm.npy")? {
        Some(arr) => Some(arr.as_scalar_f32()?),
        None => None,
    };

    Ok(TextureBank { patches, ppmm })
}

// ============================================================================
// 9. Percentiles & Quantiles
// ============================================================================

/// Compact non-NaN elements to the front of `vals` in-place (no writes if there are no NaNs).
fn strip_nans_in_place(vals: &mut [f32]) -> &mut [f32] {
    let mut write = 0;
    let mut has_nan = false;
    for i in 0..vals.len() {
        let v = vals[i];
        if v.is_nan() {
            has_nan = true;
        } else {
            if has_nan {
                vals[write] = v;
            }
            write += 1;
        }
    }
    &mut vals[..write]
}

fn percentile_mut_clean(v: &mut [f32], q: f64) -> f32 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return v[0];
    }
    let frac = (q / 100.0).clamp(0.0, 1.0);
    let pos = frac * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let (_, &mut vlo, right) = v.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    if lo == hi {
        return vlo;
    }
    let vhi = right.iter().copied().fold(f32::INFINITY, f32::min);
    let t = pos - lo as f64;
    (vlo as f64 * (1.0 - t) + vhi as f64 * t) as f32
}

/// Linear-interpolated percentile (`q` in `0.0..=100.0`) in O(N) average time, matching `np.percentile`.
pub fn percentile(vals: &[f32], q: f64) -> f32 {
    let mut v: Vec<f32> = vals.iter().copied().filter(|x| !x.is_nan()).collect();
    percentile_mut_clean(&mut v, q)
}

/// In-place O(N) linear-interpolated percentile (`q` in `0.0..=100.0`), zero-copy.
pub fn percentile_mut(vals: &mut [f32], q: f32) -> f32 {
    let v = strip_nans_in_place(vals);
    percentile_mut_clean(v, q as f64)
}

/// In-place O(N) pair of linear-interpolated percentiles (`q1`, `q2` in `0.0..=100.0`), zero-copy.
pub fn percentiles_pair_mut(vals: &mut [f32], q1: f32, q2: f32) -> (f32, f32) {
    let v = strip_nans_in_place(vals);
    let n = v.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    if n == 1 {
        return (v[0], v[0]);
    }

    let swapped = q1 > q2;
    let (qa, qb) = if swapped {
        (q2 as f64, q1 as f64)
    } else {
        (q1 as f64, q2 as f64)
    };

    let pos_a = (qa / 100.0).clamp(0.0, 1.0) * (n - 1) as f64;
    let lo_a = pos_a.floor() as usize;
    let hi_a = pos_a.ceil() as usize;
    let t_a = pos_a - lo_a as f64;

    let pos_b = (qb / 100.0).clamp(0.0, 1.0) * (n - 1) as f64;
    let lo_b = pos_b.floor() as usize;
    let hi_b = pos_b.ceil() as usize;
    let t_b = pos_b - lo_b as f64;

    let (_, &mut vlo_a, right) = v.select_nth_unstable_by(lo_a, |a, b| a.total_cmp(b));
    let res_a = if lo_a == hi_a {
        vlo_a
    } else {
        let vhi_a = right.iter().copied().fold(f32::INFINITY, f32::min);
        (vlo_a as f64 * (1.0 - t_a) + vhi_a as f64 * t_a) as f32
    };

    let res_b = if lo_b == lo_a {
        if lo_b == hi_b {
            vlo_a
        } else {
            let vhi_b = right.iter().copied().fold(f32::INFINITY, f32::min);
            (vlo_a as f64 * (1.0 - t_b) + vhi_b as f64 * t_b) as f32
        }
    } else {
        let (_, &mut vlo_b, right2) =
            right.select_nth_unstable_by(lo_b - lo_a - 1, |a, b| a.total_cmp(b));
        if lo_b == hi_b {
            vlo_b
        } else {
            let vhi_b = right2.iter().copied().fold(f32::INFINITY, f32::min);
            (vlo_b as f64 * (1.0 - t_b) + vhi_b as f64 * t_b) as f32
        }
    };

    if swapped {
        (res_b, res_a)
    } else {
        (res_a, res_b)
    }
}

/// Linear-interpolated quantile (`q` in `0.0..=1.0`) in O(N) average time, matching `np.quantile`.
pub fn quantile_f64(vals: &[f64], q: f64) -> f64 {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| !x.is_nan()).collect();
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return v[0];
    }
    let frac = q.clamp(0.0, 1.0);
    let pos = frac * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let (_, &mut vlo, right) = v.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    if lo == hi {
        return vlo;
    }
    let vhi = right.iter().copied().fold(f64::INFINITY, f64::min);
    let t = pos - lo as f64;
    vlo * (1.0 - t) + vhi * t
}

/// In-place O(N) exact median of `f32` values (zero-copy).
pub fn median_f32_mut(vals: &mut [f32]) -> f32 {
    let v = strip_nans_in_place(vals);
    if v.is_empty() {
        return 0.0;
    }
    let n = v.len();
    let mid = n / 2;
    let (left, &mut m_hi, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        m_hi
    } else {
        let m_lo = left.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        0.5 * (m_lo + m_hi)
    }
}

/// Exact median of `f32` values in O(N) average time.
pub fn median_f32(vals: &[f32]) -> f32 {
    let mut v: Vec<f32> = vals.iter().copied().filter(|x| !x.is_nan()).collect();
    median_f32_mut(&mut v)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_srgb_linear_roundtrip() {
        for i in 0..=255 {
            let s = i as f32 / 255.0;
            let lin = srgb_to_linear_val(s);
            let back = linear_to_srgb_val(lin);
            assert!(
                (s - back).abs() < 1e-5,
                "roundtrip failed at {}: got {}",
                s,
                back
            );
        }
        // Check exact threshold region
        assert!((srgb_to_linear_val(0.04045) - 0.04045 / 12.92).abs() < 1e-7);
        assert!((linear_to_srgb_val(0.0031308) - 0.0031308 * 12.92).abs() < 1e-7);
    }

    #[test]
    fn test_rgb_to_lab_and_ciede2000() {
        // White D65 -> L=100, a=0, b=0
        let lab_white = rgb_to_lab([1.0, 1.0, 1.0]);
        assert!((lab_white[0] - 100.0).abs() < 1e-3, "L={}", lab_white[0]);
        assert!(lab_white[1].abs() < 1e-2, "a={}", lab_white[1]);
        assert!(lab_white[2].abs() < 1e-2, "b={}", lab_white[2]);

        // Black -> L=0, a=0, b=0
        let lab_black = rgb_to_lab([0.0, 0.0, 0.0]);
        assert!(lab_black[0].abs() < 1e-6);
        assert!(lab_black[1].abs() < 1e-6);
        assert!(lab_black[2].abs() < 1e-6);

        // Sharma et al. (2005) CIEDE2000 reference test pair #1:
        // (50.0, 2.6772, -79.7751) vs (50.0, 0.0, -82.7485) -> 2.0425
        let de1 = delta_e2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]);
        assert!((de1 - 2.0425).abs() < 1e-4, "de1={}", de1);

        // Identical colours -> 0
        assert!(delta_e2000([60.0, 10.0, -20.0], [60.0, 10.0, -20.0]).abs() < 1e-12);
    }

    #[test]
    fn test_ndtr_ndtri_roundtrip() {
        assert!((ndtr(0.0) - 0.5).abs() < 1e-7);
        assert!((ndtr(1.0) - 0.841_344_7).abs() < 2e-7);
        assert!((ndtr(-1.0) - 0.15865525).abs() < 2e-7);
        assert!((ndtr(1.959964) - 0.975).abs() < 2e-7);

        let probs = [1e-6, 1e-4, 0.001, 0.01, 0.02425, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97575, 0.99, 0.999, 0.9999];
        for &p in &probs {
            let z = ndtri(p);
            let p_back = ndtr(z as f32) as f64;
            assert!(
                (p - p_back).abs() < 2e-6,
                "ndtr(ndtri({})) = {} (z={})",
                p,
                p_back,
                z
            );
        }
        assert!((ndtri(0.5)).abs() < 1e-12);
        assert!((ndtri(0.975) - 1.959963984540054).abs() < 1e-8);
    }

    #[test]
    fn test_gaussian_mass_and_symmetry() {
        let mut img = GrayImg::zeros(31, 31);
        img.set(15, 15, 1.0);
        let blurred = gaussian_filter_gray(&img, 2.5, 2.5, BorderMode::Constant(0.0));
        let mass: f64 = blurred.data.iter().map(|&v| v as f64).sum();
        assert!((mass - 1.0).abs() < 1e-4, "mass={}", mass);

        // Symmetry check
        for y in 0..31 {
            for x in 0..31 {
                let a = blurred.get(x, y);
                let b = blurred.get(30 - x, y);
                let c = blurred.get(x, 30 - y);
                let d = blurred.get(y, x);
                assert!((a - b).abs() < 1e-6);
                assert!((a - c).abs() < 1e-6);
                assert!((a - d).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_distance_transform_edt() {
        // 7x7 mask: all true except single false at center (3, 3)
        let w = 7;
        let h = 7;
        let mut mask = vec![true; w * h];
        mask[3 * w + 3] = false;
        let edt = distance_transform_edt(&mask, w, h);
        for y in 0..h {
            for x in 0..w {
                let expected = ((x as f32 - 3.0).powi(2) + (y as f32 - 3.0).powi(2)).sqrt();
                assert!(
                    (edt.get(x, y) - expected).abs() < 1e-5,
                    "edt({}, {}) = {}, expected {}",
                    x,
                    y,
                    edt.get(x, y),
                    expected
                );
            }
        }

        // 5x5 solid square inside 9x9 background -> center has distance 3 to nearest false
        let (w2, h2) = (9, 9);
        let mut m2 = vec![false; w2 * h2];
        for y in 2..7 {
            for x in 2..7 {
                m2[y * w2 + x] = true;
            }
        }
        let edt2 = distance_transform_edt(&m2, w2, h2);
        assert!((edt2.get(4, 4) - 3.0).abs() < 1e-5);
        assert!((edt2.get(2, 2) - 1.0).abs() < 1e-5);
        assert_eq!(edt2.get(0, 0), 0.0);
    }

    #[test]
    fn test_connected_components_and_fill_holes() {
        // 7x7 hollow square (ring) + separate diagonal pixel
        let (w, h) = (7, 7);
        let mut mask = vec![false; w * h];
        for y in 1..=5 {
            for x in 1..=5 {
                if y == 1 || y == 5 || x == 1 || x == 5 {
                    mask[y * w + x] = true;
                }
            }
        }
        // Hole at (2..=4, 2..=4) should be filled
        let filled = binary_fill_holes(&mask, w, h);
        for y in 0..h {
            for x in 0..w {
                let inside = (1..=5).contains(&x) && (1..=5).contains(&y);
                assert_eq!(filled[y * w + x], inside, "mismatch at ({},{})", x, y);
            }
        }

        // Two components touching only diagonally
        let mut diag = vec![false; 25];
        diag[5 + 1] = true;
        diag[2 * 5 + 2] = true;
        let (lab4, n4) = connected_components(&diag, 5, 5, false);
        assert_eq!(n4, 2);
        let bboxes = component_bboxes(&lab4, 5, 5, n4);
        assert_eq!(bboxes[1], Some((1, 1, 2, 2)));
        assert_eq!(bboxes[2], Some((2, 2, 3, 3)));

        let (_lab8, n8) = connected_components(&diag, 5, 5, true);
        assert_eq!(n8, 1);
    }

    #[test]
    fn test_morphology_iter_and_box() {
        let (w, h) = (9, 9);
        let mask = vec![true; w * h];
        let er = binary_erosion_iter(&mask, w, h, 2);
        // Center (4,4) has L1 distance 5 to border -> survives
        assert!(er[4 * w + 4]);
        // (1,4) has L1 distance 2 to left border -> eroded (not > 2)
        assert!(!er[4 * w + 1]);
        // (2,4) has L1 distance 3 -> survives
        assert!(er[4 * w + 2]);

        let mut pt = vec![false; w * h];
        pt[4 * w + 4] = true;
        let dil = binary_dilation_iter(&pt, w, h, 2);
        for y in 0..h {
            for x in 0..w {
                let l1 = x.abs_diff(4) + y.abs_diff(4);
                assert_eq!(dil[y * w + x], l1 <= 2);
            }
        }
    }

    #[test]
    fn test_load_npz_bank() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let bank_path = manifest_dir
            .join("..")
            .join("presets")
            .join("banks")
            .join("science-mechanics-1960-backpage.npz");
        let bank = load_npz_bank(&bank_path).expect("failed to load npz bank");
        assert_eq!(bank.patches.len(), 24);
        for p in &bank.patches {
            assert_eq!((p.w, p.h), (64, 64));
            for c in 0..3 {
                let ch = p.channel(c);
                assert!(
                    ch.mean().abs() < 1e-5,
                    "patch channel {} mean not zero: {}",
                    c,
                    ch.mean()
                );
            }
        }
        assert!(bank.ppmm.is_some());
        assert!(bank.ppmm.unwrap() > 1.0);
    }

    #[test]
    fn test_smooth_noise_and_percentiles() {
        let mut rng = rng_for(42, "paper");
        let n = smooth_noise(64, 64, 4.0, (1.0, 1.0), &mut rng);
        assert_eq!((n.w, n.h), (64, 64));
        assert!(n.mean().abs() < 1e-5);
        assert!((n.std() - 1.0).abs() < 1e-4);

        let vals = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        assert!((percentile(&vals, 0.0) - 1.0).abs() < 1e-6);
        assert!((percentile(&vals, 50.0) - 3.0).abs() < 1e-6);
        assert!((percentile(&vals, 25.0) - 2.0).abs() < 1e-6);
        assert!((median_f32(&vals) - 3.0).abs() < 1e-6);
        assert!((median_f32(&[1.0, 2.0, 3.0, 4.0]) - 2.5).abs() < 1e-6);
        assert!((quantile_f64(&[10.0, 20.0, 30.0, 40.0], 0.5) - 25.0).abs() < 1e-12);
    }

    #[test]
    fn test_filters_and_derivatives() {
        // Uniform filter preserves constant and averages impulse
        let c = GrayImg::filled(16, 16, 0.75);
        let u = uniform_filter_gray(&c, 5);
        assert!((u.min() - 0.75).abs() < 1e-5 && (u.max() - 0.75).abs() < 1e-5);

        // Min/Max filter on impulse
        let mut imp = GrayImg::zeros(9, 9);
        imp.set(4, 4, 1.0);
        let mx = max_filter_gray(&imp, 3);
        for y in 0usize..9 {
            for x in 0usize..9 {
                let expected = if x.abs_diff(4) <= 1 && y.abs_diff(4) <= 1 {
                    1.0
                } else {
                    0.0
                };
                assert_eq!(mx.get(x, y), expected);
            }
        }
        let mn = min_filter_gray(&mx, 3);
        assert_eq!(mn.get(4, 4), 1.0);
        assert_eq!(mn.get(3, 4), 0.0);

        // Median filter kills isolated salt noise
        let med = median_filter_gray(&imp, 3);
        assert_eq!(med.get(4, 4), 0.0);

        // Sobel and gradient on linear ramp f(x, y) = 2x + 3y
        let mut ramp = GrayImg::zeros(10, 10);
        for y in 0..10 {
            for x in 0..10 {
                ramp.set(x, y, 2.0 * x as f32 + 3.0 * y as f32);
            }
        }
        let (gy, gx) = gradient_gray(&ramp);
        for y in 0..10 {
            for x in 0..10 {
                assert!((gx.get(x, y) - 2.0).abs() < 1e-5);
                assert!((gy.get(x, y) - 3.0).abs() < 1e-5);
            }
        }
        let (sgy, sgx) = sobel_gray(&ramp);
        // Interior: sobel_x = 8 * df/dx = 16, sobel_y = 8 * df/dy = 24
        assert!((sgx.get(5, 5) - 16.0).abs() < 1e-4);
        assert!((sgy.get(5, 5) - 24.0).abs() < 1e-4);

        // Gaussian 1D & RGB
        let g1 = gaussian_filter_1d(&[0.0, 0.0, 1.0, 0.0, 0.0], 1.0, BorderMode::Constant(0.0));
        assert!((g1[2] - g1[2]).abs() < 1e-6);
        assert!((g1[1] - g1[3]).abs() < 1e-6);
        let rgb = RgbImg::filled(8, 8, [0.2, 0.5, 0.8]);
        let brgb = gaussian_filter_rgb(&rgb, 1.5, 1.5, BorderMode::Reflect);
        let px = brgb.get(4, 4);
        assert!((px[0] - 0.2).abs() < 1e-5);
        assert!((px[1] - 0.5).abs() < 1e-5);
        assert!((px[2] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn test_resampling_shift_and_drawing() {
        // Resize box preserves total mean on exact 2x downsample
        let mut g = GrayImg::zeros(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                g.set(x, y, (x + y) as f32);
            }
        }
        let down = resize_box_gray(&g, 4, 4);
        let bm = block_mean_gray(&g, 2);
        for y in 0..4 {
            for x in 0..4 {
                assert!((down.get(x, y) - bm.get(x, y)).abs() < 1e-5);
            }
        }

        // Shift by (dx=2, dy=1) moves pixel (2, 2) to (4, 3)
        let mut dot = GrayImg::zeros(10, 10);
        dot.set(2, 2, 1.0);
        let sh = shift_gray(&dot, 2.0, 1.0, BorderMode::Constant(0.0));
        assert!((sh.get(4, 3) - 1.0).abs() < 1e-6);
        assert!((sh.get(2, 2)).abs() < 1e-6);

        // Drawing helpers
        let mut canvas = GrayImg::zeros(20, 20);
        draw_polyline_max(&mut canvas, &[(2.0, 10.0), (17.0, 10.0)], 0.8, 1.0);
        assert!((canvas.get(10, 10) - 0.8).abs() < 1e-5);
        draw_polygon_fill(
            &mut canvas,
            &[(2.0, 2.0), (7.0, 2.0), (7.0, 7.0), (2.0, 7.0)],
            0.5,
        );
        assert!((canvas.get(4, 4) - 0.5).abs() < 1e-5);
        draw_ellipse_fill(&mut canvas, 15.0, 15.0, 3.0, 2.0, 0.9);
        assert!((canvas.get(15, 15) - 0.9).abs() < 1e-5);
    }

    #[test]
    fn test_jpeg_and_io_roundtrip() {
        let mut img = RgbImg::zeros(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                img.set(x, y, [x as f32 / 31.0, y as f32 / 31.0, 0.5]);
            }
        }
        let rt = jpeg_roundtrip(&img, 95, false);
        assert_eq!((rt.w, rt.h), (32, 32));
        let rt_grey = jpeg_roundtrip(&img, 85, true);
        let px = rt_grey.get(16, 16);
        assert!((px[0] - px[1]).abs() < 1e-6 && (px[1] - px[2]).abs() < 1e-6);

        // Test temp PNG & f32 roundtrip
        let tmp_dir = std::env::temp_dir().join("papel_img_test");
        let png_path = tmp_dir.join("test.png");
        let jpg_path = tmp_dir.join("test.jpg");
        let f32_path = tmp_dir.join("test.f32");
        save_rgb_image(&png_path, &img, 92).expect("save png");
        let loaded = load_rgb_image(&png_path).expect("load png");
        assert_eq!((loaded.w, loaded.h), (32, 32));
        let (rgba_rgb, rgba_a) = load_rgba_image(&png_path).expect("load rgba");
        assert_eq!((rgba_rgb.w, rgba_a.w), (32, 32));
        assert!((rgba_a.min() - 1.0).abs() < 1e-5);
        save_rgb_image(&jpg_path, &img, 90).expect("save jpg");
        let _ = load_rgb_image(&jpg_path).expect("load jpg");

        let g = luminance_img(&img);
        save_f32_gray(&f32_path, &g).expect("save f32");
        let g2 = load_f32_gray(&f32_path, g.w, g.h).expect("load f32");
        assert_eq!(g.data, g2.data);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_rng_poisson_and_all_banks() {
        let mut rng = rng_for(123, "test");
        assert_eq!(rand_poisson(&mut rng, 0.0), 0);
        assert_eq!(rand_poisson(&mut rng, -5.0), 0);
        let p_big = rand_poisson(&mut rng, 2.0e7);
        assert!(p_big > 19_000_000 && p_big < 21_000_000);

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let banks_dir = manifest_dir.join("..").join("presets").join("banks");
        for name in [
            "general-weekly-1962-4c.npz",
            "literary-weekly-1960-bw.npz",
            "mail-order-catalog-1963.npz",
            "newspaper-1961.npz",
            "science-mechanics-1960-backpage.npz",
        ] {
            let b = load_npz_bank(&banks_dir.join(name)).expect(name);
            assert!(!b.patches.is_empty());
            assert!(b.ppmm.is_some());
        }
    }

    #[test]
    fn test_resize_box_and_lanczos_exact_pil() {
        // 4x5 -> 2x3 PIL.Image.BOX exact reference
        let a45 = GrayImg::from_vec(5, 4, (1..=20).map(|v| v as f32).collect());
        let b23 = resize_box_gray(&a45, 3, 2);
        let ref_b23 = [4.0f32, 5.5, 7.0, 14.0, 15.5, 17.0];
        for (got, exp) in b23.data.iter().zip(ref_b23.iter()) {
            assert!((got - exp).abs() < 1e-5, "BOX 4x5->2x3: {} vs {}", got, exp);
        }

        // 10x10 -> 4x3 (w=3, h=4) PIL.Image.BOX exact reference
        let a10 = GrayImg::from_vec(10, 10, (1..=100).map(|v| v as f32).collect());
        let b43 = resize_box_gray(&a10, 3, 4);
        let ref_b43 = [
            12.0f32, 15.5, 19.0, 37.0, 40.5, 44.0, 62.0, 65.5, 69.0, 87.0, 90.5, 94.0,
        ];
        for (got, exp) in b43.data.iter().zip(ref_b43.iter()) {
            assert!(
                (got - exp).abs() < 1e-5,
                "BOX 10x10->4x3: {} vs {}",
                got,
                exp
            );
        }

        // 10x10 -> 7x6 (w=6, h=7) PIL.Image.BOX exact reference
        let b76 = resize_box_gray(&a10, 6, 7);
        let ref_b76_row0 = [1.5f32, 3.0, 4.5, 6.5, 8.0, 9.5];
        for (x, &exp) in ref_b76_row0.iter().enumerate() {
            assert!((b76.get(x, 0) - exp).abs() < 1e-5);
        }

        // 10x10 -> 15x13 (w=13, h=15) upscale PIL.Image.BOX exact reference
        let b_up = resize_box_gray(&a10, 13, 15);
        assert_eq!(b_up.get(0, 0), 1.0);
        assert_eq!(b_up.get(1, 0), 2.0);
        assert_eq!(b_up.get(2, 0), 2.0);
        assert_eq!(b_up.get(3, 0), 3.0);
        assert_eq!(b_up.get(0, 1), 11.0);
        assert_eq!(b_up.get(0, 2), 11.0);
        assert_eq!(b_up.get(0, 3), 21.0);

        // 10x10 -> 6x7 (w=6, h=7) PIL.Image.LANCZOS exact reference
        let l1 = resize_gray_lanczos(&a10, 6, 7);
        let ref_l1_row0 = [
            3.5012813f32,
            5.142341,
            6.849398,
            8.481969,
            10.189026,
            11.830086,
        ];
        for (x, &exp) in ref_l1_row0.iter().enumerate() {
            assert!(
                (l1.get(x, 0) - exp).abs() < 1e-4,
                "LANCZOS 10x10->6x7 ({},0): {} vs {}",
                x,
                l1.get(x, 0),
                exp
            );
        }
        assert!((l1.get(5, 6) - 97.498726).abs() < 1e-4);

        // 4x5 -> 7x6 (w=7, h=6) upscale PIL.Image.LANCZOS exact reference
        let l2 = resize_gray_lanczos(&a45, 7, 6);
        assert!((l2.get(0, 0) - 0.626977).abs() < 1e-4);
        assert!((l2.get(6, 0) - 4.737076).abs() < 1e-4);
        assert!((l2.get(6, 5) - 20.373024).abs() < 1e-4);

        // RGB Lanczos matches per-channel Gray Lanczos
        let rgb = RgbImg::from_channels(&a10, &a10, &a10);
        let lrgb = resize_rgb_lanczos(&rgb, 6, 7);
        for y in 0..7 {
            for x in 0..6 {
                let px = lrgb.get(x, y);
                let g = l1.get(x, y);
                assert!((px[0] - g).abs() < 1e-5);
                assert!((px[1] - g).abs() < 1e-5);
                assert!((px[2] - g).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_draw_polyline_aliased_max() {
        let mut canvas = GrayImg::zeros(16, 16);
        // Horizontal line
        draw_polyline_aliased_max(&mut canvas, &[(2.0, 4.0), (10.0, 4.0)], 0.7);
        for x in 2..=10 {
            assert!((canvas.get(x, 4) - 0.7).abs() < 1e-6);
            assert_eq!(canvas.get(x, 3), 0.0);
            assert_eq!(canvas.get(x, 5), 0.0);
        }
        // Diagonal crossing with max blending (lower value doesn't overwrite higher)
        draw_polyline_aliased_max(&mut canvas, &[(4.0, 2.0), (8.0, 6.0)], 0.5);
        assert!((canvas.get(6, 4) - 0.7).abs() < 1e-6);
        assert!((canvas.get(4, 2) - 0.5).abs() < 1e-6);
        assert!((canvas.get(8, 6) - 0.5).abs() < 1e-6);
        // Single point + out-of-bounds safety
        draw_polyline_aliased_max(&mut canvas, &[(15.0, 15.0)], 0.9);
        assert!((canvas.get(15, 15) - 0.9).abs() < 1e-6);
        draw_polyline_aliased_max(&mut canvas, &[(-5.0, -5.0), (20.0, 20.0)], 0.3);
        assert!((canvas.get(0, 0) - 0.3).abs() < 1e-6);
    }

    #[test]
    fn test_jpeg_encoder_quality_and_subsampling() {
        // High-frequency color gradient: jpeg-encoder at Q95 should have low error (no /8 truncation bug)
        let mut img = RgbImg::zeros(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                img.set(
                    x,
                    y,
                    [
                        (x as f32 / 63.0),
                        (y as f32 / 63.0),
                        ((x + y) as f32 / 126.0),
                    ],
                );
            }
        }
        let rt95 = jpeg_roundtrip(&img, 95, false);
        let mse: f64 = img
            .data
            .iter()
            .zip(rt95.data.iter())
            .map(|(&a, &b)| {
                let d = a as f64 - b as f64;
                d * d
            })
            .sum::<f64>()
            / img.data.len() as f64;
        let psnr = -10.0 * mse.max(1e-12).log10();
        assert!(psnr > 38.0, "JPEG Q95 PSNR too low: {:.2} dB", psnr);

        // Save with Q92 (4:4:4) vs Q80 (4:2:0) and reload cleanly
        let tmp_dir = std::env::temp_dir().join("papel_jpeg_subsampling_test");
        let p92 = tmp_dir.join("q92.jpg");
        let p80 = tmp_dir.join("q80.jpg");
        save_rgb_image(&p92, &img, 92).expect("save q92");
        save_rgb_image(&p80, &img, 80).expect("save q80");
        let l92 = load_rgb_image(&p92).expect("load q92");
        let l80 = load_rgb_image(&p80).expect("load q80");
        assert_eq!((l92.w, l92.h), (64, 64));
        assert_eq!((l80.w, l80.h), (64, 64));
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_l1_distance_and_iter_morphology_exact() {
        let mut rng = rng_for(777, "morph");
        let (w, h) = (37, 29);
        let mask: Vec<bool> = (0..w * h).map(|_| rng.gen::<f32>() < 0.65).collect();

        // Naive 1-step 4-connected reference
        let erode1 = |m: &[bool]| -> Vec<bool> {
            let mut out = vec![false; w * h];
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    let i = y * w + x;
                    out[i] = m[i] && m[i - 1] && m[i + 1] && m[i - w] && m[i + w];
                }
            }
            out
        };
        let dilate1 = |m: &[bool]| -> Vec<bool> {
            let mut out = vec![false; w * h];
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    out[i] = m[i]
                        || (x > 0 && m[i - 1])
                        || (x + 1 < w && m[i + 1])
                        || (y > 0 && m[i - w])
                        || (y + 1 < h && m[i + w]);
                }
            }
            out
        };

        let d_in = l1_distance_inside(&mask, w, h);
        let d_out = l1_distance_outside(&mask, w, h);
        let mut ref_er = mask.clone();
        let mut ref_dl = mask.clone();
        for it in 1..=8 {
            ref_er = erode1(&ref_er);
            ref_dl = dilate1(&ref_dl);
            assert_eq!(
                binary_erosion_iter(&mask, w, h, it),
                ref_er,
                "erosion_iter mismatch at it={}",
                it
            );
            assert_eq!(
                binary_dilation_iter(&mask, w, h, it),
                ref_dl,
                "dilation_iter mismatch at it={}",
                it
            );
            let from_in: Vec<bool> = d_in.iter().map(|&d| d > it as u32).collect();
            let from_out: Vec<bool> = d_out.iter().map(|&d| d <= it as u32).collect();
            assert_eq!(from_in, ref_er);
            assert_eq!(from_out, ref_dl);
        }

        // binary_opening short-circuit on sparse mask (erosion yields all-false)
        let mut sparse = vec![false; 20 * 20];
        sparse[10 * 20 + 10] = true;
        let opened = binary_opening(&sparse, 20, 20, 2);
        assert!(opened.iter().all(|&v| !v));
    }

    #[test]
    fn test_minmax_3x3_and_5x5_exact() {
        let mut rng = rng_for(555, "minmax");
        for &(w, h) in &[(1, 1), (2, 3), (4, 4), (5, 5), (37, 29)] {
            let data: Vec<f32> = (0..w * h).map(|_| rng.gen::<f32>()).collect();
            let img = GrayImg::from_vec(w, h, data);
            for &size in &[3usize, 5usize] {
                let rad = (size / 2) as isize;
                let got_max = max_filter_gray(&img, size);
                let got_min = min_filter_gray(&img, size);
                for y in 0..h {
                    for x in 0..w {
                        let mut exp_max = f32::NEG_INFINITY;
                        let mut exp_min = f32::INFINITY;
                        for dy in -rad..=rad {
                            let sy = reflect_index(y as isize + dy, h);
                            for dx in -rad..=rad {
                                let sx = reflect_index(x as isize + dx, w);
                                let v = img.get(sx, sy);
                                exp_max = exp_max.max(v);
                                exp_min = exp_min.min(v);
                            }
                        }
                        assert_eq!(
                            got_max.get(x, y),
                            exp_max,
                            "max {}x{} mismatch at ({},{}) for {}x{}",
                            size,
                            size,
                            x,
                            y,
                            w,
                            h
                        );
                        assert_eq!(
                            got_min.get(x, y),
                            exp_min,
                            "min {}x{} mismatch at ({},{}) for {}x{}",
                            size,
                            size,
                            x,
                            y,
                            w,
                            h
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_distance_transform_edt_random_bruteforce() {
        let mut rng = rng_for(999, "edt");
        let (w, h) = (35, 27);
        let mask: Vec<bool> = (0..w * h).map(|_| rng.gen::<f32>() < 0.78).collect();
        let edt = distance_transform_edt(&mask, w, h);
        for y in 0..h {
            for x in 0..w {
                let mut best = f64::INFINITY;
                for fy in 0..h {
                    for fx in 0..w {
                        if !mask[fy * w + fx] {
                            let dx = x as f64 - fx as f64;
                            let dy = y as f64 - fy as f64;
                            best = best.min(dx * dx + dy * dy);
                        }
                    }
                }
                let expected = if best.is_finite() {
                    best.sqrt() as f32
                } else {
                    0.0
                };
                assert!(
                    (edt.get(x, y) - expected).abs() < 1e-5,
                    "edt({}, {}) = {} vs {}",
                    x,
                    y,
                    edt.get(x, y),
                    expected
                );
            }
        }
        // All-true mask -> all 0.0
        let all_t = distance_transform_edt(&[true; 16], 4, 4);
        assert!(all_t.data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_percentiles_and_mut_variants() {
        let mut rng = rng_for(321, "pct");
        for &n in &[0usize, 1, 2, 5, 100, 101, 1000] {
            let mut raw: Vec<f32> = (0..n).map(|_| rng.gen::<f32>() * 100.0 - 50.0).collect();
            if n >= 5 {
                raw[2] = f32::NAN;
            }
            let mut sorted: Vec<f32> = raw.iter().copied().filter(|x| !x.is_nan()).collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let ref_pct = |q: f64| -> f32 {
                if sorted.is_empty() {
                    return 0.0;
                }
                if sorted.len() == 1 {
                    return sorted[0];
                }
                let pos = (q / 100.0).clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = pos.ceil() as usize;
                let t = pos - lo as f64;
                (sorted[lo] as f64 * (1.0 - t) + sorted[hi] as f64 * t) as f32
            };

            for &q in &[0.0f32, 1.0, 2.5, 25.0, 50.0, 75.0, 98.0, 99.5, 100.0] {
                let p_immut = percentile(&raw, q as f64);
                let mut copy = raw.clone();
                let p_mut = percentile_mut(&mut copy, q);
                let exp = ref_pct(q as f64);
                assert!((p_immut - exp).abs() < 1e-5, "percentile n={} q={}", n, q);
                assert!((p_mut - exp).abs() < 1e-5, "percentile_mut n={} q={}", n, q);
            }

            let mut copy_med = raw.clone();
            assert!((median_f32(&raw) - median_f32_mut(&mut copy_med)).abs() < 1e-6);

            for &(q1, q2) in &[(2.0f32, 98.0f32), (98.0, 2.0), (50.0, 50.0), (10.0, 10.5)] {
                let mut copy_pair = raw.clone();
                let (p1, p2) = percentiles_pair_mut(&mut copy_pair, q1, q2);
                assert!((p1 - ref_pct(q1 as f64)).abs() < 1e-5);
                assert!((p2 - ref_pct(q2 as f64)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_smooth_noise_anisotropic_and_deterministic() {
        let mut r1 = rng_for(42, "aniso");
        let mut r2 = rng_for(42, "aniso");
        // Extreme anisotropy (like horizontal streak noise in typeink)
        let n1 = smooth_noise(128, 256, 3.0, (1.0, 100.0), &mut r1);
        let n2 = smooth_noise(128, 256, 3.0, (1.0, 100.0), &mut r2);
        assert_eq!((n1.w, n1.h), (256, 128));
        assert_eq!(n1.data, n2.data);
        assert!(n1.mean().abs() < 1e-4, "mean={}", n1.mean());
        assert!((n1.std() - 1.0).abs() < 1e-3, "std={}", n1.std());
    }
}
