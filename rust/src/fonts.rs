//! Pure-Rust pinned font cache manager (`list`, `check`, `fetch`, `export`) and FIPS 180-4 SHA-256.
//!
//! Reads `data/font-pins.json` and `data/licenses/` from [`crate::model::data_dir()`],
//! manages cached font files under `$PAPEL_CACHE/fonts` (falling back to legacy
//! `$PAPER_SIM_CACHE/fonts`, or default `~/.cache/papel/fonts` with read fallback to
//! `~/.cache/paper-sim/fonts`), and verifies every font byte-for-byte against its
//! pinned SHA-256 digest.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::model::data_dir;
use crate::store;

const CTAN_TEX_GYRE_MIRRORS: [&str; 3] = [
    "https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/",
    "https://mirrors.mit.edu/CTAN/fonts/tex-gyre/opentype/",
    "https://ftp.math.utah.edu/pub/ctan/tex-archive/fonts/tex-gyre/opentype/",
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_INIT: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

// ================================================================================================
// FIPS 180-4 SHA-256
// ================================================================================================

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (slot, chunk) in w[..16].iter_mut().zip(block.chunks_exact(4)) {
        *slot = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Compute the lowercase hex FIPS 180-4 SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut state = SHA256_INIT;
    let chunks = bytes.chunks_exact(64);
    let rem = chunks.remainder();
    for block in chunks {
        sha256_compress(&mut state, block);
    }

    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    if rem.len() < 56 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress(&mut state, &tail[..64]);
    } else {
        tail[120..128].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress(&mut state, &tail[..64]);
        sha256_compress(&mut state, &tail[64..128]);
    }

    let mut out = String::with_capacity(64);
    for word in state {
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading '{}'", path.display()))?;
    Ok(sha256_hex(&bytes))
}

// ================================================================================================
// Data Structures & Pin Loading
// ================================================================================================

/// Parsed `data/font-pins.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontPins {
    pub repo: String,
    pub commit: String,
    pub sha256: BTreeMap<String, String>,
}

/// Cache status for a single pinned font file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FontStatus {
    Ok,
    Missing,
    Mismatch,
}

impl FontStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            FontStatus::Ok => "ok",
            FontStatus::Missing => "missing",
            FontStatus::Mismatch => "mismatch",
        }
    }
}

/// Detailed entry for a single pinned font file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontEntry {
    pub key: String,
    pub repo_dir: String,
    pub file: String,
    pub status: FontStatus,
    pub url: String,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_sha256: Option<String>,
    pub path: PathBuf,
}

/// Report returned by [`list_fonts`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontListReport {
    pub cache_dir: PathBuf,
    pub commit: String,
    pub total: usize,
    pub ok: usize,
    pub missing: usize,
    pub mismatch: usize,
    pub fonts: Vec<FontEntry>,
}

/// A single missing or mismatched font entry reported by [`check_fonts`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontProblem {
    pub status: FontStatus,
    pub key: String,
    pub path: PathBuf,
    pub expected_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_sha256: Option<String>,
}

/// Report returned by [`check_fonts`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontCheckReport {
    pub cache_dir: PathBuf,
    pub total: usize,
    pub ok: usize,
    pub missing: usize,
    pub mismatch: usize,
    pub passed: bool,
    pub problems: Vec<FontProblem>,
}

/// Report returned by [`fetch_fonts`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontFetchReport {
    pub cache_dir: PathBuf,
    pub total: usize,
    pub downloaded: Vec<String>,
    pub skipped: Vec<String>,
    pub licenses_copied: usize,
}

/// Report returned by [`export_fonts`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontExportReport {
    pub dest_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub fonts_exported: usize,
    pub aliases_created: usize,
    pub licenses_copied: usize,
    pub fetched: usize,
    pub files: Vec<PathBuf>,
}

fn cache_dir_from<F>(env_get: &F, home: Option<&str>) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    let non_empty_env = |key: &str| {
        env_get(key)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    if let Some(env_dir) =
        non_empty_env("PAPEL_CACHE").or_else(|| non_empty_env("PAPER_SIM_CACHE"))
    {
        let expanded = if env_dir == "~" {
            home.map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(&env_dir))
        } else if let Some(rest) = env_dir
            .strip_prefix("~/")
            .or_else(|| env_dir.strip_prefix("~\\"))
        {
            home.map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|h| PathBuf::from(h).join(rest))
                .unwrap_or_else(|| PathBuf::from(&env_dir))
        } else {
            PathBuf::from(&env_dir)
        };
        return expanded.join("fonts");
    }
    if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(h).join(".cache").join("papel").join("fonts");
    }
    PathBuf::from(".cache/papel/fonts")
}

fn legacy_cache_dir_from<F>(env_get: &F, home: Option<&str>) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    let non_empty_env = |key: &str| {
        env_get(key)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    if non_empty_env("PAPEL_CACHE").is_some() || non_empty_env("PAPER_SIM_CACHE").is_some() {
        return None;
    }
    home.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".cache").join("paper-sim").join("fonts"))
}

fn read_cache_dirs_from<F>(env_get: &F, home: Option<&str>) -> Vec<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    let primary = cache_dir_from(env_get, home);
    let mut dirs = vec![primary.clone()];
    if let Some(legacy) = legacy_cache_dir_from(env_get, home) {
        if legacy != primary {
            dirs.push(legacy);
        }
    }
    dirs
}

/// Resolve the primary local font cache directory:
/// 1. `$PAPEL_CACHE/fonts` if `PAPEL_CACHE` is set and non-empty
/// 2. `$PAPER_SIM_CACHE/fonts` (legacy fallback) if `PAPER_SIM_CACHE` is set and non-empty
/// 3. `$HOME/.cache/papel/fonts` if a home directory is set and non-empty
/// 4. `.cache/papel/fonts` fallback.
pub fn cache_dir() -> PathBuf {
    cache_dir_from(&|k| std::env::var(k).ok(), store::home_dir().as_deref())
}

/// Resolve the legacy `~/.cache/paper-sim/fonts` cache directory for graceful read fallback.
///
/// Returns `Some(<home>/.cache/paper-sim/fonts)` only when both `PAPEL_CACHE` and
/// `PAPER_SIM_CACHE` are unset/empty and a home directory exists; otherwise `None`.
pub fn legacy_cache_dir() -> Option<PathBuf> {
    legacy_cache_dir_from(&|k| std::env::var(k).ok(), store::home_dir().as_deref())
}

/// Ordered list of font cache directories to search when reading cached fonts:
/// primary [`cache_dir()`] first, followed by [`legacy_cache_dir()`] if distinct.
pub fn read_cache_dirs() -> Vec<PathBuf> {
    read_cache_dirs_from(&|k| std::env::var(k).ok(), store::home_dir().as_deref())
}

/// Load `data/font-pins.json` from [`crate::model::data_dir()`].
pub fn load_pins() -> Result<FontPins> {
    load_pins_from(&data_dir())
}

/// Load `font-pins.json` from a specific data directory.
pub fn load_pins_from(data_root: &Path) -> Result<FontPins> {
    let pins_path = data_root.join("font-pins.json");
    let text = fs::read_to_string(&pins_path)
        .with_context(|| format!("reading font pins '{}'", pins_path.display()))?;
    let pins: FontPins = serde_json::from_str(&text)
        .with_context(|| format!("parsing font pins '{}'", pins_path.display()))?;
    Ok(pins)
}

/// Returns `true` if a `font-pins.json` key refers to a font file (`.ttf` or `.otf`)
/// rather than a license file (`OFL.txt`, `LICENSE.txt`, etc.).
pub fn is_font_file_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    lower.ends_with(".ttf") || lower.ends_with(".otf")
}

/// Split a pinned font key `<repo_dir>/<file>` into `(repo_dir, file)`.
pub fn split_font_key(key: &str) -> Result<(&str, &str)> {
    let Some((repo_dir, file)) = key.split_once('/') else {
        bail!("invalid font pin key '{key}': expected '<repo_dir>/<file>'");
    };
    if repo_dir.is_empty() || file.is_empty() || file.contains('/') || repo_dir.contains("..") {
        bail!("invalid font pin key '{key}': unexpected path components");
    }
    Ok((repo_dir, file))
}

/// Resolve ordered download URLs for a pinned font key `<repo_dir>/<file>`.
pub fn resolve_urls(commit: &str, key: &str) -> Result<Vec<String>> {
    let (repo_dir, file) = split_font_key(key)?;
    match repo_dir {
        "texgyreschola" | "texgyrebonum" | "texgyretermes" => Ok(CTAN_TEX_GYRE_MIRRORS
            .iter()
            .map(|mirror| format!("{mirror}{file}"))
            .collect()),
        "specialelite" => Ok(vec![format!(
            "https://raw.githubusercontent.com/google/fonts/{commit}/apache/specialelite/{file}"
        )]),
        _ => Ok(vec![format!(
            "https://raw.githubusercontent.com/google/fonts/{commit}/ofl/{repo_dir}/{file}"
        )]),
    }
}

// ================================================================================================
// Public Font Operations
// ================================================================================================

/// List every pinned font file with its local cache status (`ok`, `missing`, `mismatch`),
/// primary source URL, expected SHA-256, and local cache path.
///
/// Checks [`cache_dir()`] first and gracefully falls back to [`legacy_cache_dir()`]
/// when a font is not yet present in the primary cache.
pub fn list_fonts() -> Result<FontListReport> {
    list_fonts_with_fallback(&cache_dir(), legacy_cache_dir().as_deref(), &data_dir())
}

/// List every pinned font file against a specific cache directory and data directory.
pub fn list_fonts_in(cache_root: &Path, data_root: &Path) -> Result<FontListReport> {
    list_fonts_with_fallback(cache_root, None, data_root)
}

fn list_fonts_with_fallback(
    cache_root: &Path,
    legacy_root: Option<&Path>,
    data_root: &Path,
) -> Result<FontListReport> {
    let pins = load_pins_from(data_root)?;
    let mut fonts = Vec::new();
    let mut ok = 0usize;
    let mut missing = 0usize;
    let mut mismatch = 0usize;

    for (key, expected_sha256) in &pins.sha256 {
        if !is_font_file_key(key) {
            continue;
        }
        let (repo_dir, file) = split_font_key(key)?;
        let urls = resolve_urls(&pins.commit, key)?;
        let url = urls.into_iter().next().unwrap_or_default();
        let primary_path = cache_root.join(repo_dir).join(file);
        let path = if primary_path.is_file() {
            primary_path
        } else if let Some(leg) = legacy_root
            .map(|r| r.join(repo_dir).join(file))
            .filter(|p| p.is_file())
        {
            leg
        } else {
            primary_path
        };

        let (status, actual_sha256) = if !path.is_file() {
            missing += 1;
            (FontStatus::Missing, None)
        } else {
            let actual = sha256_file(&path)?;
            if actual == *expected_sha256 {
                ok += 1;
                (FontStatus::Ok, Some(actual))
            } else {
                mismatch += 1;
                (FontStatus::Mismatch, Some(actual))
            }
        };

        fonts.push(FontEntry {
            key: key.clone(),
            repo_dir: repo_dir.to_string(),
            file: file.to_string(),
            status,
            url,
            sha256: expected_sha256.clone(),
            actual_sha256,
            path,
        });
    }

    Ok(FontListReport {
        cache_dir: cache_root.to_path_buf(),
        commit: pins.commit,
        total: fonts.len(),
        ok,
        missing,
        mismatch,
        fonts,
    })
}

/// Verify every pinned font file in cache against its pinned SHA-256.
///
/// Checks [`cache_dir()`] first and gracefully falls back to [`legacy_cache_dir()`]
/// when a font is not yet present in the primary cache.
pub fn check_fonts() -> Result<FontCheckReport> {
    check_fonts_with_fallback(&cache_dir(), legacy_cache_dir().as_deref(), &data_dir())
}

/// Verify every pinned font file in a specific cache directory against pins in `data_root`.
pub fn check_fonts_in(cache_root: &Path, data_root: &Path) -> Result<FontCheckReport> {
    check_fonts_with_fallback(cache_root, None, data_root)
}

fn check_fonts_with_fallback(
    cache_root: &Path,
    legacy_root: Option<&Path>,
    data_root: &Path,
) -> Result<FontCheckReport> {
    let list = list_fonts_with_fallback(cache_root, legacy_root, data_root)?;
    let problems: Vec<FontProblem> = list
        .fonts
        .into_iter()
        .filter(|e| e.status != FontStatus::Ok)
        .map(|e| FontProblem {
            status: e.status,
            key: e.key,
            path: e.path,
            expected_sha256: e.sha256,
            actual_sha256: e.actual_sha256,
        })
        .collect();
    let passed = problems.is_empty();

    Ok(FontCheckReport {
        cache_dir: list.cache_dir,
        total: list.total,
        ok: list.ok,
        missing: list.missing,
        mismatch: list.mismatch,
        passed,
        problems,
    })
}

fn part_path_for(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn download_verified(urls: &[String], dest: &Path, expected_sha256: &str, key: &str) -> Result<()> {
    let part = part_path_for(dest);
    let mut last_err: Option<anyhow::Error> = None;

    for url in urls {
        eprintln!("papel: fetching {key} from {url}");
        let output = Command::new("curl")
            .args([
                "-g",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "20",
                "--max-time",
                "90",
                "-A",
                "papel",
                "-o",
            ])
            .arg(&part)
            .arg(url)
            .output()
            .with_context(|| format!("spawning curl to download '{url}'"))?;

        if !output.status.success() {
            let _ = fs::remove_file(&part);
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            last_err = Some(anyhow!(
                "curl failed for {url} (status {}): {stderr}",
                output.status
            ));
            continue;
        }

        let actual = match sha256_file(&part) {
            Ok(h) => h,
            Err(e) => {
                let _ = fs::remove_file(&part);
                last_err = Some(e);
                continue;
            }
        };

        if actual != expected_sha256 {
            let _ = fs::remove_file(&part);
            last_err = Some(anyhow!(
                "SHA-256 mismatch for {key} from {url}: expected {expected_sha256}, got {actual}"
            ));
            continue;
        }

        fs::rename(&part, dest).with_context(|| {
            format!(
                "renaming verified font '{}' -> '{}'",
                part.display(),
                dest.display()
            )
        })?;
        return Ok(());
    }

    Err(last_err.unwrap_or_else(|| anyhow!("no download URLs resolved for font '{key}'")))
}

fn copy_repo_licenses(
    data_root: &Path,
    repo_dir: &str,
    dest_dir: &Path,
    preserve_prefix: bool,
    force: bool,
) -> Result<usize> {
    let licenses_dir = data_root.join("licenses");
    if !licenses_dir.is_dir() {
        return Ok(0);
    }
    let prefix = format!("{repo_dir}-");
    let mut matches: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&licenses_dir)
        .with_context(|| format!("reading licenses directory '{}'", licenses_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with(&prefix) {
            matches.push((fname.to_string(), path));
        }
    }
    matches.sort_by(|a, b| a.0.cmp(&b.0));

    let mut copied = 0usize;
    for (fname, src) in matches {
        let out_name = if preserve_prefix {
            fname.as_str()
        } else {
            fname.strip_prefix(&prefix).unwrap_or(fname.as_str())
        };
        let dst = dest_dir.join(out_name);
        if force || !dst.is_file() {
            fs::copy(&src, &dst).with_context(|| {
                format!(
                    "copying license '{}' -> '{}'",
                    src.display(),
                    dst.display()
                )
            })?;
            copied += 1;
        }
    }
    Ok(copied)
}

/// Download missing or mismatched pinned fonts (or all pinned fonts when `force == true`)
/// into the local cache using `curl`, verifying every file against its pinned SHA-256
/// before atomically renaming it into place. When `!force`, verified fonts already present
/// in [`legacy_cache_dir()`] are copied into [`cache_dir()`] instead of re-downloading.
/// Also copies matching license files from `data/licenses/<repo_dir>-*` into `<cache>/<repo_dir>/`.
pub fn fetch_fonts(force: bool) -> Result<FontFetchReport> {
    fetch_fonts_with_fallback(&cache_dir(), legacy_cache_dir().as_deref(), &data_dir(), force)
}

/// Fetch pinned fonts into a specific cache directory using pins/licenses from `data_root`.
pub fn fetch_fonts_in(cache_root: &Path, data_root: &Path, force: bool) -> Result<FontFetchReport> {
    fetch_fonts_with_fallback(cache_root, None, data_root, force)
}

fn fetch_fonts_with_fallback(
    cache_root: &Path,
    legacy_root: Option<&Path>,
    data_root: &Path,
    force: bool,
) -> Result<FontFetchReport> {
    let pins = load_pins_from(data_root)?;
    fs::create_dir_all(cache_root)
        .with_context(|| format!("creating font cache directory '{}'", cache_root.display()))?;

    let mut downloaded = Vec::new();
    let mut skipped = Vec::new();
    let mut repo_dirs = BTreeSet::new();

    for (key, expected_sha256) in &pins.sha256 {
        if !is_font_file_key(key) {
            continue;
        }
        let (repo_dir, file) = split_font_key(key)?;
        repo_dirs.insert(repo_dir.to_string());

        let repo_cache = cache_root.join(repo_dir);
        fs::create_dir_all(&repo_cache).with_context(|| {
            format!("creating font repo directory '{}'", repo_cache.display())
        })?;
        let dest = repo_cache.join(file);

        let already_valid = !force
            && dest.is_file()
            && sha256_file(&dest).is_ok_and(|actual| actual == *expected_sha256);

        if already_valid {
            skipped.push(key.clone());
            continue;
        }

        if !force {
            if let Some(legacy_src) = legacy_root
                .map(|r| r.join(repo_dir).join(file))
                .filter(|p| {
                    p.is_file()
                        && sha256_file(p).is_ok_and(|actual| actual == *expected_sha256)
                })
            {
                let part = part_path_for(&dest);
                if let Err(err) = fs::copy(&legacy_src, &part) {
                    let _ = fs::remove_file(&part);
                    return Err(err).with_context(|| {
                        format!(
                            "copying verified legacy font '{}' -> '{}'",
                            legacy_src.display(),
                            part.display()
                        )
                    });
                }
                if let Err(err) = fs::rename(&part, &dest) {
                    let _ = fs::remove_file(&part);
                    return Err(err).with_context(|| {
                        format!(
                            "renaming migrated font '{}' -> '{}'",
                            part.display(),
                            dest.display()
                        )
                    });
                }
                skipped.push(key.clone());
                continue;
            }
        }

        let urls = resolve_urls(&pins.commit, key)?;
        download_verified(&urls, &dest, expected_sha256, key)?;
        downloaded.push(key.clone());
    }

    let mut licenses_copied = 0usize;
    for repo_dir in &repo_dirs {
        let repo_cache = cache_root.join(repo_dir);
        licenses_copied += copy_repo_licenses(data_root, repo_dir, &repo_cache, false, force)?;
    }

    let total = downloaded.len() + skipped.len();
    Ok(FontFetchReport {
        cache_dir: cache_root.to_path_buf(),
        total,
        downloaded,
        skipped,
        licenses_copied,
    })
}

/// Fetch any missing/mismatched pinned fonts, then export all pinned font files flat into `dest`,
/// creating `<repo_dir>__<file>` symlinks on Unix and copying license files from `data/licenses/`.
pub fn export_fonts(dest: &Path) -> Result<FontExportReport> {
    let expanded = store::expand_tilde(dest, store::home_dir().as_deref());
    let cache_root = cache_dir();
    let legacy = legacy_cache_dir();
    let data_root = data_dir();
    let fetch_rep = fetch_fonts_with_fallback(&cache_root, legacy.as_deref(), &data_root, false)?;
    export_fonts_from_cache_with_fallback(
        &cache_root,
        legacy.as_deref(),
        &data_root,
        &expanded,
        fetch_rep.downloaded.len(),
    )
}

#[cfg(test)]
fn export_fonts_from_cache(
    cache_root: &Path,
    data_root: &Path,
    dest: &Path,
    fetched: usize,
) -> Result<FontExportReport> {
    export_fonts_from_cache_with_fallback(cache_root, None, data_root, dest, fetched)
}

fn export_fonts_from_cache_with_fallback(
    cache_root: &Path,
    legacy_root: Option<&Path>,
    data_root: &Path,
    dest: &Path,
    fetched: usize,
) -> Result<FontExportReport> {
    let pins = load_pins_from(data_root)?;
    fs::create_dir_all(dest)
        .with_context(|| format!("creating font export directory '{}'", dest.display()))?;

    let mut files = Vec::new();
    let mut aliases_created = 0usize;
    let mut repo_dirs = BTreeSet::new();

    for (key, expected_sha256) in &pins.sha256 {
        if !is_font_file_key(key) {
            continue;
        }
        let (repo_dir, file) = split_font_key(key)?;
        repo_dirs.insert(repo_dir.to_string());

        let primary = cache_root.join(repo_dir).join(file);
        let src = if primary.is_file() {
            primary
        } else if let Some(leg) = legacy_root
            .map(|r| r.join(repo_dir).join(file))
            .filter(|p| p.is_file())
        {
            let actual = sha256_file(&leg)?;
            if actual != *expected_sha256 {
                bail!(
                    "cached font '{}' in legacy cache '{}' has SHA-256 mismatch (expected {}, got {}); run 'papel fonts fetch'",
                    key,
                    leg.display(),
                    expected_sha256,
                    actual
                );
            }
            leg
        } else {
            bail!(
                "cached font '{}' not found at '{}'; run 'papel fonts fetch'",
                key,
                primary.display()
            );
        };
        let dst = dest.join(file);
        fs::copy(&src, &dst)
            .with_context(|| format!("copying '{}' -> '{}'", src.display(), dst.display()))?;
        files.push(dst);

        #[cfg(unix)]
        {
            let alias = dest.join(format!("{repo_dir}__{file}"));
            if let Ok(meta) = fs::symlink_metadata(&alias) {
                if meta.file_type().is_symlink() {
                    let _ = fs::remove_file(&alias);
                }
            }
            if fs::symlink_metadata(&alias).is_err() {
                std::os::unix::fs::symlink(file, &alias).with_context(|| {
                    format!("creating symlink '{}' -> '{file}'", alias.display())
                })?;
                aliases_created += 1;
            }
        }
    }

    let mut licenses_copied = 0usize;
    for repo_dir in &repo_dirs {
        licenses_copied += copy_repo_licenses(data_root, repo_dir, dest, true, true)?;
    }

    Ok(FontExportReport {
        dest_dir: dest.to_path_buf(),
        cache_dir: cache_root.to_path_buf(),
        fonts_exported: files.len(),
        aliases_created,
        licenses_copied,
        fetched,
        files,
    })
}

// ================================================================================================
// Tests
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 56-byte boundary (forces padding into second 64-byte block)
        assert_eq!(
            sha256_hex(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );
    }

    #[test]
    fn test_load_font_pins_and_distinguish_fonts_from_licenses() {
        let pins = load_pins().expect("load data/font-pins.json");
        assert_eq!(pins.repo, "https://github.com/google/fonts");
        assert_eq!(pins.commit, "4662aa00aa3cbe69de11428b65ead922c2ab9683");

        let font_keys: Vec<&String> = pins
            .sha256
            .keys()
            .filter(|k| is_font_file_key(k))
            .collect();
        let license_keys: Vec<&String> = pins
            .sha256
            .keys()
            .filter(|k| !is_font_file_key(k))
            .collect();

        assert!(
            font_keys.len() >= 70,
            "expected >= 70 pinned font files, got {}",
            font_keys.len()
        );
        assert!(
            !license_keys.is_empty(),
            "expected license entries in font-pins.json"
        );
        assert!(license_keys.iter().all(|k| k.ends_with("/OFL.txt")));
    }

    #[test]
    fn test_resolve_urls_ofl_apache_and_ctan() {
        let commit = "4662aa00aa3cbe69de11428b65ead922c2ab9683";

        let ofl = resolve_urls(commit, "librecaslontext/LibreCaslonText[wght].ttf").unwrap();
        assert_eq!(
            ofl,
            vec![format!(
                "https://raw.githubusercontent.com/google/fonts/{commit}/ofl/librecaslontext/LibreCaslonText[wght].ttf"
            )]
        );

        let apache = resolve_urls(commit, "specialelite/SpecialElite-Regular.ttf").unwrap();
        assert_eq!(
            apache,
            vec![format!(
                "https://raw.githubusercontent.com/google/fonts/{commit}/apache/specialelite/SpecialElite-Regular.ttf"
            )]
        );

        let ctan = resolve_urls(commit, "texgyreschola/texgyreschola-regular.otf").unwrap();
        assert_eq!(
            ctan,
            vec![
                "https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyreschola-regular.otf",
                "https://mirrors.mit.edu/CTAN/fonts/tex-gyre/opentype/texgyreschola-regular.otf",
                "https://ftp.math.utah.edu/pub/ctan/tex-archive/fonts/tex-gyre/opentype/texgyreschola-regular.otf",
            ]
        );

        let bonum = resolve_urls(commit, "texgyrebonum/texgyrebonum-bold.otf").unwrap();
        assert_eq!(bonum.len(), 3);
        let termes = resolve_urls(commit, "texgyretermes/texgyretermes-italic.otf").unwrap();
        assert_eq!(termes.len(), 3);
    }

    #[test]
    fn test_check_list_and_export_against_temp_cache() {
        let tmp = std::env::temp_dir().join(format!(
            "papel-fonts-test-{}",
            store::generate_run_id()
        ));
        let data_root = tmp.join("data");
        let cache_root = tmp.join("cache");
        let export_root = tmp.join("export");
        fs::create_dir_all(data_root.join("licenses")).unwrap();
        fs::create_dir_all(&cache_root).unwrap();

        let good_bytes = b"fake-ttf-content-ok";
        let good_hash = sha256_hex(good_bytes);
        let bad_expected = sha256_hex(b"expected-otf-bytes");
        let missing_expected = sha256_hex(b"missing-ttf-bytes");

        let pins = FontPins {
            repo: "https://github.com/google/fonts".to_string(),
            commit: "deadbeef".to_string(),
            sha256: BTreeMap::from([
                ("anton/Anton-Regular.ttf".to_string(), good_hash.clone()),
                ("anton/OFL.txt".to_string(), sha256_hex(b"OFL")),
                (
                    "texgyreschola/texgyreschola-regular.otf".to_string(),
                    bad_expected.clone(),
                ),
                (
                    "specialelite/SpecialElite-Regular.ttf".to_string(),
                    missing_expected.clone(),
                ),
            ]),
        };
        fs::write(
            data_root.join("font-pins.json"),
            serde_json::to_string_pretty(&pins).unwrap(),
        )
        .unwrap();
        fs::write(data_root.join("licenses/anton-OFL.txt"), b"SIL OFL 1.1").unwrap();
        fs::write(
            data_root.join("licenses/texgyreschola-GUST-FONT-LICENSE.txt"),
            b"GFL",
        )
        .unwrap();
        fs::write(
            data_root.join("licenses/specialelite-LICENSE.txt"),
            b"Apache-2.0",
        )
        .unwrap();

        // Populate cache: anton is ok, texgyreschola is mismatched, specialelite is missing.
        fs::create_dir_all(cache_root.join("anton")).unwrap();
        fs::write(cache_root.join("anton/Anton-Regular.ttf"), good_bytes).unwrap();
        fs::create_dir_all(cache_root.join("texgyreschola")).unwrap();
        fs::write(
            cache_root.join("texgyreschola/texgyreschola-regular.otf"),
            b"corrupt-bytes",
        )
        .unwrap();

        let list = list_fonts_in(&cache_root, &data_root).unwrap();
        assert_eq!(list.total, 3);
        assert_eq!(list.ok, 1);
        assert_eq!(list.mismatch, 1);
        assert_eq!(list.missing, 1);

        let check = check_fonts_in(&cache_root, &data_root).unwrap();
        assert!(!check.passed);
        assert_eq!(check.problems.len(), 2);
        assert!(check
            .problems
            .iter()
            .any(|p| p.key == "texgyreschola/texgyreschola-regular.otf"
                && p.status == FontStatus::Mismatch));
        assert!(check
            .problems
            .iter()
            .any(|p| p.key == "specialelite/SpecialElite-Regular.ttf"
                && p.status == FontStatus::Missing));

        // Fix both remaining fonts and re-check -> passed == true, then test export.
        fs::write(
            cache_root.join("texgyreschola/texgyreschola-regular.otf"),
            b"expected-otf-bytes",
        )
        .unwrap();
        fs::create_dir_all(cache_root.join("specialelite")).unwrap();
        fs::write(
            cache_root.join("specialelite/SpecialElite-Regular.ttf"),
            b"missing-ttf-bytes",
        )
        .unwrap();

        let check_ok = check_fonts_in(&cache_root, &data_root).unwrap();
        assert!(check_ok.passed);
        assert_eq!(check_ok.ok, 3);
        assert!(check_ok.problems.is_empty());

        let exp = export_fonts_from_cache(&cache_root, &data_root, &export_root, 0).unwrap();
        assert_eq!(exp.fonts_exported, 3);
        assert_eq!(exp.licenses_copied, 3);
        assert!(export_root.join("Anton-Regular.ttf").is_file());
        assert!(export_root.join("texgyreschola-regular.otf").is_file());
        assert!(export_root.join("SpecialElite-Regular.ttf").is_file());
        assert!(export_root.join("anton-OFL.txt").is_file());
        assert!(export_root
            .join("texgyreschola-GUST-FONT-LICENSE.txt")
            .is_file());
        assert!(export_root.join("specialelite-LICENSE.txt").is_file());
        #[cfg(unix)]
        {
            assert_eq!(exp.aliases_created, 3);
            let alias = export_root.join("anton__Anton-Regular.ttf");
            assert!(fs::symlink_metadata(&alias)
                .unwrap()
                .file_type()
                .is_symlink());
            assert_eq!(
                fs::read_link(&alias).unwrap(),
                PathBuf::from("Anton-Regular.ttf")
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_cache_dir_precedence_and_legacy_fallback() {
        use std::collections::HashMap;

        let mk_env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        // 1. $PAPEL_CACHE wins over $PAPER_SIM_CACHE and disables legacy fallback
        let env_both = mk_env(&[
            ("PAPEL_CACHE", "/opt/papel-cache"),
            ("PAPER_SIM_CACHE", "/opt/legacy-cache"),
        ]);
        assert_eq!(
            cache_dir_from(&env_both, Some("/home/alice")),
            PathBuf::from("/opt/papel-cache/fonts")
        );
        assert_eq!(legacy_cache_dir_from(&env_both, Some("/home/alice")), None);
        assert_eq!(
            read_cache_dirs_from(&env_both, Some("/home/alice")),
            vec![PathBuf::from("/opt/papel-cache/fonts")]
        );

        // 2. Legacy $PAPER_SIM_CACHE fallback when $PAPEL_CACHE is unset or blank
        let env_legacy = mk_env(&[
            ("PAPEL_CACHE", "   "),
            ("PAPER_SIM_CACHE", "/opt/legacy-cache"),
        ]);
        assert_eq!(
            cache_dir_from(&env_legacy, Some("/home/alice")),
            PathBuf::from("/opt/legacy-cache/fonts")
        );
        assert_eq!(legacy_cache_dir_from(&env_legacy, Some("/home/alice")), None);
        assert_eq!(
            read_cache_dirs_from(&env_legacy, Some("/home/alice")),
            vec![PathBuf::from("/opt/legacy-cache/fonts")]
        );

        // 3. Default home dir includes primary ~/.cache/papel/fonts + legacy ~/.cache/paper-sim/fonts
        let env_empty = mk_env(&[]);
        assert_eq!(
            cache_dir_from(&env_empty, Some("/home/alice")),
            PathBuf::from("/home/alice/.cache/papel/fonts")
        );
        assert_eq!(
            legacy_cache_dir_from(&env_empty, Some("/home/alice")),
            Some(PathBuf::from("/home/alice/.cache/paper-sim/fonts"))
        );
        assert_eq!(
            read_cache_dirs_from(&env_empty, Some("/home/alice")),
            vec![
                PathBuf::from("/home/alice/.cache/papel/fonts"),
                PathBuf::from("/home/alice/.cache/paper-sim/fonts"),
            ]
        );

        // 4. Relative fallback when no home dir exists
        assert_eq!(
            cache_dir_from(&env_empty, None),
            PathBuf::from(".cache/papel/fonts")
        );
        assert_eq!(legacy_cache_dir_from(&env_empty, None), None);
        assert_eq!(
            read_cache_dirs_from(&env_empty, None),
            vec![PathBuf::from(".cache/papel/fonts")]
        );
    }

    #[test]
    fn test_legacy_cache_fallback_list_check_fetch_and_export() {
        let tmp = std::env::temp_dir().join(format!(
            "papel-fonts-legacy-test-{}",
            store::generate_run_id()
        ));
        let data_root = tmp.join("data");
        let primary_root = tmp.join("cache-papel");
        let legacy_root = tmp.join("cache-paper-sim");
        let export_root = tmp.join("export");
        fs::create_dir_all(data_root.join("licenses")).unwrap();
        fs::create_dir_all(&primary_root).unwrap();
        fs::create_dir_all(&legacy_root).unwrap();

        let anton_bytes = b"verified-anton-ttf";
        let schola_bytes = b"verified-schola-otf";
        let pins = FontPins {
            repo: "https://github.com/google/fonts".to_string(),
            commit: "deadbeef".to_string(),
            sha256: BTreeMap::from([
                ("anton/Anton-Regular.ttf".to_string(), sha256_hex(anton_bytes)),
                (
                    "texgyreschola/texgyreschola-regular.otf".to_string(),
                    sha256_hex(schola_bytes),
                ),
            ]),
        };
        fs::write(
            data_root.join("font-pins.json"),
            serde_json::to_string_pretty(&pins).unwrap(),
        )
        .unwrap();
        fs::write(data_root.join("licenses/anton-OFL.txt"), b"SIL OFL 1.1").unwrap();

        // Put anton in primary cache, schola ONLY in legacy cache.
        fs::create_dir_all(primary_root.join("anton")).unwrap();
        fs::write(primary_root.join("anton/Anton-Regular.ttf"), anton_bytes).unwrap();
        fs::create_dir_all(legacy_root.join("texgyreschola")).unwrap();
        fs::write(
            legacy_root.join("texgyreschola/texgyreschola-regular.otf"),
            schola_bytes,
        )
        .unwrap();

        // Hermetic `list_fonts_in` / `check_fonts_in` sees only primary_root (schola missing).
        let hermetic = check_fonts_in(&primary_root, &data_root).unwrap();
        assert!(!hermetic.passed);
        assert_eq!(hermetic.ok, 1);
        assert_eq!(hermetic.missing, 1);

        // Fallback list/check finds schola in legacy_root with its actual resolved path.
        let list = list_fonts_with_fallback(&primary_root, Some(&legacy_root), &data_root).unwrap();
        assert_eq!(list.ok, 2);
        assert_eq!(list.missing, 0);
        let schola_entry = list
            .fonts
            .iter()
            .find(|e| e.key == "texgyreschola/texgyreschola-regular.otf")
            .unwrap();
        assert_eq!(schola_entry.status, FontStatus::Ok);
        assert_eq!(
            schola_entry.path,
            legacy_root.join("texgyreschola/texgyreschola-regular.otf")
        );

        let check =
            check_fonts_with_fallback(&primary_root, Some(&legacy_root), &data_root).unwrap();
        assert!(check.passed);
        assert_eq!(check.ok, 2);

        // Fallback export works directly from legacy cache even before fetch.
        let exp = export_fonts_from_cache_with_fallback(
            &primary_root,
            Some(&legacy_root),
            &data_root,
            &export_root,
            0,
        )
        .unwrap();
        assert_eq!(exp.fonts_exported, 2);
        assert!(export_root.join("texgyreschola-regular.otf").is_file());

        // Fallback fetch copies verified legacy font into primary cache without network download.
        let fetch =
            fetch_fonts_with_fallback(&primary_root, Some(&legacy_root), &data_root, false)
                .unwrap();
        assert_eq!(fetch.downloaded.len(), 0);
        assert_eq!(fetch.skipped.len(), 2);
        assert!(primary_root
            .join("texgyreschola/texgyreschola-regular.otf")
            .is_file());

        // Now hermetic check passes on primary_root alone.
        let after_migrate = check_fonts_in(&primary_root, &data_root).unwrap();
        assert!(after_migrate.passed);
        assert_eq!(after_migrate.ok, 2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
