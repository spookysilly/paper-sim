//! Managed agent scratch / runs store for `papel`.
//!
//! Provides zero-collision atomic run bundle allocation, lock-safe append-only
//! indexing (`index.jsonl`), discovery/filtering, and path-safe retention cleanup.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};

pub const INDEX_FILENAME: &str = "index.jsonl";
const INDEX_LOCK_FILENAME: &str = ".index.lock";
const MAX_ALLOC_ATTEMPTS: usize = 64;
const MAX_SLUG_LEN: usize = 24;

static INDEX_LOCK: Mutex<()> = Mutex::new(());

/// Combined in-process mutex + OS file lock guard for `<store_root>/index.jsonl`.
///
/// Field declaration order guarantees the OS lock is released (`Drop::drop`) and the
/// lockfile handle is closed BEFORE `_mutex_guard` releases the in-process mutex.
struct IndexLockGuard {
    file: fs::File,
    _mutex_guard: MutexGuard<'static, ()>,
}

impl Drop for IndexLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn acquire_index_lock(store_root: &Path) -> Result<IndexLockGuard> {
    fs::create_dir_all(store_root).with_context(|| {
        format!(
            "creating runs store root directory '{}'",
            store_root.display()
        )
    })?;
    let lock_path = store_root.join(INDEX_LOCK_FILENAME);
    let mutex_guard = INDEX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("opening index lock file '{}'", lock_path.display()))?;
    file.lock()
        .with_context(|| format!("acquiring exclusive lock on '{}'", lock_path.display()))?;
    Ok(IndexLockGuard {
        file,
        _mutex_guard: mutex_guard,
    })
}

// ================================================================================================
// Data Structures
// ================================================================================================

/// Metadata for a newly allocated managed run bundle on disk.
#[derive(Debug, Clone)]
pub struct RunBundle {
    pub run_id: String,
    pub created_at: String,
    pub created_epoch_s: u64,
    pub store_root: PathBuf,
    pub run_dir: PathBuf,
    pub image_path: PathBuf,
    pub json_path: PathBuf,
    pub cells_dir: Option<PathBuf>,
}

/// A single entry stored as one JSON line in `<store_root>/index.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunRecord {
    pub run_id: String,
    pub created_at: String,
    pub created_epoch_s: u64,
    pub command: String,
    pub preset: String,
    pub input: Option<String>,
    pub session: Option<String>,
    pub tag: Option<String>,
    pub run_dir: String,
    pub image: String,
    pub json: Option<String>,
    #[serde(default)]
    pub loupes: Vec<String>,
    pub realism_score: Option<f64>,
    pub duration_ms: f64,
}

/// Retention and scope options for [`clean_runs`].
#[derive(Debug, Clone, Default)]
pub struct CleanOptions {
    pub keep: Option<usize>,
    pub older_than_days: Option<f64>,
    pub session: Option<String>,
    pub dry_run: bool,
}

/// A run entry that was refused or skipped during cleanup (e.g. failed path-safety checks).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkippedRun {
    pub run_id: String,
    pub run_dir: String,
    pub reason: String,
}

/// Summary of a [`clean_runs`] execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanReport {
    pub runs_dir: String,
    pub dry_run: bool,
    pub removed: Vec<RunRecord>,
    pub kept: usize,
    pub skipped: Vec<SkippedRun>,
}

// ================================================================================================
// Store Root & Session Resolution
// ================================================================================================

/// Resolve the managed runs store directory.
///
/// Priority:
/// 1. Explicit `--runs-dir <DIR>` flag if provided
/// 2. `$PAPEL_RUNS_DIR` env var if set and non-empty
/// 3. `$PAPER_SIM_RUNS_DIR` env var (legacy fallback) if set and non-empty
/// 4. `$XDG_DATA_HOME/papel/runs` if `XDG_DATA_HOME` is set and absolute (or `~` / `~/`)
/// 5. `$HOME/.local/share/papel/runs` on Unix (`%LOCALAPPDATA%\papel\runs` on Windows)
/// 6. `./.papel/runs` fallback if no home env var exists.
pub fn resolve_runs_dir(flag: Option<&Path>) -> PathBuf {
    let cwd = std::env::current_dir().ok();
    resolve_runs_dir_with_env(flag, |k| std::env::var(k).ok(), cwd.as_deref())
}

/// Resolve the current user's home directory from `HOME`, falling back to `USERPROFILE` on Windows.
pub fn home_dir() -> Option<String> {
    home_dir_from_env(&|k| std::env::var(k).ok(), cfg!(windows))
}

fn home_dir_from_env<F>(env_get: &F, is_windows: bool) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    let non_empty = |key: &str| {
        env_get(key)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    non_empty("HOME").or_else(|| {
        if is_windows {
            non_empty("USERPROFILE")
        } else {
            None
        }
    })
}

fn resolve_runs_dir_with_env<F>(flag: Option<&Path>, env_get: F, cwd: Option<&Path>) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    resolve_runs_dir_with_env_platform(flag, env_get, cwd, cfg!(windows))
}

fn resolve_runs_dir_with_env_platform<F>(
    flag: Option<&Path>,
    env_get: F,
    cwd: Option<&Path>,
    is_windows: bool,
) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    let non_empty_env = |key: &str| -> Option<String> {
        env_get(key)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let home = home_dir_from_env(&env_get, is_windows);

    let xdg_valid = non_empty_env("XDG_DATA_HOME").and_then(|xdg| {
        let is_tilde =
            xdg == "~" || xdg.starts_with("~/") || (is_windows && xdg.starts_with("~\\"));
        let raw_path = Path::new(&xdg);
        if !raw_path.is_absolute() && !is_tilde {
            return None;
        }
        let expanded = expand_tilde_platform(raw_path, home.as_deref(), is_windows);
        if expanded.is_absolute() {
            Some(expanded)
        } else {
            None
        }
    });

    let raw = if let Some(p) = flag.filter(|p| !p.as_os_str().is_empty()) {
        expand_tilde_platform(p, home.as_deref(), is_windows)
    } else if let Some(env_dir) = non_empty_env("PAPEL_RUNS_DIR")
        .or_else(|| non_empty_env("PAPER_SIM_RUNS_DIR"))
    {
        expand_tilde_platform(Path::new(&env_dir), home.as_deref(), is_windows)
    } else if let Some(xdg_dir) = xdg_valid {
        xdg_dir.join("papel").join("runs")
    } else if is_windows {
        if let Some(local_app_data) = non_empty_env("LOCALAPPDATA") {
            PathBuf::from(local_app_data).join("papel").join("runs")
        } else {
            PathBuf::from(".papel").join("runs")
        }
    } else if let Some(h) = home.as_deref() {
        PathBuf::from(h)
            .join(".local")
            .join("share")
            .join("papel")
            .join("runs")
    } else {
        PathBuf::from(".papel").join("runs")
    };

    absolutize_with_cwd(&raw, cwd)
}

/// Expand leading `~` or `~/` (and `~\` on Windows) using `home` when provided.
pub fn expand_tilde(path: &Path, home: Option<&str>) -> PathBuf {
    expand_tilde_platform(path, home, cfg!(windows))
}

fn expand_tilde_platform(path: &Path, home: Option<&str>, is_windows: bool) -> PathBuf {
    let Some(home_dir) = home.filter(|s| !s.is_empty()) else {
        return path.to_path_buf();
    };
    let Some(s) = path.to_str() else {
        return path.to_path_buf();
    };
    if s == "~" {
        return PathBuf::from(home_dir);
    }
    if let Some(rest) = s.strip_prefix("~/") {
        return PathBuf::from(home_dir).join(rest);
    }
    if is_windows {
        if let Some(rest) = s.strip_prefix("~\\") {
            return PathBuf::from(home_dir).join(rest);
        }
    }
    path.to_path_buf()
}

/// Convert a path to an absolute path using `std::env::current_dir()`, cleaning redundant `.` segments.
pub fn absolutize_path(path: &Path) -> PathBuf {
    let cwd = std::env::current_dir().ok();
    absolutize_with_cwd(path, cwd.as_deref())
}

fn absolutize_with_cwd(path: &Path, cwd: Option<&Path>) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(base) = cwd {
        base.join(path)
    } else {
        path.to_path_buf()
    };

    // Strip redundant CurDir (`.`) components without altering symlinks or `..`.
    let mut cleaned = PathBuf::new();
    for comp in joined.components() {
        if !matches!(comp, Component::CurDir) {
            cleaned.push(comp.as_os_str());
        }
    }
    if cleaned.as_os_str().is_empty() {
        joined
    } else {
        cleaned
    }
}

/// Resolve logical session identifier: uses `--session` if non-empty,
/// else `$PAPEL_SESSION`, else legacy `$PAPER_SIM_SESSION`.
pub fn resolve_session(flag: Option<&str>) -> Option<String> {
    resolve_session_with_env(flag, |k| std::env::var(k).ok())
}

fn resolve_session_with_env<F>(flag: Option<&str>, env_get: F) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(s) = flag.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(s.to_string());
    }
    let non_empty_env = |key: &str| {
        env_get(key)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    non_empty_env("PAPEL_SESSION").or_else(|| non_empty_env("PAPER_SIM_SESSION"))
}

// ================================================================================================
// UTC Timestamp Formatting, Run IDs, and Slugs
// ================================================================================================

/// Current UNIX epoch time in whole seconds.
pub fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Howard Hinnant's civil-from-days algorithm converting days since 1970-01-01 to `(year, month, day)`.
pub fn civil_from_days(days_since_unix_epoch: i64) -> (i32, u32, u32) {
    let z = days_since_unix_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + if m <= 2 { 1 } else { 0 };
    (year as i32, m as u32, d as u32)
}

fn decompose_utc(epoch_s: u64) -> (i32, u32, u32, u64, u64, u64) {
    let days = (epoch_s / 86_400) as i64;
    let rem = epoch_s % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    (year, month, day, hour, min, sec)
}

/// Format UNIX epoch seconds as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_utc_iso(epoch_s: u64) -> String {
    let (year, month, day, hour, min, sec) = decompose_utc(epoch_s);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Format UNIX epoch seconds as a filename-safe UTC timestamp (`YYYY-MM-DDTHH-MM-SSZ`).
pub fn format_utc_filename(epoch_s: u64) -> String {
    let (year, month, day, hour, min, sec) = decompose_utc(epoch_s);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}-{min:02}-{sec:02}Z")
}

/// Generate a cryptographically random 8-character lowercase hex run ID via `OsRng`.
pub fn generate_run_id() -> String {
    let mut bytes = [0u8; 4];
    OsRng.fill_bytes(&mut bytes);
    format!(
        "{:02x}{:02x}{:02x}{:02x}",
        bytes[0], bytes[1], bytes[2], bytes[3]
    )
}

/// Convert an arbitrary string to a filename-safe lowercase ASCII slug:
/// `[a-z0-9-]`, collapsed `-`, trimmed `-`, capped at 24 chars, fallback `"run"`.
pub fn slugify(input: &str) -> String {
    let mut out = String::with_capacity(input.len().min(MAX_SLUG_LEN));
    let mut prev_dash = false;
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= MAX_SLUG_LEN {
            break;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "run".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Compute target slug from `--spec` or `--artwork` file stem (fallback `"run"`).
pub fn target_slug(spec: Option<&Path>, artwork: Option<&Path>) -> String {
    spec.or(artwork)
        .and_then(Path::file_stem)
        .and_then(|s| s.to_str())
        .map(slugify)
        .unwrap_or_else(|| "run".to_string())
}

// ================================================================================================
// Zero-Collision Atomic Run Bundle Allocation
// ================================================================================================

/// Atomically allocate a new run bundle directory inside `store_root`.
///
/// Naming: `<YYYY-MM-DDTHH-MM-SSZ>_<8-char-hex-id>_<preset-slug>_<target-slug>/`
///
/// Uses `fs::create_dir` (never `create_dir_all` on the leaf) and retries up to 64 times
/// with fresh random IDs on `AlreadyExists`.
pub fn allocate_run_bundle(
    store_root: &Path,
    command: &str,
    preset: &str,
    spec: Option<&Path>,
    artwork: Option<&Path>,
) -> Result<RunBundle> {
    allocate_run_bundle_at(store_root, command, preset, spec, artwork, now_epoch_s())
}

fn allocate_run_bundle_at(
    store_root: &Path,
    command: &str,
    preset: &str,
    spec: Option<&Path>,
    artwork: Option<&Path>,
    created_epoch_s: u64,
) -> Result<RunBundle> {
    let abs_root = absolutize_path(store_root);
    fs::create_dir_all(&abs_root).with_context(|| {
        format!(
            "creating runs store root directory '{}'",
            abs_root.display()
        )
    })?;

    let ts_iso = format_utc_iso(created_epoch_s);
    let ts_file = format_utc_filename(created_epoch_s);
    let p_slug = slugify(preset);
    let t_slug = target_slug(spec, artwork);

    for _ in 0..MAX_ALLOC_ATTEMPTS {
        let run_id = generate_run_id();
        let dir_name = format!("{ts_file}_{run_id}_{p_slug}_{t_slug}");
        let run_dir = abs_root.join(&dir_name);
        match fs::create_dir(&run_dir) {
            Ok(()) => {
                let (image_name, cells_dir) = if command == "sweep" {
                    let cells = run_dir.join("cells");
                    fs::create_dir(&cells).with_context(|| {
                        format!("creating sweep cells directory '{}'", cells.display())
                    })?;
                    ("sheet.jpg", Some(cells))
                } else {
                    ("render.jpg", None)
                };
                return Ok(RunBundle {
                    run_id,
                    created_at: ts_iso,
                    created_epoch_s,
                    store_root: abs_root,
                    image_path: run_dir.join(image_name),
                    json_path: run_dir.join("result.json"),
                    cells_dir,
                    run_dir,
                });
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("creating run bundle directory '{}'", run_dir.display())
                });
            }
        }
    }

    bail!(
        "failed to allocate unique run bundle directory in '{}' after {} attempts",
        abs_root.display(),
        MAX_ALLOC_ATTEMPTS
    )
}

/// Discover any `loupe_*.jpg` files directly inside `bundle_dir`, sorted deterministically.
pub fn discover_loupes(bundle_dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(bundle_dir) else {
        return Vec::new();
    };
    let mut found: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with("loupe_") && name.ends_with(".jpg") {
            found.push((name.to_string(), absolutize_path(&path)));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
        .into_iter()
        .map(|(_, p)| p.display().to_string())
        .collect()
}

// ================================================================================================
// Lock-Safe Append-Only `index.jsonl`
// ================================================================================================

/// Path to `index.jsonl` inside `store_root`.
pub fn index_path(store_root: &Path) -> PathBuf {
    store_root.join(INDEX_FILENAME)
}

/// Append a [`RunRecord`] as a single JSON line to `<store_root>/index.jsonl`.
///
/// Serializes into one contiguous buffer, acquires both the process-wide mutex and
/// the cross-process `<store_root>/.index.lock` exclusive file lock, opens in
/// `O_APPEND` mode, and writes all bytes in a single `write_all` call.
pub fn append_index(store_root: &Path, record: &RunRecord) -> Result<()> {
    let mut buf = serde_json::to_vec(record).context("serializing RunRecord")?;
    buf.push(b'\n');

    let _lock = acquire_index_lock(store_root)?;
    let path = index_path(store_root);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("opening '{}'", path.display()))?;
    file.write_all(&buf)
        .with_context(|| format!("appending to '{}'", path.display()))?;
    Ok(())
}

/// Read all valid [`RunRecord`] entries from `<store_root>/index.jsonl`, newest-first.
///
/// Blank or malformed lines are skipped gracefully. Ordering is `created_epoch_s` descending,
/// tie-broken by reverse line index so later appends appear first.
pub fn read_index(store_root: &Path) -> Result<Vec<RunRecord>> {
    let path = index_path(store_root);
    let file = match fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading '{}'", path.display())),
    };

    let reader = BufReader::new(file);
    let mut indexed: Vec<(usize, RunRecord)> = Vec::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let Ok(line) = line_res else {
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<RunRecord>(trimmed) {
            indexed.push((line_idx, rec));
        }
    }

    indexed.sort_by(|a, b| {
        b.1.created_epoch_s
            .cmp(&a.1.created_epoch_s)
            .then_with(|| b.0.cmp(&a.0))
    });

    Ok(indexed.into_iter().map(|(_, r)| r).collect())
}

/// Filter run records by optional `preset`, `session`, and `tag`.
pub fn filter_runs(
    records: Vec<RunRecord>,
    preset: Option<&str>,
    session: Option<&str>,
    tag: Option<&str>,
) -> Vec<RunRecord> {
    records
        .into_iter()
        .filter(|r| {
            if let Some(p) = preset {
                if r.preset != p {
                    return false;
                }
            }
            if let Some(s) = session {
                if r.session.as_deref() != Some(s) {
                    return false;
                }
            }
            if let Some(t) = tag {
                if r.tag.as_deref() != Some(t) {
                    return false;
                }
            }
            true
        })
        .collect()
}

/// Resolve a query against `records` (assumed newest-first):
/// 1. Exact `run_id` match (case-insensitive)
/// 2. Exact bundle directory name match
/// 3. Unique `run_id` prefix match (case-insensitive)
pub fn resolve_run<'a>(records: &'a [RunRecord], query: &str) -> Result<&'a RunRecord> {
    let q = query.trim();
    if q.is_empty() {
        bail!("run identifier cannot be empty");
    }

    // 1. Exact run_id match (case-insensitive)
    if let Some(rec) = records.iter().find(|r| r.run_id.eq_ignore_ascii_case(q)) {
        return Ok(rec);
    }

    // 2. Exact bundle directory name match (trimming trailing path separators for shell completion)
    let q_dir = q.trim_end_matches(['/', '\\']);
    if !q_dir.is_empty() {
        if let Some(rec) = records.iter().find(|r| {
            Path::new(&r.run_dir)
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|name| name == q_dir)
        }) {
            return Ok(rec);
        }
    }

    // 3. Unique case-insensitive run_id prefix match
    let q_lower = q.to_ascii_lowercase();
    let matches: Vec<&RunRecord> = records
        .iter()
        .filter(|r| r.run_id.to_ascii_lowercase().starts_with(&q_lower))
        .collect();

    match matches.len() {
        0 => bail!("no run found matching '{q}'"),
        1 => Ok(matches[0]),
        _ => {
            let ids: Vec<&str> = matches.iter().map(|r| r.run_id.as_str()).collect();
            bail!(
                "ambiguous run prefix '{q}': matches {}",
                ids.join(", ")
            )
        }
    }
}

// ================================================================================================
// Path-Safe Retention Cleanup & Atomic Index Compaction
// ================================================================================================

enum DeleteSafety {
    Safe(PathBuf),
    AlreadyGone,
    Refused(String),
}

fn validate_bundle_dir_for_deletion(root_canon: &Path, bundle_path: &Path) -> DeleteSafety {
    if !bundle_path.is_absolute() {
        return DeleteSafety::Refused("refused: bundle path is not absolute".to_string());
    }
    if bundle_path
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return DeleteSafety::Refused(
            "refused: bundle path contains parent directory traversal ('..')".to_string(),
        );
    }

    // Reconstruct from components to strip trailing slashes (and redundant `.`) before
    // `symlink_metadata`, so `/store/symlink/` cannot bypass `is_symlink()`.
    let normalized: PathBuf = bundle_path.components().collect();
    if normalized.file_name().is_none() {
        return DeleteSafety::Refused("refused: bundle path has no directory name".to_string());
    }

    let meta = match fs::symlink_metadata(&normalized) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return DeleteSafety::AlreadyGone,
        Err(e) => return DeleteSafety::Refused(format!("cannot stat bundle dir: {e}")),
    };

    if meta.file_type().is_symlink() {
        return DeleteSafety::Refused("refused: bundle path is a symlink".to_string());
    }
    if !meta.is_dir() {
        return DeleteSafety::Refused("refused: bundle path is not a directory".to_string());
    }

    let bundle_canon = match fs::canonicalize(&normalized) {
        Ok(c) => c,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return DeleteSafety::AlreadyGone,
        Err(e) => return DeleteSafety::Refused(format!("cannot canonicalize bundle dir: {e}")),
    };

    if bundle_canon == root_canon {
        return DeleteSafety::Refused("refused: bundle path resolves to store root".to_string());
    }
    if bundle_canon.parent() != Some(root_canon) {
        return DeleteSafety::Refused(
            "refused: bundle path is not a direct child of store root".to_string(),
        );
    }
    if !bundle_canon.starts_with(root_canon) {
        return DeleteSafety::Refused("refused: bundle path escapes store root".to_string());
    }
    if bundle_canon.file_name() != normalized.file_name() {
        return DeleteSafety::Refused(
            "refused: bundle path resolves to a differently named directory".to_string(),
        );
    }

    DeleteSafety::Safe(bundle_canon)
}

/// Clean runs from `store_root` according to `opts`.
pub fn clean_runs(store_root: &Path, opts: &CleanOptions) -> Result<CleanReport> {
    clean_runs_at(store_root, opts, now_epoch_s())
}

/// Clean runs using an explicit `now_epoch_s` (useful for deterministic testing).
pub fn clean_runs_at(
    store_root: &Path,
    opts: &CleanOptions,
    now_epoch_s: u64,
) -> Result<CleanReport> {
    if opts.keep.is_none() && opts.older_than_days.is_none() {
        bail!("runs clean requires at least one of --keep <N> or --older-than-days <D>");
    }
    if let Some(d) = opts.older_than_days {
        if !d.is_finite() || d < 0.0 {
            bail!("--older-than-days must be a non-negative finite number, got {d}");
        }
    }

    let abs_root = absolutize_path(store_root);
    let runs_dir_str = abs_root.display().to_string();

    if !abs_root.exists() {
        return Ok(CleanReport {
            runs_dir: runs_dir_str,
            dry_run: opts.dry_run,
            removed: Vec::new(),
            kept: 0,
            skipped: Vec::new(),
        });
    }

    let root_canon = fs::canonicalize(&abs_root).with_context(|| {
        format!("canonicalizing runs store root '{}'", abs_root.display())
    })?;

    let session_filter = opts
        .session
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let records = read_index(&abs_root)?;
    let mut surviving: Vec<RunRecord> = Vec::with_capacity(records.len());
    let mut candidates: Vec<RunRecord> = Vec::new();

    // Pass 1: classify surviving records vs. removal candidates.
    let mut candidate_rank = 0usize;
    for rec in records {
        if let Some(sess) = session_filter {
            if rec.session.as_deref() != Some(sess) {
                surviving.push(rec);
                continue;
            }
        }

        let beyond_keep = opts.keep.map(|n| candidate_rank >= n);
        let is_older = opts.older_than_days.map(|d| {
            let age_s = now_epoch_s as i128 - rec.created_epoch_s as i128;
            if d == 0.0 {
                age_s >= 0
            } else {
                (age_s as f64) > d * 86_400.0
            }
        });
        candidate_rank += 1;

        let should_remove = match (beyond_keep, is_older) {
            (Some(bk), None) => bk,
            (None, Some(io)) => io,
            (Some(bk), Some(io)) => bk && io,
            (None, None) => false,
        };

        if should_remove {
            candidates.push(rec);
        } else {
            surviving.push(rec);
        }
    }

    // Collect canonical paths of all surviving runs so duplicate `run_dir` entries
    // can never delete a directory still referenced by a surviving run.
    let mut surviving_canon_dirs: HashSet<PathBuf> = HashSet::with_capacity(surviving.len());
    for rec in &surviving {
        if let Ok(canon) = fs::canonicalize(Path::new(&rec.run_dir)) {
            surviving_canon_dirs.insert(canon);
        }
    }

    // Pass 2: validate and delete candidate bundle directories.
    let mut removed: Vec<RunRecord> = Vec::new();
    let mut skipped: Vec<SkippedRun> = Vec::new();

    for rec in candidates {
        match validate_bundle_dir_for_deletion(&root_canon, Path::new(&rec.run_dir)) {
            DeleteSafety::Safe(canon_dir) => {
                if surviving_canon_dirs.contains(&canon_dir) {
                    skipped.push(SkippedRun {
                        run_id: rec.run_id.clone(),
                        run_dir: rec.run_dir.clone(),
                        reason: "refused: bundle directory is referenced by a surviving run"
                            .to_string(),
                    });
                    surviving.push(rec);
                    continue;
                }
                if !opts.dry_run {
                    match fs::remove_dir_all(&canon_dir) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => {
                            return Err(e).with_context(|| {
                                format!("removing run bundle '{}'", canon_dir.display())
                            });
                        }
                    }
                }
                removed.push(rec);
            }
            DeleteSafety::AlreadyGone => {
                removed.push(rec);
            }
            DeleteSafety::Refused(reason) => {
                skipped.push(SkippedRun {
                    run_id: rec.run_id.clone(),
                    run_dir: rec.run_dir.clone(),
                    reason,
                });
                surviving.push(rec);
            }
        }
    }

    let mut kept = surviving.len();
    if !opts.dry_run && !removed.is_empty() {
        let removed_ids: HashSet<&str> = removed.iter().map(|r| r.run_id.as_str()).collect();
        let _lock = acquire_index_lock(&abs_root)?;
        if index_path(&abs_root).exists() {
            // Re-read fresh under the combined lock so concurrent appends that landed while
            // bundle directories were being deleted are preserved.
            let fresh = read_index(&abs_root)?;
            let mut fresh_surviving: Vec<RunRecord> = fresh
                .into_iter()
                .filter(|r| !removed_ids.contains(r.run_id.as_str()))
                .collect();
            kept = fresh_surviving.len();
            // Rewrite in chronological (oldest-first) order so future appends stay ordered.
            fresh_surviving.reverse();
            compact_index_locked(&abs_root, &fresh_surviving)?;
        }
    }

    Ok(CleanReport {
        runs_dir: runs_dir_str,
        dry_run: opts.dry_run,
        removed,
        kept,
        skipped,
    })
}

fn compact_index_locked(store_root: &Path, records: &[RunRecord]) -> Result<()> {
    let idx_path = index_path(store_root);

    let mut tmp_path = None;
    let mut tmp_file = None;
    for _ in 0..MAX_ALLOC_ATTEMPTS {
        let candidate = store_root.join(format!(".index.jsonl.tmp.{}", generate_run_id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                tmp_path = Some(candidate);
                tmp_file = Some(f);
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("creating temporary index file '{}'", candidate.display())
                });
            }
        }
    }

    let (Some(tmp_path), Some(mut file)) = (tmp_path, tmp_file) else {
        bail!(
            "failed to create temporary compaction file in '{}'",
            store_root.display()
        );
    };

    let write_res: Result<()> = (|| {
        for rec in records {
            let mut line = serde_json::to_vec(rec).context("serializing RunRecord")?;
            line.push(b'\n');
            file.write_all(&line)
                .with_context(|| format!("writing temporary index '{}'", tmp_path.display()))?;
        }
        file.sync_all()
            .with_context(|| format!("syncing temporary index '{}'", tmp_path.display()))?;
        Ok(())
    })();

    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp_path, &idx_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "atomically replacing '{}' with '{}'",
                idx_path.display(),
                tmp_path.display()
            )
        });
    }

    Ok(())
}

// ================================================================================================
// Tests
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};
    use std::sync::{Arc, Barrier};
    use std::thread;

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "papel-store-test-{prefix}-{}",
            generate_run_id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_resolve_runs_dir_precedence() {
        let cwd = Path::new("/work/project");

        let mk_env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        // 1. --runs-dir beats everything (and expands ~)
        let env = mk_env(&[
            ("PAPEL_RUNS_DIR", "/papel/env/runs"),
            ("PAPER_SIM_RUNS_DIR", "/legacy/env/runs"),
            ("XDG_DATA_HOME", "/xdg"),
            ("HOME", "/home/alice"),
        ]);
        assert_eq!(
            resolve_runs_dir_with_env(Some(Path::new("~/my-runs")), &env, Some(cwd)),
            PathBuf::from("/home/alice/my-runs")
        );
        assert_eq!(
            resolve_runs_dir_with_env(Some(Path::new("rel/runs")), &env, Some(cwd)),
            PathBuf::from("/work/project/rel/runs")
        );

        // 2. $PAPEL_RUNS_DIR beats $PAPER_SIM_RUNS_DIR, $XDG_DATA_HOME, and $HOME (and expands ~)
        let env2 = mk_env(&[
            ("PAPEL_RUNS_DIR", "~/papel-env-runs"),
            ("PAPER_SIM_RUNS_DIR", "~/legacy-env-runs"),
            ("XDG_DATA_HOME", "/xdg"),
            ("HOME", "/home/alice"),
        ]);
        assert_eq!(
            resolve_runs_dir_with_env(None, &env2, Some(cwd)),
            PathBuf::from("/home/alice/papel-env-runs")
        );

        // 3. Legacy $PAPER_SIM_RUNS_DIR fallback when $PAPEL_RUNS_DIR is unset or empty
        let env2_legacy = mk_env(&[
            ("PAPEL_RUNS_DIR", "  "),
            ("PAPER_SIM_RUNS_DIR", "~/legacy-env-runs"),
            ("XDG_DATA_HOME", "/xdg"),
            ("HOME", "/home/alice"),
        ]);
        assert_eq!(
            resolve_runs_dir_with_env(None, &env2_legacy, Some(cwd)),
            PathBuf::from("/home/alice/legacy-env-runs")
        );

        // 4. $XDG_DATA_HOME beats $HOME (empty PAPEL_RUNS_DIR / PAPER_SIM_RUNS_DIR ignored)
        let env3 = mk_env(&[
            ("PAPEL_RUNS_DIR", "   "),
            ("PAPER_SIM_RUNS_DIR", "   "),
            ("XDG_DATA_HOME", "/var/xdg"),
            ("HOME", "/home/alice"),
        ]);
        assert_eq!(
            resolve_runs_dir_with_env(None, &env3, Some(cwd)),
            PathBuf::from("/var/xdg/papel/runs")
        );

        // 4b. Relative $XDG_DATA_HOME is ignored per XDG spec, falling back to $HOME
        let env3_rel = mk_env(&[("XDG_DATA_HOME", "relative/xdg"), ("HOME", "/home/alice")]);
        assert_eq!(
            resolve_runs_dir_with_env_platform(None, &env3_rel, Some(cwd), false),
            PathBuf::from("/home/alice/.local/share/papel/runs")
        );

        // 4c. Tilde $XDG_DATA_HOME (`~/` and `~`) is honored when $HOME is set, ignored when unset
        let env3_tilde = mk_env(&[("XDG_DATA_HOME", "~/xdg-data"), ("HOME", "/home/alice")]);
        assert_eq!(
            resolve_runs_dir_with_env_platform(None, &env3_tilde, Some(cwd), false),
            PathBuf::from("/home/alice/xdg-data/papel/runs")
        );
        let env3_tilde_bare = mk_env(&[("XDG_DATA_HOME", "~"), ("HOME", "/home/alice")]);
        assert_eq!(
            resolve_runs_dir_with_env_platform(None, &env3_tilde_bare, Some(cwd), false),
            PathBuf::from("/home/alice/papel/runs")
        );
        let env3_tilde_no_home = mk_env(&[("XDG_DATA_HOME", "~/xdg-data")]);
        assert_eq!(
            resolve_runs_dir_with_env_platform(None, &env3_tilde_no_home, Some(cwd), false),
            PathBuf::from("/work/project/.papel/runs")
        );

        // 5. $HOME fallback on Unix
        if !cfg!(windows) {
            let env4 = mk_env(&[("XDG_DATA_HOME", ""), ("HOME", "/home/alice")]);
            assert_eq!(
                resolve_runs_dir_with_env(None, &env4, Some(cwd)),
                PathBuf::from("/home/alice/.local/share/papel/runs")
            );
        }

        // 5b. Windows fallback to USERPROFILE when HOME is unset (including `~/` and `~\`)
        let env_win = mk_env(&[
            ("USERPROFILE", "/home/alice"),
            ("LOCALAPPDATA", "/home/alice/AppData/Local"),
        ]);
        assert_eq!(
            resolve_runs_dir_with_env_platform(Some(Path::new("~/win-runs")), &env_win, Some(cwd), true),
            PathBuf::from("/home/alice/win-runs")
        );
        assert_eq!(
            resolve_runs_dir_with_env_platform(Some(Path::new("~\\win-runs")), &env_win, Some(cwd), true),
            PathBuf::from("/home/alice/win-runs")
        );
        assert_eq!(
            resolve_runs_dir_with_env_platform(None, &env_win, Some(cwd), true),
            PathBuf::from("/home/alice/AppData/Local/papel/runs")
        );
        // Unix ignores USERPROFILE when HOME is unset
        assert_eq!(home_dir_from_env(&env_win, false), None);
        assert_eq!(
            home_dir_from_env(&env_win, true).as_deref(),
            Some("/home/alice")
        );

        // 6. ./.papel/runs fallback when no home env vars exist
        let env5 = mk_env(&[]);
        assert_eq!(
            resolve_runs_dir_with_env(None, &env5, Some(cwd)),
            PathBuf::from("/work/project/.papel/runs")
        );

        // Bare ~ expansion
        assert_eq!(
            expand_tilde(Path::new("~"), Some("/home/alice")),
            PathBuf::from("/home/alice")
        );
    }

    #[test]
    fn test_resolve_session_precedence() {
        let env_both = |k: &str| match k {
            "PAPEL_SESSION" => Some("papel-sess".to_string()),
            "PAPER_SIM_SESSION" => Some("legacy-sess".to_string()),
            _ => None,
        };
        let env_legacy_only = |k: &str| match k {
            "PAPER_SIM_SESSION" => Some("legacy-sess".to_string()),
            _ => None,
        };
        let env_empty_papel = |k: &str| match k {
            "PAPEL_SESSION" => Some("   ".to_string()),
            "PAPER_SIM_SESSION" => Some("legacy-sess".to_string()),
            _ => None,
        };

        // CLI flag wins over all env vars
        assert_eq!(
            resolve_session_with_env(Some("flag-sess"), env_both),
            Some("flag-sess".to_string())
        );
        // $PAPEL_SESSION wins over $PAPER_SIM_SESSION
        assert_eq!(
            resolve_session_with_env(Some("  "), env_both),
            Some("papel-sess".to_string())
        );
        assert_eq!(
            resolve_session_with_env(None, env_both),
            Some("papel-sess".to_string())
        );
        // Legacy $PAPER_SIM_SESSION fallback when $PAPEL_SESSION is unset or whitespace
        assert_eq!(
            resolve_session_with_env(None, env_legacy_only),
            Some("legacy-sess".to_string())
        );
        assert_eq!(
            resolve_session_with_env(None, env_empty_papel),
            Some("legacy-sess".to_string())
        );
        // None when nothing is set
        assert_eq!(resolve_session_with_env(None, |_| None), None);
    }

    #[test]
    fn test_utc_formatting_and_slugify() {
        // 1970-01-01T00:00:00Z
        assert_eq!(format_utc_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_filename(0), "1970-01-01T00-00-00Z");

        // 2000-02-29T12:34:56Z (leap day: 11016 days after 1970-01-01)
        let leap_2000 = 11_016 * 86_400 + 12 * 3600 + 34 * 60 + 56;
        assert_eq!(format_utc_iso(leap_2000), "2000-02-29T12:34:56Z");
        assert_eq!(format_utc_filename(leap_2000), "2000-02-29T12-34-56Z");

        // 2024-02-29T23:59:59Z (19782 days after 1970-01-01)
        let leap_2024 = 19_782 * 86_400 + 23 * 3600 + 59 * 60 + 59;
        assert_eq!(format_utc_iso(leap_2024), "2024-02-29T23:59:59Z");

        // Slugify edge cases
        assert_eq!(slugify("Newspaper 1961"), "newspaper-1961");
        assert_eq!(slugify("___Foo---Bar___"), "foo-bar");
        assert_eq!(slugify("...!!!"), "run");
        assert_eq!(slugify(""), "run");
        assert_eq!(
            slugify("science-mechanics-1960-backpage"),
            "science-mechanics-1960-b"
        );
        assert!(slugify("a-very-long-slug-that-exceeds-twenty-four-chars").len() <= 24);
        assert_eq!(
            target_slug(Some(Path::new("/tmp/My Poster_01.yaml")), None),
            "my-poster-01"
        );
        assert_eq!(target_slug(None, None), "run");
    }

    #[test]
    fn test_concurrent_allocate_and_append_16_threads() {
        let store_root = make_temp_dir("concurrent");
        let n_threads = 16usize;
        let barrier = Arc::new(Barrier::new(n_threads));

        let mut handles = Vec::with_capacity(n_threads);
        for i in 0..n_threads {
            let root = store_root.clone();
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                b.wait();
                let bundle = allocate_run_bundle(
                    &root,
                    "render",
                    "newspaper-1961",
                    Some(Path::new(&format!("ad-{i}.yaml"))),
                    None,
                )
                .unwrap();
                let rec = RunRecord {
                    run_id: bundle.run_id.clone(),
                    created_at: bundle.created_at.clone(),
                    created_epoch_s: bundle.created_epoch_s,
                    command: "render".to_string(),
                    preset: "newspaper-1961".to_string(),
                    input: Some(format!("/tmp/ad-{i}.yaml")),
                    session: Some("parallel-sess".to_string()),
                    tag: Some(format!("worker-{i}")),
                    run_dir: bundle.run_dir.display().to_string(),
                    image: bundle.image_path.display().to_string(),
                    json: Some(bundle.json_path.display().to_string()),
                    loupes: Vec::new(),
                    realism_score: Some(0.75),
                    duration_ms: 12.3,
                };
                append_index(&root, &rec).unwrap();
                bundle
            }));
        }

        let mut run_ids = HashSet::new();
        let mut run_dirs = HashSet::new();
        for h in handles {
            let bundle = h.join().unwrap();
            assert!(bundle.run_dir.is_dir());
            assert_eq!(bundle.run_id.len(), 8);
            assert!(run_ids.insert(bundle.run_id));
            assert!(run_dirs.insert(bundle.run_dir));
        }

        assert_eq!(run_ids.len(), n_threads);
        assert_eq!(run_dirs.len(), n_threads);

        // Verify raw index.jsonl has exactly 16 valid JSON lines
        let raw = fs::read_to_string(index_path(&store_root)).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), n_threads);
        for line in &lines {
            let parsed: RunRecord = serde_json::from_str(line).unwrap();
            assert!(run_ids.contains(&parsed.run_id));
        }

        let records = read_index(&store_root).unwrap();
        assert_eq!(records.len(), n_threads);

        let _ = fs::remove_dir_all(&store_root);
    }

    #[test]
    fn test_resolve_run_exact_prefix_ambiguous_missing_and_dirname() {
        let mk = |id: &str, dir_name: &str, ts: u64| RunRecord {
            run_id: id.to_string(),
            created_at: format_utc_iso(ts),
            created_epoch_s: ts,
            command: "render".to_string(),
            preset: "newspaper-1961".to_string(),
            input: None,
            session: None,
            tag: None,
            run_dir: format!("/runs/{dir_name}"),
            image: format!("/runs/{dir_name}/render.jpg"),
            json: Some(format!("/runs/{dir_name}/result.json")),
            loupes: Vec::new(),
            realism_score: None,
            duration_ms: 1.0,
        };

        let records = vec![
            mk("a1b2c3d4", "2026-12-07T00-00-02Z_a1b2c3d4_news_ad", 200),
            mk("a1b2ffff", "2026-12-07T00-00-01Z_a1b2ffff_news_ad", 100),
            mk("deadbeef", "2026-12-07T00-00-00Z_deadbeef_news_ad", 50),
        ];

        // Exact match (case-insensitive)
        assert_eq!(resolve_run(&records, "A1B2C3D4").unwrap().run_id, "a1b2c3d4");
        // Unique prefix (case-insensitive)
        assert_eq!(resolve_run(&records, "DEAD").unwrap().run_id, "deadbeef");
        assert_eq!(resolve_run(&records, "a1b2c").unwrap().run_id, "a1b2c3d4");
        // Exact bundle dir name (including shell tab-completed trailing slash / backslash)
        assert_eq!(
            resolve_run(&records, "2026-12-07T00-00-01Z_a1b2ffff_news_ad")
                .unwrap()
                .run_id,
            "a1b2ffff"
        );
        assert_eq!(
            resolve_run(&records, "2026-12-07T00-00-01Z_a1b2ffff_news_ad/")
                .unwrap()
                .run_id,
            "a1b2ffff"
        );
        assert_eq!(
            resolve_run(&records, "2026-12-07T00-00-01Z_a1b2ffff_news_ad\\")
                .unwrap()
                .run_id,
            "a1b2ffff"
        );
        // Ambiguous prefix lists matching IDs
        let err = resolve_run(&records, "a1b2").unwrap_err().to_string();
        assert!(err.contains("ambiguous"), "err: {err}");
        assert!(err.contains("a1b2c3d4"), "err: {err}");
        assert!(err.contains("a1b2ffff"), "err: {err}");
        // Missing
        let err = resolve_run(&records, "9999").unwrap_err().to_string();
        assert!(err.contains("no run found"), "err: {err}");
    }

    #[test]
    fn test_clean_keep_older_session_and_dry_run() {
        let store_root = make_temp_dir("clean");
        let now = 1_800_000_000u64;
        let day = 86_400u64;

        let add_rec = |epoch_s: u64, session: Option<&str>| -> RunRecord {
            let b = allocate_run_bundle_at(
                &store_root,
                "render",
                "newspaper-1961",
                None,
                None,
                epoch_s,
            )
            .unwrap();
            fs::write(&b.image_path, b"jpg").unwrap();
            let rec = RunRecord {
                run_id: b.run_id,
                created_at: b.created_at,
                created_epoch_s: b.created_epoch_s,
                command: "render".to_string(),
                preset: "newspaper-1961".to_string(),
                input: None,
                session: session.map(str::to_string),
                tag: None,
                run_dir: b.run_dir.display().to_string(),
                image: b.image_path.display().to_string(),
                json: Some(b.json_path.display().to_string()),
                loupes: Vec::new(),
                realism_score: None,
                duration_ms: 5.0,
            };
            append_index(&store_root, &rec).unwrap();
            rec
        };

        // Session A: 3 runs (1 day ago, 5 days ago, 15 days ago)
        let a1 = add_rec(now - 15 * day, Some("sess-a"));
        let a2 = add_rec(now - 5 * day, Some("sess-a"));
        let a3 = add_rec(now - day, Some("sess-a"));
        // Session B: 1 old run (20 days ago) — must stay untouched when --session sess-a
        let b1 = add_rec(now - 20 * day, Some("sess-b"));

        // Must error if neither --keep nor --older-than-days
        assert!(clean_runs_at(&store_root, &CleanOptions::default(), now).is_err());

        // Dry run with --keep 1 --older-than-days 10 --session sess-a: only a1 matches both!
        let dry = clean_runs_at(
            &store_root,
            &CleanOptions {
                keep: Some(1),
                older_than_days: Some(10.0),
                session: Some("sess-a".to_string()),
                dry_run: true,
            },
            now,
        )
        .unwrap();
        assert_eq!(dry.removed.len(), 1);
        assert_eq!(dry.removed[0].run_id, a1.run_id);
        assert_eq!(dry.kept, 3);
        assert!(Path::new(&a1.run_dir).exists(), "dry-run must not delete");
        assert_eq!(read_index(&store_root).unwrap().len(), 4);

        // Execute with --keep 1 --older-than-days 10 --session sess-a
        let rep = clean_runs_at(
            &store_root,
            &CleanOptions {
                keep: Some(1),
                older_than_days: Some(10.0),
                session: Some("sess-a".to_string()),
                dry_run: false,
            },
            now,
        )
        .unwrap();
        assert_eq!(rep.removed.len(), 1);
        assert_eq!(rep.removed[0].run_id, a1.run_id);
        assert!(!Path::new(&a1.run_dir).exists());
        assert!(Path::new(&a2.run_dir).exists());
        assert!(Path::new(&a3.run_dir).exists());
        assert!(Path::new(&b1.run_dir).exists(), "sess-b untouched");
        assert_eq!(read_index(&store_root).unwrap().len(), 3);

        // Clean with only --keep 1 on sess-a removes a2, leaves a3 and b1
        let rep2 = clean_runs_at(
            &store_root,
            &CleanOptions {
                keep: Some(1),
                older_than_days: None,
                session: Some("sess-a".to_string()),
                dry_run: false,
            },
            now,
        )
        .unwrap();
        assert_eq!(rep2.removed.len(), 1);
        assert_eq!(rep2.removed[0].run_id, a2.run_id);
        assert!(!Path::new(&a2.run_dir).exists());
        assert!(Path::new(&a3.run_dir).exists());
        assert!(Path::new(&b1.run_dir).exists());

        // Clean with only --older-than-days 10 globally removes b1, keeps a3
        let rep3 = clean_runs_at(
            &store_root,
            &CleanOptions {
                keep: None,
                older_than_days: Some(10.0),
                session: None,
                dry_run: false,
            },
            now,
        )
        .unwrap();
        assert_eq!(rep3.removed.len(), 1);
        assert_eq!(rep3.removed[0].run_id, b1.run_id);
        assert!(!Path::new(&b1.run_dir).exists());
        assert!(Path::new(&a3.run_dir).exists());
        assert_eq!(read_index(&store_root).unwrap().len(), 1);

        let _ = fs::remove_dir_all(&store_root);
    }

    #[test]
    fn test_clean_path_traversal_safety() {
        let store_root = make_temp_dir("safety-root");
        let external_dir = make_temp_dir("safety-external");
        let sentinel = external_dir.join("precious.txt");
        fs::write(&sentinel, b"do not delete").unwrap();

        // Inject tampered record pointing at external_dir
        let tampered = RunRecord {
            run_id: "bad00001".to_string(),
            created_at: format_utc_iso(1_000),
            created_epoch_s: 1_000,
            command: "render".to_string(),
            preset: "newspaper-1961".to_string(),
            input: None,
            session: None,
            tag: None,
            run_dir: external_dir.display().to_string(),
            image: external_dir.join("render.jpg").display().to_string(),
            json: None,
            loupes: Vec::new(),
            realism_score: None,
            duration_ms: 1.0,
        };
        append_index(&store_root, &tampered).unwrap();

        // Also inject a tampered record pointing directly at store_root itself
        let tampered_root = RunRecord {
            run_id: "bad00002".to_string(),
            created_at: format_utc_iso(1_000),
            created_epoch_s: 1_000,
            command: "render".to_string(),
            preset: "newspaper-1961".to_string(),
            input: None,
            session: None,
            tag: None,
            run_dir: store_root.display().to_string(),
            image: store_root.join("render.jpg").display().to_string(),
            json: None,
            loupes: Vec::new(),
            realism_score: None,
            duration_ms: 1.0,
        };
        append_index(&store_root, &tampered_root).unwrap();

        // Also test symlink inside store_root pointing to external_dir on Unix
        #[cfg(unix)]
        {
            let link_path = store_root.join("2026-01-01T00-00-00Z_bad00003_news_ad");
            std::os::unix::fs::symlink(&external_dir, &link_path).unwrap();
            let tampered_link = RunRecord {
                run_id: "bad00003".to_string(),
                created_at: format_utc_iso(1_000),
                created_epoch_s: 1_000,
                command: "render".to_string(),
                preset: "newspaper-1961".to_string(),
                input: None,
                session: None,
                tag: None,
                run_dir: link_path.display().to_string(),
                image: link_path.join("render.jpg").display().to_string(),
                json: None,
                loupes: Vec::new(),
                realism_score: None,
                duration_ms: 1.0,
            };
            append_index(&store_root, &tampered_link).unwrap();
        }

        let report = clean_runs_at(
            &store_root,
            &CleanOptions {
                keep: Some(0),
                older_than_days: None,
                session: None,
                dry_run: false,
            },
            2_000_000_000,
        )
        .unwrap();

        assert_eq!(report.removed.len(), 0);
        assert!(report.skipped.len() >= 2);
        assert!(external_dir.is_dir(), "external directory MUST NOT be deleted");
        assert!(sentinel.is_file(), "sentinel file inside external dir MUST survive");
        assert!(store_root.is_dir(), "store root MUST NOT be deleted");

        let _ = fs::remove_dir_all(&store_root);
        let _ = fs::remove_dir_all(&external_dir);
    }

    #[test]
    fn test_clean_within_store_path_safety_and_duplicate_run_dir() {
        let store_root = make_temp_dir("within-store-safety");
        let now = 1_800_000_000u64;
        let day = 86_400u64;

        // Create a kept sibling bundle inside store_root with a sentinel file.
        let kept_bundle = allocate_run_bundle_at(
            &store_root,
            "render",
            "newspaper-1961",
            None,
            None,
            now - day,
        )
        .unwrap();
        let kept_sentinel = kept_bundle.run_dir.join("render.jpg");
        fs::write(&kept_sentinel, b"precious kept render").unwrap();
        let kept_rec = RunRecord {
            run_id: kept_bundle.run_id.clone(),
            created_at: kept_bundle.created_at.clone(),
            created_epoch_s: kept_bundle.created_epoch_s,
            command: "render".to_string(),
            preset: "newspaper-1961".to_string(),
            input: None,
            session: Some("keep-sess".to_string()),
            tag: None,
            run_dir: kept_bundle.run_dir.display().to_string(),
            image: kept_sentinel.display().to_string(),
            json: None,
            loupes: Vec::new(),
            realism_score: None,
            duration_ms: 1.0,
        };
        append_index(&store_root, &kept_rec).unwrap();

        let mk_old = |id: &str, run_dir: String| RunRecord {
            run_id: id.to_string(),
            created_at: format_utc_iso(now - 30 * day),
            created_epoch_s: now - 30 * day,
            command: "render".to_string(),
            preset: "newspaper-1961".to_string(),
            input: None,
            session: Some("prune-sess".to_string()),
            tag: None,
            run_dir,
            image: kept_sentinel.display().to_string(),
            json: None,
            loupes: Vec::new(),
            realism_score: None,
            duration_ms: 1.0,
        };

        // 1. Trailing-slash symlink pointing to the kept sibling bundle inside store_root
        #[cfg(unix)]
        {
            let link_path = store_root.join("2026-01-01T00-00-00Z_link0001_news_ad");
            std::os::unix::fs::symlink(&kept_bundle.run_dir, &link_path).unwrap();
            let trailing_slash = format!("{}/", link_path.display());
            append_index(&store_root, &mk_old("link0001", trailing_slash)).unwrap();
        }

        // 2. `..` traversal targeting the kept sibling bundle (`/store/sub/../kept_bundle`)
        let sub_dir = store_root.join("sub");
        fs::create_dir(&sub_dir).unwrap();
        let kept_name = kept_bundle.run_dir.file_name().unwrap().to_str().unwrap();
        let traversal_path = format!("{}/sub/../{}", store_root.display(), kept_name);
        append_index(&store_root, &mk_old("trav0002", traversal_path)).unwrap();

        // 3. Relative run_dir
        append_index(
            &store_root,
            &mk_old("rel00003", format!("relative/{kept_name}")),
        )
        .unwrap();

        // 4. Duplicate run_dir pointing directly at kept_bundle.run_dir (different run_id / session)
        append_index(
            &store_root,
            &mk_old("dup00004", kept_bundle.run_dir.display().to_string()),
        )
        .unwrap();

        // Prune prune-sess with --keep 0: every tampered/duplicate record must be refused!
        let report = clean_runs_at(
            &store_root,
            &CleanOptions {
                keep: Some(0),
                older_than_days: None,
                session: Some("prune-sess".to_string()),
                dry_run: false,
            },
            now,
        )
        .unwrap();

        assert_eq!(report.removed.len(), 0, "no record should be removed");
        let expected_skipped = if cfg!(unix) { 4 } else { 3 };
        assert_eq!(
            report.skipped.len(),
            expected_skipped,
            "skipped: {:?}",
            report.skipped
        );
        assert!(
            kept_bundle.run_dir.is_dir(),
            "kept sibling bundle dir MUST survive"
        );
        assert!(
            kept_sentinel.is_file(),
            "kept sibling bundle sentinel MUST survive"
        );

        // Also test duplicate run_dir within the SAME session using --keep 1
        let dup_same_sess_dir = make_temp_dir("dup-same-session");
        let shared = allocate_run_bundle_at(
            &dup_same_sess_dir,
            "render",
            "newspaper-1961",
            None,
            None,
            now - day,
        )
        .unwrap();
        let shared_file = shared.run_dir.join("render.jpg");
        fs::write(&shared_file, b"shared").unwrap();

        let rec_newer = RunRecord {
            run_id: "new00001".to_string(),
            created_at: format_utc_iso(now - day),
            created_epoch_s: now - day,
            command: "render".to_string(),
            preset: "newspaper-1961".to_string(),
            input: None,
            session: Some("s".to_string()),
            tag: None,
            run_dir: shared.run_dir.display().to_string(),
            image: shared_file.display().to_string(),
            json: None,
            loupes: Vec::new(),
            realism_score: None,
            duration_ms: 1.0,
        };
        let mut rec_older = rec_newer.clone();
        rec_older.run_id = "old00002".to_string();
        rec_older.created_epoch_s = now - 20 * day;
        rec_older.created_at = format_utc_iso(rec_older.created_epoch_s);
        append_index(&dup_same_sess_dir, &rec_older).unwrap();
        append_index(&dup_same_sess_dir, &rec_newer).unwrap();

        let dup_rep = clean_runs_at(
            &dup_same_sess_dir,
            &CleanOptions {
                keep: Some(1),
                older_than_days: None,
                session: Some("s".to_string()),
                dry_run: false,
            },
            now,
        )
        .unwrap();
        assert_eq!(dup_rep.removed.len(), 0);
        assert_eq!(dup_rep.skipped.len(), 1);
        assert_eq!(dup_rep.skipped[0].run_id, "old00002");
        assert!(shared.run_dir.is_dir(), "shared bundle dir MUST survive");
        assert!(shared_file.is_file(), "shared file MUST survive");

        let _ = fs::remove_dir_all(&store_root);
        let _ = fs::remove_dir_all(&dup_same_sess_dir);
    }

    #[test]
    fn test_concurrent_append_and_clean_no_lost_updates() {
        let store_root = make_temp_dir("concurrent-append-clean");
        let now = 1_800_000_000u64;
        let day = 86_400u64;

        // Seed 24 old runs that cleaners will delete.
        for i in 0..24u64 {
            let b = allocate_run_bundle_at(
                &store_root,
                "render",
                "newspaper-1961",
                None,
                None,
                now - (30 + i) * day,
            )
            .unwrap();
            fs::write(&b.image_path, b"old-img").unwrap();
            let rec = RunRecord {
                run_id: b.run_id,
                created_at: b.created_at,
                created_epoch_s: b.created_epoch_s,
                command: "render".to_string(),
                preset: "newspaper-1961".to_string(),
                input: None,
                session: Some("old-sess".to_string()),
                tag: None,
                run_dir: b.run_dir.display().to_string(),
                image: b.image_path.display().to_string(),
                json: Some(b.json_path.display().to_string()),
                loupes: Vec::new(),
                realism_score: None,
                duration_ms: 1.0,
            };
            append_index(&store_root, &rec).unwrap();
        }

        let n_appenders = 8usize;
        let appends_per_thread = 6usize;
        let n_cleaners = 4usize;
        let barrier = Arc::new(Barrier::new(n_appenders + n_cleaners));

        let mut appender_handles = Vec::with_capacity(n_appenders);
        for t in 0..n_appenders {
            let root = store_root.clone();
            let b = Arc::clone(&barrier);
            appender_handles.push(thread::spawn(move || {
                b.wait();
                let mut ids = Vec::with_capacity(appends_per_thread);
                for j in 0..appends_per_thread {
                    let bundle = allocate_run_bundle_at(
                        &root,
                        "render",
                        "newspaper-1961",
                        None,
                        None,
                        now - 60 + j as u64,
                    )
                    .unwrap();
                    let rec = RunRecord {
                        run_id: bundle.run_id.clone(),
                        created_at: bundle.created_at,
                        created_epoch_s: bundle.created_epoch_s,
                        command: "render".to_string(),
                        preset: "newspaper-1961".to_string(),
                        input: None,
                        session: Some(format!("fresh-{t}")),
                        tag: Some(format!("iter-{j}")),
                        run_dir: bundle.run_dir.display().to_string(),
                        image: bundle.image_path.display().to_string(),
                        json: Some(bundle.json_path.display().to_string()),
                        loupes: Vec::new(),
                        realism_score: Some(0.8),
                        duration_ms: 2.0,
                    };
                    append_index(&root, &rec).unwrap();
                    ids.push(bundle.run_id);
                }
                ids
            }));
        }

        let mut cleaner_handles = Vec::with_capacity(n_cleaners);
        for _ in 0..n_cleaners {
            let root = store_root.clone();
            let b = Arc::clone(&barrier);
            cleaner_handles.push(thread::spawn(move || {
                b.wait();
                for _ in 0..3 {
                    clean_runs_at(
                        &root,
                        &CleanOptions {
                            keep: None,
                            older_than_days: Some(10.0),
                            session: None,
                            dry_run: false,
                        },
                        now,
                    )
                    .unwrap();
                }
            }));
        }

        let mut expected_fresh_ids = HashSet::new();
        for h in appender_handles {
            for id in h.join().unwrap() {
                assert!(expected_fresh_ids.insert(id));
            }
        }
        for h in cleaner_handles {
            h.join().unwrap();
        }

        assert_eq!(expected_fresh_ids.len(), n_appenders * appends_per_thread);

        // Verify raw index.jsonl contains valid JSONL on every line and zero lost fresh runs.
        let raw = fs::read_to_string(index_path(&store_root)).unwrap();
        let mut present_ids = HashSet::new();
        for line in raw.lines() {
            assert!(!line.trim().is_empty(), "no blank lines expected");
            let parsed: RunRecord = serde_json::from_str(line).expect("every line must be valid JSONL");
            present_ids.insert(parsed.run_id);
        }

        for id in &expected_fresh_ids {
            assert!(
                present_ids.contains(id),
                "freshly appended run {id} was lost during concurrent clean!"
            );
        }
        assert_eq!(
            present_ids.len(),
            expected_fresh_ids.len(),
            "all old runs should be cleaned while all fresh runs survive"
        );

        let _ = fs::remove_dir_all(&store_root);
    }

    #[test]
    fn test_discover_loupes_and_malformed_index_lines() {
        let store_root = make_temp_dir("loupes");
        let b = allocate_run_bundle(&store_root, "render", "newspaper-1961", None, None).unwrap();
        fs::write(b.run_dir.join("loupe_b.jpg"), b"1").unwrap();
        fs::write(b.run_dir.join("loupe_a.jpg"), b"2").unwrap();
        fs::write(b.run_dir.join("render.jpg"), b"3").unwrap();
        fs::write(b.run_dir.join("loupe_skip.png"), b"4").unwrap();

        let loupes = discover_loupes(&b.run_dir);
        assert_eq!(loupes.len(), 2);
        assert!(loupes[0].ends_with("loupe_a.jpg"));
        assert!(loupes[1].ends_with("loupe_b.jpg"));

        // Write blank + malformed lines alongside a valid record
        let rec = RunRecord {
            run_id: b.run_id.clone(),
            created_at: b.created_at.clone(),
            created_epoch_s: b.created_epoch_s,
            command: "render".to_string(),
            preset: "newspaper-1961".to_string(),
            input: None,
            session: None,
            tag: None,
            run_dir: b.run_dir.display().to_string(),
            image: b.image_path.display().to_string(),
            json: Some(b.json_path.display().to_string()),
            loupes,
            realism_score: None,
            duration_ms: 1.0,
        };
        let valid_line = serde_json::to_string(&rec).unwrap();
        fs::write(
            index_path(&store_root),
            format!("\n{{not valid json}}\n{valid_line}\n   \n"),
        )
        .unwrap();

        let read = read_index(&store_root).unwrap();
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].run_id, b.run_id);

        let _ = fs::remove_dir_all(&store_root);
    }
}
