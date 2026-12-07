use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use papel::pipeline::{PipelineStep, Recipe};
use papel::store::{self, RunRecord};
use rune::{AppHandle, Pixels};

use crate::engine::{
    self, LoadedSource, RenderRequest, RenderResult, RenderWorker, LOUPE_CROP_PX, PREVIEW_MAX_PX,
    THUMB_MAX_PX,
};
use crate::params::{
    available_presets, ParamSession, PresetOption, SliderId, StackPassId, StackPasses,
};

const SOURCE_CACHE_LIMIT: usize = 8;

/// Off-thread snapshot of `index.jsonl` and newly decoded thumbnails.
pub struct DiskRunsSnapshot {
    pub records: Vec<RunRecord>,
    pub thumbs: HashMap<String, (u32, u32, Vec<u8>)>,
    pub index_sig: Option<(u64, SystemTime)>,
}

/// A single generated run displayed in the left gallery sidebar.
#[derive(Clone)]
pub struct RunItem {
    pub record: RunRecord,
    pub display_name: String,
    pub thumb: Pixels,
    pub thumb_size: (u32, u32),
    pub timestamp_short: String,
}

/// Complete reactive UI state for `papel-studio`.
pub struct StudioState {
    pub store_root: PathBuf,
    pub runs: Vec<RunItem>,
    pub selected_run_id: Option<String>,
    pub source_cache: HashMap<String, LoadedSource>,
    source_cache_order: VecDeque<String>,
    pub params: Option<ParamSession>,
    pub presets: Vec<PresetOption>,
    pub preview_pixels: Pixels,
    pub preview_dims: (u32, u32),
    pub preview_full_dims: (usize, usize),
    pub last_live_rgba: Option<(u32, u32, Arc<[u8]>)>,
    pub loupe_mode: bool,
    pub loupe_focus: [f32; 2],
    pub show_original: bool,
    pub render_seq: u64,
    pub load_seq: u64,
    pub rendering: bool,
    pub saving: bool,
    pub generating_sample: bool,
    pub last_render_ms: Option<f64>,
    pub status_notice: Option<String>,
    pub error_notice: Option<String>,
    preserve_startup_error: bool,
    pub dark_mode: Option<bool>,
    pub worker: Option<Arc<RenderWorker>>,
    pub app_handle: Option<AppHandle<StudioState>>,
    pub last_index_sig: Option<(u64, SystemTime)>,
}

/// Read `(byte_len, mtime)` for `index.jsonl` so the background watcher only triggers refreshes
/// when the managed store actually changes on disk.
pub fn index_file_signature(path: &Path) -> Option<(u64, SystemTime)> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    Some((meta.len(), modified))
}

/// Read `index.jsonl` and decode thumbnails only for runs not already present in `existing_images`
/// with a matching image path. Safe to run on background threads.
pub fn load_disk_runs_snapshot(
    store_root: &Path,
    existing_images: &HashMap<String, String>,
) -> anyhow::Result<DiskRunsSnapshot> {
    let index_sig = index_file_signature(&store::index_path(store_root));
    let records = store::read_index(store_root)?;
    let mut thumbs = HashMap::new();
    for rec in &records {
        let already_loaded = existing_images
            .get(&rec.run_id)
            .is_some_and(|prev_path| prev_path == &rec.image);
        if already_loaded {
            continue;
        }
        if let Ok((w, h, rgba)) = engine::load_thumbnail_rgba(Path::new(&rec.image), THUMB_MAX_PX)
            && w > 0
            && h > 0
        {
            thumbs.insert(rec.run_id.clone(), (w, h, rgba));
        }
    }
    Ok(DiskRunsSnapshot {
        records,
        thumbs,
        index_sig,
    })
}

/// Format an ISO-8601 UTC timestamp like `2026-12-07T10:22:40Z` into `12-07 10:22`.
pub fn format_timestamp_short(created_at: &str) -> String {
    let trimmed = created_at.trim();
    if trimmed.is_ascii() {
        if trimmed.len() >= 16 && trimmed.as_bytes().get(10) == Some(&b'T') {
            return format!("{} {}", &trimmed[5..10], &trimmed[11..16]);
        }
        if trimmed.len() > 16 {
            return trimmed[..16].to_string();
        }
        return trimmed.to_string();
    }
    trimmed.chars().take(16).collect()
}

/// Resolve a short human-readable preset label from the preset catalog.
pub fn short_preset_label(preset: &str, presets: &[PresetOption]) -> String {
    if let Some(found) = presets.iter().find(|p| p.name == preset) {
        return found.short_label.clone();
    }
    let title = engine::humanize_slug(preset);
    if title.is_empty() {
        preset.to_string()
    } else {
        title
    }
}

fn make_run_item(
    record: RunRecord,
    existing: Option<&RunItem>,
    decoded_thumb: Option<(u32, u32, Vec<u8>)>,
) -> RunItem {
    let (thumb, thumb_size) = match existing {
        Some(prev) if prev.record.image == record.image && prev.thumb_size.0 > 0 => {
            (prev.thumb.clone(), prev.thumb_size)
        }
        _ => match decoded_thumb {
            Some((w, h, rgba)) if w > 0 && h > 0 => (Pixels::from_rgba(w, h, rgba), (w, h)),
            _ => (Pixels::new(), (0, 0)),
        },
    };
    let display_name = engine::run_display_name(&record);
    let timestamp_short = format_timestamp_short(&record.created_at);
    RunItem {
        record,
        display_name,
        thumb,
        thumb_size,
        timestamp_short,
    }
}

fn strip_matching_appended_steps(recipe: &Recipe, appended: &[PipelineStep]) -> (Recipe, bool) {
    let mut base = recipe.clone();
    if appended.is_empty() || base.steps.len() < appended.len() {
        return (base, false);
    }
    let split_idx = base.steps.len() - appended.len();
    let suffix_matches = base.steps[split_idx..]
        .iter()
        .zip(appended.iter())
        .all(|(a, b)| {
            matches!(
                (serde_json::to_value(a), serde_json::to_value(b)),
                (Ok(va), Ok(vb)) if va == vb
            )
        });
    if suffix_matches {
        base.steps.truncate(split_idx);
        (base, true)
    } else {
        (base, false)
    }
}

fn build_recipe_session(saved_recipe: &Recipe, src: &LoadedSource) -> ParamSession {
    let (base_recipe, stripped) =
        strip_matching_appended_steps(saved_recipe, &src.saved_appended_steps);
    let mut session = ParamSession::from_recipe(base_recipe, src.saved_recipe_path.clone());
    session.set_baseline_seed(src.seed);
    if stripped && !src.saved_appended_steps.is_empty() {
        let (extra, stack) = StackPasses::split_pipeline_steps(&src.saved_appended_steps);
        session.set_extra_appended_steps(extra);
        session.set_stack_passes(stack);
    }
    session
}

fn build_session_for_run(
    record_preset: &str,
    source: Option<&LoadedSource>,
    preset_override: Option<&str>,
) -> Option<ParamSession> {
    if let Some(override_name) = preset_override {
        let mut session = ParamSession::from_preset(override_name)
            .or_else(|_| ParamSession::from_preset(record_preset))
            .or_else(|_| ParamSession::from_preset("cmyk-offset-vintage"))
            .ok()?;
        if let Some(src) = source {
            session.set_baseline_seed(src.seed);
        }
        return Some(session);
    }

    if let Some(src) = source
        && src.is_recipe_run
        && let Some(saved_recipe) = src.saved_recipe.as_ref()
    {
        return Some(build_recipe_session(saved_recipe, src));
    }

    if let Ok(mut session) = ParamSession::from_preset(record_preset) {
        if let Some(src) = source {
            session.set_baseline_seed(src.seed);
            if let Some(saved) = src.saved_params.clone() {
                session.set_current(saved);
            }
            if !src.saved_appended_steps.is_empty() {
                let (extra, stack) = StackPasses::split_pipeline_steps(&src.saved_appended_steps);
                session.set_extra_appended_steps(extra);
                session.set_stack_passes(stack);
            }
        }
        return Some(session);
    }

    if let Some(src) = source
        && let Some(saved_recipe) = src.saved_recipe.as_ref()
    {
        return Some(build_recipe_session(saved_recipe, src));
    }

    let mut fallback = ParamSession::from_preset("cmyk-offset-vintage").ok()?;
    if let Some(src) = source {
        fallback.set_baseline_seed(src.seed);
        if let Some(saved) = src.saved_params.clone() {
            fallback.set_current(saved);
        }
        if !src.saved_appended_steps.is_empty() {
            let (extra, stack) = StackPasses::split_pipeline_steps(&src.saved_appended_steps);
            fallback.set_extra_appended_steps(extra);
            fallback.set_stack_passes(stack);
        }
    }
    Some(fallback)
}

fn copy_text_to_clipboard(text: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        use std::io::Write;
        use std::process::{Command, Stdio};
        if let Ok(mut child) = Command::new("pbcopy")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            return child.wait().is_ok_and(|s| s.success());
        }
        false
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = text;
        false
    }
}

impl StudioState {
    /// Placeholder initializer for `AppSpec::new`; real state is injected via `App::init`.
    pub fn empty_placeholder() -> Self {
        Self::new_empty(PathBuf::from(".papel/runs"))
    }

    fn new_empty(store_root: PathBuf) -> Self {
        Self {
            store_root,
            runs: Vec::new(),
            selected_run_id: None,
            source_cache: HashMap::new(),
            source_cache_order: VecDeque::new(),
            params: None,
            presets: available_presets(),
            preview_pixels: Pixels::new(),
            preview_dims: (0, 0),
            preview_full_dims: (0, 0),
            last_live_rgba: None,
            loupe_mode: false,
            loupe_focus: [0.5, 0.5],
            show_original: false,
            render_seq: 0,
            load_seq: 0,
            rendering: false,
            saving: false,
            generating_sample: false,
            last_render_ms: None,
            status_notice: None,
            error_notice: None,
            preserve_startup_error: false,
            dark_mode: Some(true),
            worker: None,
            app_handle: None,
            last_index_sig: None,
        }
    }

    /// Construct the initial studio state from CLI launch options.
    ///
    /// When `sync_render` is `true` (used by `--screenshot`), the initial selected run is rendered
    /// synchronously before returning so frame 1 is 100% populated without background threads.
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_launch(
        store_root: PathBuf,
        initial_run: Option<&str>,
        initial_preset: Option<&str>,
        initial_stacks: &[String],
        initial_loupe: bool,
        dark_mode: Option<bool>,
        sync_render: bool,
        worker: Option<Arc<RenderWorker>>,
        app_handle: Option<AppHandle<StudioState>>,
    ) -> Self {
        let mut state = Self::new_empty(store_root);
        state.dark_mode = dark_mode;
        state.loupe_mode = initial_loupe;
        state.worker = worker;
        state.app_handle = app_handle;

        let empty_existing = HashMap::new();
        match load_disk_runs_snapshot(&state.store_root, &empty_existing) {
            Ok(snap) => state.apply_disk_runs_snapshot_inner(snap, false),
            Err(err) => {
                state.error_notice = Some(format!("Could not read runs index: {err}"));
                state.preserve_startup_error = true;
            }
        }

        // Determine initial run selection: explicit --run query (ID/dir/prefix/index) or newest.
        let target_run_id = if let Some(query) = initial_run {
            let records: Vec<RunRecord> = state.runs.iter().map(|r| r.record.clone()).collect();
            if let Ok(rec) = store::resolve_run(&records, query) {
                Some(rec.run_id.clone())
            } else if let Ok(idx) = query.trim().parse::<usize>() {
                state.runs.get(idx).map(|r| r.record.run_id.clone())
            } else {
                state.error_notice = Some(format!("Run '{query}' not found"));
                state.preserve_startup_error = true;
                state.runs.first().map(|r| r.record.run_id.clone())
            }
        } else {
            state.runs.first().map(|r| r.record.run_id.clone())
        };

        if let Some(run_id) = target_run_id {
            // Avoid double-rendering if `--preset` or `--stack` overrides the run on startup.
            let preserve_err = state.preserve_startup_error;
            state.load_selection_without_render(&run_id, initial_preset, preserve_err);
            if !initial_stacks.is_empty()
                && let Some(sess) = state.params.as_mut()
            {
                let mut stack = sess.stack_passes.clone();
                let mut stack_err: Option<String> = None;
                for spec in initial_stacks {
                    if let Err(err) = stack.apply_cli_spec(spec) {
                        stack_err = Some(format!("{err}"));
                        break;
                    }
                }
                if let Some(err) = stack_err {
                    state.error_notice = Some(err);
                    state.preserve_startup_error = true;
                } else {
                    sess.set_stack_passes(stack);
                }
            }
            state.dispatch_render(sync_render);
        }

        state
    }

    /// Snapshot of currently loaded `(run_id -> image_path)` pairs that already have valid thumbs.
    pub fn existing_thumb_images(&self) -> HashMap<String, String> {
        self.runs
            .iter()
            .filter(|item| item.thumb_size.0 > 0 && item.thumb_size.1 > 0)
            .map(|item| (item.record.run_id.clone(), item.record.image.clone()))
            .collect()
    }

    /// Currently selected run item, if any.
    pub fn selected_run(&self) -> Option<&RunItem> {
        let id = self.selected_run_id.as_deref()?;
        self.runs.iter().find(|r| r.record.run_id == id)
    }

    /// Whether the active parameter session differs from its preset baseline.
    pub fn is_dirty(&self) -> bool {
        self.params.as_ref().is_some_and(ParamSession::is_dirty)
    }

    /// Whether the active view differs from the selected run's preset/default state.
    pub fn has_unsaved_changes(&self) -> bool {
        if self.is_dirty() {
            return true;
        }
        if let (Some(run), Some(session)) = (self.selected_run(), self.params.as_ref()) {
            return run.record.preset != session.preset_name;
        }
        false
    }

    /// Toggle dark/light theme explicitly relative to the currently effective appearance.
    pub fn toggle_theme(&mut self, currently_dark: bool) {
        self.dark_mode = Some(!currently_dark);
    }

    fn cache_source(&mut self, run_id: String, source: LoadedSource) {
        if self.source_cache.contains_key(&run_id) {
            self.source_cache_order.retain(|id| id != &run_id);
            self.source_cache_order.push_back(run_id.clone());
            self.source_cache.insert(run_id, source);
            return;
        }
        while self.source_cache.len() >= SOURCE_CACHE_LIMIT {
            if let Some(oldest) = self.source_cache_order.pop_front() {
                self.source_cache.remove(&oldest);
            } else if let Some(any_key) = self.source_cache.keys().next().cloned() {
                self.source_cache.remove(&any_key);
            } else {
                break;
            }
        }
        self.source_cache_order.push_back(run_id.clone());
        self.source_cache.insert(run_id, source);
    }

    /// Select a run by its `run_id` and render it (synchronously or via the background worker).
    pub fn select_run(&mut self, run_id: &str, sync_render: bool) {
        if self.selected_run_id.as_deref() == Some(run_id)
            && (self.rendering || (self.params.is_some() && self.source_cache.contains_key(run_id)))
        {
            return;
        }

        let Some(record) = self
            .runs
            .iter()
            .find(|r| r.record.run_id == run_id)
            .map(|r| r.record.clone())
        else {
            return;
        };

        self.preserve_startup_error = false;

        if !sync_render
            && !self.source_cache.contains_key(run_id)
            && let Some(handle) = self.app_handle.clone()
        {
            self.selected_run_id = Some(run_id.to_string());
            self.show_original = false;
            self.last_live_rgba = None;
            self.status_notice = None;
            self.error_notice = None;
            self.preview_pixels = Pixels::new();
            self.preview_dims = (0, 0);
            self.preview_full_dims = (0, 0);
            self.last_render_ms = None;
            self.rendering = true;
            self.render_seq = self.render_seq.wrapping_add(1);
            self.load_seq = self.load_seq.wrapping_add(1);
            let seq = self.load_seq;

            self.params = ParamSession::from_preset(&record.preset).ok();

            let run_id_owned = run_id.to_string();
            match std::thread::Builder::new()
                .name("papel-load-source".into())
                .spawn(move || {
                    let res = engine::load_run_source(&record);
                    handle.update(move |s, _| {
                        s.finish_load_source(seq, run_id_owned, res);
                    });
                }) {
                Ok(_) => {}
                Err(err) => {
                    self.rendering = false;
                    self.error_notice = Some(format!("Failed to start source loader: {err}"));
                }
            }
            return;
        }

        self.load_seq = self.load_seq.wrapping_add(1);
        self.preview_pixels = Pixels::new();
        self.preview_dims = (0, 0);
        self.preview_full_dims = (0, 0);
        self.last_render_ms = None;
        self.load_selection_without_render(run_id, None, false);
        self.dispatch_render(sync_render);
    }

    fn finish_load_source(
        &mut self,
        seq: u64,
        run_id: String,
        res: anyhow::Result<LoadedSource>,
    ) {
        if seq != self.load_seq || self.selected_run_id.as_deref() != Some(run_id.as_str()) {
            return;
        }

        match res {
            Ok(source) => {
                let seed = source.seed;
                self.cache_source(run_id.clone(), source);

                let record_preset = self
                    .runs
                    .iter()
                    .find(|r| r.record.run_id == run_id)
                    .map(|r| r.record.preset.clone())
                    .unwrap_or_default();

                let user_modified_while_loading = self.params.as_ref().is_some_and(|sess| {
                    sess.is_dirty() || sess.preset_name != record_preset
                });

                if !user_modified_while_loading {
                    let cached = self.source_cache.get(&run_id);
                    self.params = build_session_for_run(&record_preset, cached, None);
                } else if let Some(sess) = self.params.as_mut() {
                    let old_baseline_seed = sess.baseline.page.seed;
                    sess.baseline.page.seed = seed;
                    if sess.current.page.seed == old_baseline_seed {
                        sess.current.page.seed = seed;
                    }
                    if let Some(ref mut r) = sess.active_recipe
                        && r.seed == old_baseline_seed
                    {
                        r.seed = seed;
                    }
                    sess.recompute_dirty();
                }

                self.dispatch_render(false);
            }
            Err(err) => {
                self.rendering = false;
                self.preview_pixels = Pixels::new();
                self.preview_dims = (0, 0);
                self.preview_full_dims = (0, 0);
                self.last_live_rgba = None;
                self.error_notice = Some(format!("Failed to load run: {err}"));
            }
        }
    }

    /// Select the previous (`delta = -1`) or next (`delta = 1`) run in the gallery list.
    pub fn select_adjacent_run(&mut self, delta: isize) {
        if self.runs.is_empty() {
            return;
        }
        let current_idx = self
            .selected_run_id
            .as_deref()
            .and_then(|id| self.runs.iter().position(|r| r.record.run_id == id));
        let next_idx = match current_idx {
            Some(i) => (i as isize + delta).clamp(0, (self.runs.len() - 1) as isize) as usize,
            None => 0,
        };
        let next_id = self.runs[next_idx].record.run_id.clone();
        self.select_run(&next_id, false);
    }

    fn load_selection_without_render(
        &mut self,
        run_id: &str,
        preset_override: Option<&str>,
        preserve_error: bool,
    ) {
        let Some(record) = self
            .runs
            .iter()
            .find(|r| r.record.run_id == run_id)
            .map(|r| r.record.clone())
        else {
            return;
        };

        self.selected_run_id = Some(run_id.to_string());
        self.show_original = false;
        self.last_live_rgba = None;
        self.status_notice = None;
        if !preserve_error {
            self.error_notice = None;
        }

        // Reconstruct and cache `PageArtwork` once per run.
        if !self.source_cache.contains_key(run_id) {
            match engine::load_run_source(&record) {
                Ok(source) => {
                    self.cache_source(run_id.to_string(), source);
                }
                Err(err) => {
                    self.rendering = false;
                    self.error_notice = Some(format!("Failed to load run: {err}"));
                }
            }
        }

        let source_ref = self.source_cache.get(run_id);
        self.params = build_session_for_run(&record.preset, source_ref, preset_override);
    }

    /// Switch the active run to a different physical process or publication preset.
    ///
    /// Clears any active custom recipe while preserving active composable `stack_passes`
    /// so the user can audition the same hybrid stack across presets.
    pub fn select_preset(&mut self, preset_name: &str, sync_render: bool) {
        let Some(run_id) = self.selected_run_id.clone() else {
            return;
        };
        let current_seed = self
            .params
            .as_ref()
            .map(|p| p.current.page.seed)
            .or_else(|| self.source_cache.get(&run_id).map(|s| s.seed));
        let prev_stack = self
            .params
            .as_ref()
            .map(|p| p.stack_passes.clone())
            .unwrap_or_default();
        let prev_extra = self
            .params
            .as_ref()
            .filter(|p| !p.is_recipe())
            .map(|p| p.extra_appended_steps.clone())
            .unwrap_or_default();

        match ParamSession::from_preset(preset_name) {
            Ok(mut session) => {
                if let Some(seed) = current_seed {
                    session.set_baseline_seed(seed);
                }
                session.set_extra_appended_steps(prev_extra);
                session.set_stack_passes(prev_stack);
                self.params = Some(session);
                self.show_original = false;
                self.status_notice = None;
                self.error_notice = None;
                self.preserve_startup_error = false;
                self.dispatch_render(sync_render);
            }
            Err(err) => {
                self.error_notice = Some(format!("Unknown preset '{preset_name}': {err}"));
            }
        }
    }

    /// Toggle one composable stack pass on or off and submit a live render.
    pub fn toggle_stack_pass(&mut self, id: StackPassId) {
        let Some(session) = self.params.as_mut() else {
            return;
        };
        session.toggle_stack_pass(id);
        self.show_original = false;
        self.status_notice = None;
        self.dispatch_render(false);
    }

    /// Clear all active composable stack passes and re-render.
    pub fn reset_stack_passes(&mut self) {
        let Some(session) = self.params.as_mut() else {
            return;
        };
        if !session.stack_passes.any_enabled() {
            return;
        }
        session.reset_stack_passes();
        self.show_original = false;
        self.status_notice = None;
        self.dispatch_render(false);
    }

    /// Build the reproducible `papel render ...` CLI command for the current selection.
    pub fn current_cli_command(&self) -> Option<String> {
        let session = self.params.as_ref()?;
        let selected = self.selected_run();
        let source = self
            .selected_run_id
            .as_deref()
            .and_then(|id| self.source_cache.get(id));
        let input_path: Option<&Path> = source
            .and_then(|s| s.input_path.as_deref())
            .or_else(|| {
                selected
                    .and_then(|r| r.record.input.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(Path::new)
            })
            .or_else(|| {
                selected
                    .map(|r| r.record.image.as_str().trim())
                    .filter(|s| !s.is_empty())
                    .map(Path::new)
            });
        let recipe_path = source
            .and_then(|s| s.saved_recipe_path.as_deref())
            .or(session.recipe_path.as_deref());
        let block = source.is_some_and(|s| s.block);
        Some(session.build_cli_command(input_path, recipe_path, block))
    }

    /// Copy the reproducible CLI command to the system clipboard (best-effort via `pbcopy` on macOS).
    pub fn copy_cli_command(&mut self) {
        let Some(cmd) = self.current_cli_command() else {
            return;
        };
        self.error_notice = None;
        if copy_text_to_clipboard(&cmd) {
            self.status_notice = Some("Copied CLI command".to_string());
        } else {
            eprintln!("{cmd}");
            self.status_notice = Some("CLI printed to stderr (clipboard unavailable)".to_string());
        }
    }

    /// Update a live parameter slider and submit a latest-wins render.
    pub fn set_slider(&mut self, id: SliderId, value: f32) {
        if !value.is_finite() {
            return;
        }
        let Some(session) = self.params.as_mut() else {
            return;
        };
        let prev = session.get(id);
        if (prev - value).abs() <= f32::EPSILON {
            return;
        }
        session.set(id, value);
        self.show_original = false;
        self.status_notice = None;
        self.dispatch_render(false);
    }

    /// Reset all parameter sliders back to the active preset baseline.
    pub fn reset_params(&mut self) {
        let Some(session) = self.params.as_mut() else {
            return;
        };
        if !session.is_dirty() {
            return;
        }
        session.reset();
        self.show_original = false;
        self.status_notice = None;
        self.dispatch_render(false);
    }

    /// Toggle 1:1 native-resolution pixel loupe inspection.
    pub fn toggle_loupe(&mut self) {
        if self.selected_run_id.is_none() {
            return;
        }
        self.loupe_mode = !self.loupe_mode;
        if self.show_original {
            self.last_live_rgba = None;
            self.render_seq = self.render_seq.wrapping_add(1);
            self.rendering = false;
            self.apply_original_preview();
        } else {
            self.dispatch_render(false);
        }
    }

    /// Update the normalized `[0..1, 0..1]` loupe focus point on the page.
    pub fn set_loupe_focus(&mut self, fx: f32, fy: f32) {
        if !fx.is_finite() || !fy.is_finite() {
            return;
        }
        let fx = fx.clamp(0.0, 1.0);
        let fy = fy.clamp(0.0, 1.0);
        self.loupe_focus = [fx, fy];
        if self.loupe_mode {
            if self.show_original {
                self.last_live_rgba = None;
                self.render_seq = self.render_seq.wrapping_add(1);
                self.rendering = false;
                self.apply_original_preview();
            } else {
                self.dispatch_render(false);
            }
        }
    }

    /// Handle a click at normalized `(u, v)` inside the preview canvas.
    ///
    /// In full-page view, immediately engages 1:1 Loupe centered on `(u, v)`.
    /// In 1:1 loupe view, maps `(u, v)` through the true displayed crop rectangle so panning
    /// moves accurately even when clamped against page edges.
    pub fn handle_canvas_click(&mut self, u: f32, v: f32) {
        if !u.is_finite() || !v.is_finite() {
            return;
        }
        if self.selected_run_id.is_none() {
            return;
        }
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        if !self.loupe_mode {
            self.loupe_mode = true;
            self.set_loupe_focus(u, v);
        } else {
            let (fw, fh) = if self.show_original {
                self.selected_run_id
                    .as_deref()
                    .and_then(|id| self.source_cache.get(id))
                    .and_then(|src| src.original_image_rgb.as_ref())
                    .map(|rgb| (rgb.w, rgb.h))
                    .unwrap_or(self.preview_full_dims)
            } else {
                self.preview_full_dims
            };

            if fw > 0 && fh > 0 {
                let (x0, y0, cw, ch) =
                    engine::compute_loupe_crop_rect(fw, fh, self.loupe_focus, LOUPE_CROP_PX);
                if cw > 0 && ch > 0 {
                    let next_x = ((x0 as f32 + u * cw as f32) / fw as f32).clamp(0.0, 1.0);
                    let next_y = ((y0 as f32 + v * ch as f32) / fh as f32).clamp(0.0, 1.0);
                    self.set_loupe_focus(next_x, next_y);
                    return;
                }
            }

            let next_x = (self.loupe_focus[0] + (u - 0.5) * 0.25).clamp(0.0, 1.0);
            let next_y = (self.loupe_focus[1] + (v - 0.5) * 0.25).clamp(0.0, 1.0);
            self.set_loupe_focus(next_x, next_y);
        }
    }

    /// Toggle instant A/B comparison between the saved original render and live simulated print.
    pub fn toggle_original(&mut self) {
        if self.selected_run_id.is_none() {
            return;
        }
        self.show_original = !self.show_original;
        if self.show_original {
            if !self.apply_original_preview() {
                self.show_original = false;
                self.status_notice = Some("Original unavailable for this run".to_string());
            }
        } else if let Some((w, h, rgba)) = &self.last_live_rgba {
            self.preview_pixels.set_shared(*w, *h, Arc::clone(rgba));
            self.preview_dims = (*w, *h);
        } else {
            self.dispatch_render(false);
        }
    }

    /// Exit Original / Loupe modes via Escape. Returns `true` if any mode changed.
    pub fn exit_modes(&mut self) -> bool {
        if !self.show_original && !self.loupe_mode {
            return false;
        }
        let was_loupe = self.loupe_mode;
        self.show_original = false;
        self.loupe_mode = false;
        if was_loupe {
            self.dispatch_render(false);
        } else if let Some((w, h, rgba)) = &self.last_live_rgba {
            self.preview_pixels.set_shared(*w, *h, Arc::clone(rgba));
            self.preview_dims = (*w, *h);
        } else {
            self.dispatch_render(false);
        }
        true
    }

    fn apply_original_preview(&mut self) -> bool {
        let Some(run_id) = self.selected_run_id.as_deref() else {
            return false;
        };
        let Some(source) = self.source_cache.get(run_id) else {
            return false;
        };
        if self.loupe_mode
            && let Some(rgb) = &source.original_image_rgb
        {
            let (w, h, rgba) = engine::crop_loupe_rgba(rgb, self.loupe_focus, LOUPE_CROP_PX);
            if w > 0 && h > 0 {
                self.preview_pixels.set(w, h, rgba);
                self.preview_dims = (w, h);
                return true;
            }
        }
        if let Some((w, h, rgba)) = &source.original_image_rgba
            && *w > 0
            && *h > 0
        {
            self.preview_pixels.set_shared(*w, *h, Arc::clone(rgba));
            self.preview_dims = (*w, *h);
            return true;
        }
        if let Some(rgb) = &source.original_image_rgb {
            let rgba = engine::rgb_img_to_rgba8(rgb);
            let (w, h) = (rgb.w as u32, rgb.h as u32);
            if w > 0 && h > 0 {
                self.preview_pixels.set(w, h, rgba);
                self.preview_dims = (w, h);
                return true;
            }
        }
        false
    }

    fn dispatch_render(&mut self, sync_render: bool) {
        let Some(run_id) = self.selected_run_id.clone() else {
            return;
        };
        let Some(source) = self.source_cache.get(&run_id) else {
            return;
        };
        let Some(session) = &self.params else {
            return;
        };

        self.render_seq = self.render_seq.wrapping_add(1);
        let req = RenderRequest {
            seq: self.render_seq,
            run_id,
            artwork: Arc::clone(&source.artwork),
            params: session.current.clone(),
            recipe: session.active_recipe.clone(),
            appended_steps: session.appended_steps(),
            block: source.block,
            loupe: self.loupe_mode,
            loupe_focus: self.loupe_focus,
            preview_max_px: PREVIEW_MAX_PX,
        };

        if sync_render {
            let res = engine::execute_render(&req);
            self.apply_render_result(res);
        } else if let Some(worker) = &self.worker {
            self.rendering = true;
            worker.submit(req);
        } else {
            // In headless unit tests without a worker thread, keep seq updated cleanly.
            self.rendering = true;
        }
    }

    /// Apply a completed render result from the worker, ignoring stale or mismatched frames.
    pub fn apply_render_result(&mut self, res: RenderResult) {
        if res.seq != self.render_seq {
            return;
        }
        if self.selected_run_id.as_deref() != Some(res.run_id.as_str()) {
            return;
        }
        if res.loupe != self.loupe_mode {
            return;
        }
        if self.params.as_ref().map(|p| p.current.name.as_str()) != Some(res.preset.as_str()) {
            return;
        }

        self.rendering = false;
        self.last_render_ms = Some(res.duration_ms);
        if res.image_dims_full.0 > 0 && res.image_dims_full.1 > 0 {
            self.preview_full_dims = res.image_dims_full;
        }

        if let Some(err) = res.error {
            self.preserve_startup_error = false;
            self.error_notice = Some(err);
            return;
        }
        if self.preserve_startup_error {
            self.preserve_startup_error = false;
        } else {
            self.error_notice = None;
        }

        if res.width > 0 && res.height > 0 {
            self.last_live_rgba = Some((res.width, res.height, Arc::clone(&res.rgba)));
            if !self.show_original {
                self.preview_pixels
                    .set_shared(res.width, res.height, res.rgba);
                self.preview_dims = (res.width, res.height);
            }
        }
    }

    /// Save the current tweaked run at full resolution into the managed runs store.
    ///
    /// Runs off-thread when an `AppHandle` is attached so the 60fps UI stays completely fluid.
    pub fn trigger_save_run(&mut self) {
        if self.saving {
            return;
        }
        let Some(run_id) = self.selected_run_id.clone() else {
            return;
        };
        let Some(source) = self.source_cache.get(&run_id).cloned() else {
            return;
        };
        let Some(session) = self.params.as_ref() else {
            return;
        };
        let params = session.current.clone();
        let recipe = session.active_recipe.clone();
        let appended_steps = session.appended_steps();

        let store_root = self.store_root.clone();
        self.saving = true;
        self.preserve_startup_error = false;
        self.error_notice = None;
        self.status_notice = Some("Saving full-res run…".to_string());

        if let Some(handle) = self.app_handle.clone() {
            let existing_images = self.existing_thumb_images();
            match std::thread::Builder::new()
                .name("papel-save".into())
                .spawn(move || {
                    let result = engine::save_tweaked_run(
                        &store_root,
                        &source,
                        &params,
                        recipe.as_ref(),
                        &appended_steps,
                        Some(&run_id),
                        Some("studio"),
                    );
                    let snap = if result.is_ok() {
                        load_disk_runs_snapshot(&store_root, &existing_images).ok()
                    } else {
                        None
                    };
                    handle.update(move |s, _| {
                        s.finish_save_run(result, snap);
                    });
                }) {
                Ok(_) => {}
                Err(err) => {
                    self.saving = false;
                    self.status_notice = None;
                    self.error_notice = Some(format!("Failed to start save thread: {err}"));
                }
            }
        } else {
            let result = engine::save_tweaked_run(
                &store_root,
                &source,
                &params,
                recipe.as_ref(),
                &appended_steps,
                Some(&run_id),
                Some("studio"),
            );
            self.finish_save_run(result, None);
        }
    }

    fn finish_save_run(
        &mut self,
        result: anyhow::Result<RunRecord>,
        snap: Option<DiskRunsSnapshot>,
    ) {
        self.saving = false;
        match result {
            Ok(rec) => {
                let saved_id = rec.run_id.clone();
                if let Some(snap) = snap {
                    self.apply_disk_runs_snapshot(snap);
                } else {
                    self.refresh_runs();
                }
                self.status_notice = Some(format!("Saved run {saved_id}"));
            }
            Err(err) => {
                self.status_notice = None;
                self.error_notice = Some(format!("Save failed: {err}"));
            }
        }
    }

    /// Generate a starter sample run in the managed store and select it.
    pub fn trigger_generate_sample(&mut self) {
        if self.generating_sample {
            return;
        }
        let store_root = self.store_root.clone();
        self.generating_sample = true;
        self.preserve_startup_error = false;
        self.error_notice = None;
        self.status_notice = Some("Generating sample…".to_string());

        if let Some(handle) = self.app_handle.clone() {
            let existing_images = self.existing_thumb_images();
            match std::thread::Builder::new()
                .name("papel-sample".into())
                .spawn(move || {
                    let result = engine::generate_sample_run(&store_root);
                    let snap = if result.is_ok() {
                        load_disk_runs_snapshot(&store_root, &existing_images).ok()
                    } else {
                        None
                    };
                    handle.update(move |s, _| {
                        s.finish_generate_sample(result, snap);
                    });
                }) {
                Ok(_) => {}
                Err(err) => {
                    self.generating_sample = false;
                    self.status_notice = None;
                    self.error_notice = Some(format!("Failed to start sample thread: {err}"));
                }
            }
        } else {
            let result = engine::generate_sample_run(&store_root);
            self.finish_generate_sample(result, None);
        }
    }

    fn finish_generate_sample(
        &mut self,
        result: anyhow::Result<RunRecord>,
        snap: Option<DiskRunsSnapshot>,
    ) {
        self.generating_sample = false;
        match result {
            Ok(rec) => {
                let new_id = rec.run_id.clone();
                if let Some(snap) = snap {
                    self.apply_disk_runs_snapshot_inner(snap, false);
                } else {
                    let existing_images = self.existing_thumb_images();
                    if let Ok(snap) = load_disk_runs_snapshot(&self.store_root, &existing_images) {
                        self.apply_disk_runs_snapshot_inner(snap, false);
                    }
                }
                if !self.runs.iter().any(|r| r.record.run_id == new_id) {
                    self.runs.insert(0, make_run_item(rec, None, None));
                }
                self.select_run(&new_id, self.worker.is_none());
                self.status_notice = Some(format!("Created sample {new_id}"));
            }
            Err(err) => {
                self.status_notice = None;
                self.error_notice = Some(format!("Sample failed: {err}"));
            }
        }
    }

    /// Re-read `index.jsonl`, preserving existing thumbnails and active selection.
    /// Runs off-thread when an `AppHandle` is attached.
    pub fn refresh_runs(&mut self) {
        if let Some(handle) = self.app_handle.clone() {
            let store_root = self.store_root.clone();
            let existing_images = self.existing_thumb_images();
            match std::thread::Builder::new()
                .name("papel-refresh".into())
                .spawn(move || {
                    let res = load_disk_runs_snapshot(&store_root, &existing_images);
                    handle.update(move |s, _| match res {
                        Ok(snap) => s.apply_disk_runs_snapshot(snap),
                        Err(err) => {
                            s.error_notice = Some(format!("Could not read runs index: {err}"));
                        }
                    });
                }) {
                Ok(_) => {}
                Err(err) => {
                    self.error_notice = Some(format!("Failed to start refresh thread: {err}"));
                }
            }
        } else {
            let existing_images = self.existing_thumb_images();
            match load_disk_runs_snapshot(&self.store_root, &existing_images) {
                Ok(snap) => self.apply_disk_runs_snapshot(snap),
                Err(err) => {
                    self.error_notice = Some(format!("Could not read runs index: {err}"));
                }
            }
        }
    }

    /// Apply a pre-loaded runs snapshot on the UI thread without performing any disk I/O.
    pub fn apply_disk_runs_snapshot(&mut self, snap: DiskRunsSnapshot) {
        self.apply_disk_runs_snapshot_inner(snap, true);
    }

    fn apply_disk_runs_snapshot_inner(&mut self, mut snap: DiskRunsSnapshot, reconcile_selection: bool) {
        self.last_index_sig = snap.index_sig;

        let prev_by_id: HashMap<String, RunItem> = self
            .runs
            .drain(..)
            .map(|item| (item.record.run_id.clone(), item))
            .collect();

        self.runs = snap
            .records
            .into_iter()
            .map(|rec| {
                let decoded = snap.thumbs.remove(&rec.run_id);
                let existing = prev_by_id.get(&rec.run_id);
                make_run_item(rec, existing, decoded)
            })
            .collect();

        let valid_ids: HashSet<&str> = self
            .runs
            .iter()
            .map(|r| r.record.run_id.as_str())
            .collect();
        self.source_cache.retain(|k, _| valid_ids.contains(k.as_str()));
        self.source_cache_order
            .retain(|k| valid_ids.contains(k.as_str()));

        if !reconcile_selection {
            return;
        }

        if self.runs.is_empty() {
            self.selected_run_id = None;
            self.params = None;
            self.preview_pixels = Pixels::new();
            self.preview_dims = (0, 0);
            self.preview_full_dims = (0, 0);
            self.last_live_rgba = None;
            self.rendering = false;
            self.show_original = false;
            self.loupe_mode = false;
            self.last_render_ms = None;
            self.source_cache.clear();
            self.source_cache_order.clear();
            self.load_seq = self.load_seq.wrapping_add(1);
            self.render_seq = self.render_seq.wrapping_add(1);
            return;
        }

        let selection_valid = self
            .selected_run_id
            .as_deref()
            .is_some_and(|id| self.runs.iter().any(|r| r.record.run_id == id));
        if !selection_valid
            && let Some(first_id) = self.runs.first().map(|r| r.record.run_id.clone())
        {
            self.select_run(&first_id, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "papel_studio_test_{}_{}_{}",
            std::process::id(),
            label,
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp store dir");
        dir
    }

    fn dummy_rgba(w: u32, h: u32, val: u8) -> Arc<[u8]> {
        Arc::from(vec![val; (w * h * 4) as usize].into_boxed_slice())
    }

    #[test]
    fn initializes_cleanly_on_empty_store() {
        let dir = unique_temp_dir("empty");
        let state = StudioState::new_for_launch(
            dir.clone(),
            None,
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        assert!(state.runs.is_empty());
        assert!(state.selected_run_id.is_none());
        assert!(state.params.is_none());
        assert_eq!(state.preview_dims, (0, 0));
        assert!(!state.loupe_mode);
        assert!(!state.show_original);
        assert!(!state.is_dirty());
        assert!(!state.presets.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_preset_sliders_loupe_original_and_reset() {
        let dir = unique_temp_dir("interactive");
        let rec = engine::generate_sample_run(&dir).expect("generate sample run");
        let mut state = StudioState::new_for_launch(
            dir.clone(),
            Some(&rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        assert_eq!(state.runs.len(), 1);
        assert_eq!(state.selected_run_id.as_deref(), Some(rec.run_id.as_str()));
        assert!(state.params.is_some());
        assert!(state.preview_dims.0 > 0 && state.preview_dims.1 > 0);
        assert!(state.last_render_ms.is_some());
        assert!(!state.is_dirty());

        // Switch preset synchronously.
        state.select_preset("riso-pink-blue", true);
        assert_eq!(
            state.params.as_ref().unwrap().preset_name,
            "riso-pink-blue"
        );
        assert!(!state.is_dirty());

        // Slider update marks dirty and increments render_seq.
        let seq_before = state.render_seq;
        let orig_grain = state.params.as_ref().unwrap().get(SliderId::PaperGrain);
        let new_grain = if (orig_grain - 0.08).abs() > 0.01 {
            0.08
        } else {
            0.03
        };
        state.set_slider(SliderId::PaperGrain, new_grain);
        assert!(state.is_dirty());
        assert!(state.render_seq > seq_before);

        // Reset restores baseline cleanly.
        state.reset_params();
        assert!(!state.is_dirty());
        assert!((state.params.as_ref().unwrap().get(SliderId::PaperGrain) - orig_grain).abs() < 1e-4);

        // Toggle Loupe on and off.
        state.toggle_loupe();
        assert!(state.loupe_mode);
        state.set_loupe_focus(0.25, 0.75);
        assert_eq!(state.loupe_focus, [0.25, 0.75]);

        // Toggle Original A/B comparison.
        let had_original = state
            .source_cache
            .get(&rec.run_id)
            .is_some_and(|s| s.original_image_rgba.is_some() || s.original_image_rgb.is_some());
        state.toggle_original();
        assert_eq!(state.show_original, had_original);
        if state.show_original {
            state.toggle_original();
            assert!(!state.show_original);
        }

        // Escape exits loupe mode.
        assert!(state.exit_modes());
        assert!(!state.loupe_mode);
        assert!(!state.show_original);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ignores_stale_render_results() {
        let dir = unique_temp_dir("stale");
        let rec = engine::generate_sample_run(&dir).expect("generate sample run");
        let mut state = StudioState::new_for_launch(
            dir.clone(),
            Some(&rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        state.render_seq = 10;
        state.rendering = true;

        // Result with lower seq must be ignored.
        let stale = RenderResult {
            seq: 9,
            run_id: rec.run_id.clone(),
            preset: rec.preset.clone(),
            loupe: false,
            width: 4,
            height: 4,
            rgba: dummy_rgba(4, 4, 11),
            duration_ms: 1.0,
            image_dims_full: (40, 40),
            error: None,
        };
        state.apply_render_result(stale);
        assert!(state.rendering, "stale result must not clear rendering state");
        assert_ne!(state.preview_dims, (4, 4));

        // Result for wrong run_id must also be ignored.
        let wrong_run = RenderResult {
            seq: 10,
            run_id: "ffffffff".to_string(),
            preset: rec.preset.clone(),
            loupe: false,
            width: 6,
            height: 6,
            rgba: dummy_rgba(6, 6, 22),
            duration_ms: 2.0,
            image_dims_full: (60, 60),
            error: None,
        };
        state.apply_render_result(wrong_run);
        assert!(state.rendering);
        assert_ne!(state.preview_dims, (6, 6));

        // Result with wrong loupe flag must be ignored.
        let wrong_loupe = RenderResult {
            seq: 10,
            run_id: rec.run_id.clone(),
            preset: rec.preset.clone(),
            loupe: true,
            width: 5,
            height: 5,
            rgba: dummy_rgba(5, 5, 33),
            duration_ms: 1.5,
            image_dims_full: (50, 50),
            error: None,
        };
        state.apply_render_result(wrong_loupe);
        assert!(state.rendering);
        assert_ne!(state.preview_dims, (5, 5));

        // Result with wrong preset name must be ignored.
        let wrong_preset = RenderResult {
            seq: 10,
            run_id: rec.run_id.clone(),
            preset: "xerox-zine-1982".to_string(),
            loupe: false,
            width: 7,
            height: 7,
            rgba: dummy_rgba(7, 7, 44),
            duration_ms: 2.5,
            image_dims_full: (70, 70),
            error: None,
        };
        state.apply_render_result(wrong_preset);
        assert!(state.rendering);
        assert_ne!(state.preview_dims, (7, 7));

        // Matching seq, run_id, loupe & preset applies cleanly.
        let fresh = RenderResult {
            seq: 10,
            run_id: rec.run_id.clone(),
            preset: rec.preset.clone(),
            loupe: false,
            width: 8,
            height: 10,
            rgba: dummy_rgba(8, 10, 200),
            duration_ms: 42.5,
            image_dims_full: (800, 1000),
            error: None,
        };
        state.apply_render_result(fresh);
        assert!(!state.rendering);
        assert_eq!(state.preview_dims, (8, 10));
        assert_eq!(state.preview_full_dims, (800, 1000));
        assert_eq!(state.last_render_ms, Some(42.5));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restores_saved_params_on_reload() {
        let dir = unique_temp_dir("saved_params");
        let rec = engine::generate_sample_run(&dir).expect("generate sample run");
        let mut state = StudioState::new_for_launch(
            dir.clone(),
            Some(&rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        let tweaked_yellowing = 0.37;
        state.set_slider(SliderId::PaperYellowing, tweaked_yellowing);
        assert!(state.is_dirty());
        assert!(state.has_unsaved_changes());

        state.trigger_save_run();
        assert!(state.error_notice.is_none(), "save error: {:?}", state.error_notice);
        assert_eq!(state.runs.len(), 2);
        let saved_id = state.runs[0].record.run_id.clone();
        assert_ne!(saved_id, rec.run_id);

        // Reload fresh StudioState pointing at the saved run and verify saved_params restored.
        let reloaded = StudioState::new_for_launch(
            dir.clone(),
            Some(&saved_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );
        let restored = reloaded
            .params
            .as_ref()
            .expect("params loaded")
            .get(SliderId::PaperYellowing);
        assert!(
            (restored - tweaked_yellowing).abs() < 1e-3,
            "expected restored yellowing ~{tweaked_yellowing}, got {restored}"
        );
        assert!(reloaded.is_dirty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loupe_click_enters_loupe_pans_from_edges_and_guards_nan() {
        let dir = unique_temp_dir("loupe_click");
        let rec = engine::generate_sample_run(&dir).expect("generate sample run");
        let mut state = StudioState::new_for_launch(
            dir.clone(),
            Some(&rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        // NaN inputs must be ignored before and after loupe activation.
        state.handle_canvas_click(f32::NAN, 0.5);
        assert!(!state.loupe_mode);
        assert_eq!(state.loupe_focus, [0.5, 0.5]);

        state.set_loupe_focus(f32::INFINITY, 0.2);
        assert_eq!(state.loupe_focus, [0.5, 0.5]);

        let grain_before = state.params.as_ref().unwrap().get(SliderId::PaperGrain);
        state.set_slider(SliderId::PaperGrain, f32::NAN);
        assert_eq!(
            state.params.as_ref().unwrap().get(SliderId::PaperGrain),
            grain_before
        );

        // Clicking in full-page view immediately enters 1:1 Loupe at that point.
        state.handle_canvas_click(0.0, 0.0);
        assert!(state.loupe_mode);
        assert_eq!(state.loupe_focus, [0.0, 0.0]);

        // Set a large full dimension where the old delta pan would stall near the left/top edge.
        state.preview_full_dims = (2000, 2000);
        state.handle_canvas_click(0.9, 0.9);
        let expected = (0.9 * LOUPE_CROP_PX as f32) / 2000.0;
        assert!(
            (state.loupe_focus[0] - expected).abs() < 1e-4,
            "expected edge-unblocked pan x ~{expected}, got {}",
            state.loupe_focus[0]
        );
        assert!(
            (state.loupe_focus[1] - expected).abs() < 1e-4,
            "expected edge-unblocked pan y ~{expected}, got {}",
            state.loupe_focus[1]
        );

        // NaN click while in loupe mode must not corrupt focus.
        let focus_before = state.loupe_focus;
        state.handle_canvas_click(0.5, f32::NAN);
        assert_eq!(state.loupe_focus, focus_before);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tracks_has_unsaved_changes_for_sliders_and_presets() {
        let dir = unique_temp_dir("unsaved");
        let rec = engine::generate_sample_run(&dir).expect("generate sample run");
        let mut state = StudioState::new_for_launch(
            dir.clone(),
            Some(&rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        assert!(!state.has_unsaved_changes());

        // Switching to a different preset marks unsaved even if sliders match preset defaults.
        let alt_preset = if rec.preset == "xerox-zine-1982" {
            "riso-pink-blue"
        } else {
            "xerox-zine-1982"
        };
        state.select_preset(alt_preset, true);
        assert!(!state.is_dirty());
        assert!(state.has_unsaved_changes());

        // Switching back to original preset clears unsaved changes.
        state.select_preset(&rec.preset, true);
        assert!(!state.has_unsaved_changes());

        // Adjusting a slider marks unsaved changes; resetting clears it.
        state.set_slider(SliderId::PaperYellowing, 0.42);
        assert!(state.has_unsaved_changes());
        state.reset_params();
        assert!(!state.has_unsaved_changes());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preserves_startup_missing_run_error_and_handles_utf8_timestamps() {
        let dir = unique_temp_dir("startup_err");
        let _rec = engine::generate_sample_run(&dir).expect("generate sample run");
        let state = StudioState::new_for_launch(
            dir.clone(),
            Some("missing-run-id"),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        assert!(
            state
                .error_notice
                .as_deref()
                .is_some_and(|e| e.contains("missing-run-id")),
            "expected startup error to be preserved, got {:?}",
            state.error_notice
        );

        assert_eq!(
            format_timestamp_short("2026-12-07T10:22:40Z"),
            "12-07 10:22"
        );
        assert_eq!(format_timestamp_short("short"), "short");
        assert_eq!(
            format_timestamp_short("日本語のタイムスタンプ文字列テスト長い値"),
            "日本語のタイムスタンプ文字列テス"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stack_passes_launch_toggle_preset_switch_and_recipe_run_reload() {
        let dir = unique_temp_dir("stack_and_recipe");
        let rec = engine::generate_sample_run(&dir).expect("generate sample run");

        // Launch with --stack flags applied synchronously.
        let stacks = vec!["deboss:0.85".to_string(), "xerox:3".to_string()];
        let mut state = StudioState::new_for_launch(
            dir.clone(),
            Some(&rec.run_id),
            None,
            &stacks,
            false,
            Some(true),
            true,
            None,
            None,
        );
        assert!(state.error_notice.is_none(), "unexpected error: {:?}", state.error_notice);
        assert!(state.preview_dims.0 > 0 && state.preview_dims.1 > 0);
        let sess = state.params.as_ref().unwrap();
        assert!(sess.stack_passes.deboss_relief);
        assert!((sess.stack_passes.deboss_depth - 0.85).abs() < 1e-4);
        assert!(sess.stack_passes.xerox_recopy);
        assert!((sess.stack_passes.xerox_generations - 3.0).abs() < 1e-4);
        assert!(state.is_dirty());

        let cli_cmd = state.current_cli_command().expect("cli command");
        assert!(cli_cmd.starts_with("papel render "));
        assert!(cli_cmd.contains("--append '{\"deboss_sheet\":"));
        assert!(cli_cmd.contains("--append '{\"xerox_copy\":"));

        // Switching presets preserves active stack passes.
        state.select_preset("letterpress-broadside", true);
        let sess = state.params.as_ref().unwrap();
        assert_eq!(sess.preset_name, "letterpress-broadside");
        assert!(sess.stack_passes.deboss_relief);
        assert!(sess.stack_passes.xerox_recopy);

        // Save stacked preset run and reload it; verify stack passes restore cleanly.
        state.trigger_save_run();
        assert!(state.error_notice.is_none(), "save error: {:?}", state.error_notice);
        let saved_id = state.runs[0].record.run_id.clone();
        let reloaded = StudioState::new_for_launch(
            dir.clone(),
            Some(&saved_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );
        let reloaded_sess = reloaded.params.as_ref().unwrap();
        assert!(!reloaded_sess.is_recipe());
        assert!(reloaded_sess.stack_passes.deboss_relief);
        assert!(reloaded_sess.stack_passes.xerox_recopy);

        // Save a custom --recipe run directly into the store and load it in StudioState.
        let base_params = papel::model::load_preset("riso-pink-blue").unwrap();
        let mut custom_recipe = papel::pipeline::export_preset_to_recipe(&base_params);
        custom_recipe.name = "riso-xerox-hybrid-test".to_string();
        let base_step_count = custom_recipe.steps.len();
        let source = state.source_cache.get(&rec.run_id).cloned().unwrap();
        let recipe_rec = engine::save_tweaked_run(
            &dir,
            &source,
            &base_params,
            Some(&custom_recipe),
            &[],
            None,
            Some("recipe"),
        )
        .expect("save custom recipe run");

        let mut recipe_state = StudioState::new_for_launch(
            dir.clone(),
            Some(&recipe_rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );
        assert!(
            recipe_state.error_notice.is_none(),
            "recipe load error: {:?}",
            recipe_state.error_notice
        );
        assert!(recipe_state.preview_dims.0 > 0);
        let rs = recipe_state.params.as_ref().unwrap();
        assert!(rs.is_recipe());
        assert_eq!(rs.preset_name, "riso-xerox-hybrid-test");
        assert_eq!(rs.active_recipe.as_ref().unwrap().steps.len(), base_step_count);

        // Stack a pass onto the custom recipe, save, and reload without double-applying steps.
        recipe_state.toggle_stack_pass(StackPassId::RollerTracks);
        recipe_state.trigger_save_run();
        assert!(recipe_state.error_notice.is_none());
        let saved_recipe_id = recipe_state.runs[0].record.run_id.clone();

        let mut reloaded_recipe = StudioState::new_for_launch(
            dir.clone(),
            Some(&saved_recipe_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );
        let rrs = reloaded_recipe.params.as_ref().unwrap();
        assert!(rrs.is_recipe());
        assert!(rrs.stack_passes.roller_tracks);
        assert_eq!(
            rrs.active_recipe.as_ref().unwrap().steps.len(),
            base_step_count,
            "reloading saved recipe run must not duplicate appended_steps into base recipe"
        );

        // Switching to a built-in preset clears active_recipe while keeping stack_passes active.
        reloaded_recipe.select_preset("xerox-zine-1982", true);
        let switched = reloaded_recipe.params.as_ref().unwrap();
        assert!(!switched.is_recipe());
        assert!(switched.stack_passes.roller_tracks);

        // Reset clears stack passes.
        reloaded_recipe.reset_params();
        assert!(!reloaded_recipe.params.as_ref().unwrap().stack_passes.any_enabled());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_recipe_named_like_builtin_preset_reloads_as_custom_recipe() {
        let dir = unique_temp_dir("recipe_builtin_name");
        let sample = engine::generate_sample_run(&dir).expect("generate sample run");
        let base_state = StudioState::new_for_launch(
            dir.clone(),
            Some(&sample.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        let base_params = papel::model::load_preset("riso-pink-blue").unwrap();
        let mut custom_recipe = papel::pipeline::export_preset_to_recipe(&base_params);
        custom_recipe.name = "riso-pink-blue".to_string();
        custom_recipe.steps.push(
            papel::pipeline::parse_step_spec(r#"{"spirit_fade":{"fade":0.5}}"#).unwrap(),
        );
        let expected_steps = custom_recipe.steps.len();

        let source = base_state.source_cache.get(&sample.run_id).cloned().unwrap();
        let recipe_rec = engine::save_tweaked_run(
            &dir,
            &source,
            &base_params,
            Some(&custom_recipe),
            &[],
            None,
            Some("exported"),
        )
        .expect("save custom recipe named riso-pink-blue");

        // Sync load path must recognize it as a custom recipe, not stock preset riso-pink-blue.
        let mut sync_state = StudioState::new_for_launch(
            dir.clone(),
            Some(&recipe_rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );
        assert!(sync_state.error_notice.is_none());
        let sess = sync_state.params.as_ref().expect("session loaded");
        assert!(sess.is_recipe(), "expected custom recipe session");
        assert_eq!(sess.preset_name, "riso-pink-blue");
        assert_eq!(
            sess.active_recipe.as_ref().unwrap().steps.len(),
            expected_steps
        );

        // Async finish_load_source path must also switch from optimistic preset placeholder to recipe.
        sync_state.source_cache.clear();
        sync_state.params = ParamSession::from_preset("riso-pink-blue").ok();
        sync_state.load_seq = 99;
        let loaded_src = engine::load_run_source(&recipe_rec).expect("load source");
        sync_state.finish_load_source(99, recipe_rec.run_id.clone(), Ok(loaded_src));
        let async_sess = sync_state.params.as_ref().expect("async session loaded");
        assert!(
            async_sess.is_recipe(),
            "async finish_load_source must load custom recipe even when preset placeholder matched"
        );
        assert_eq!(
            async_sess.active_recipe.as_ref().unwrap().steps.len(),
            expected_steps
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preserves_non_shortcut_appended_steps_across_reload_render_save_and_copy_cli() {
        let dir = unique_temp_dir("preserve_non_shortcut");
        let sample = engine::generate_sample_run(&dir).expect("generate sample run");
        let base_state = StudioState::new_for_launch(
            dir.clone(),
            Some(&sample.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        let base_params = papel::model::load_preset("riso-pink-blue").unwrap();
        let spirit_step =
            papel::pipeline::parse_step_spec(r#"{"spirit_fade":{"fade":0.55}}"#).unwrap();
        let mut studio_stack = StackPasses::default();
        studio_stack.apply_cli_spec("deboss:0.80").unwrap();
        let mut appended = vec![spirit_step];
        appended.extend(studio_stack.to_pipeline_steps());

        let mut source = base_state.source_cache.get(&sample.run_id).cloned().unwrap();
        source.block = true;
        let saved_rec = engine::save_tweaked_run(
            &dir,
            &source,
            &base_params,
            None,
            &appended,
            None,
            Some("cli-append"),
        )
        .expect("save preset run with non-shortcut appended step");

        // Reload, render synchronously, inspect Copy CLI, and re-save.
        let mut state = StudioState::new_for_launch(
            dir.clone(),
            Some(&saved_rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );
        assert!(state.error_notice.is_none(), "unexpected error: {:?}", state.error_notice);
        assert!(state.preview_dims.0 > 0 && state.preview_dims.1 > 0);
        let sess = state.params.as_ref().expect("session");
        assert!(!sess.is_recipe());
        assert_eq!(sess.extra_appended_steps.len(), 1);
        assert!(sess.stack_passes.deboss_relief);
        assert_eq!(sess.appended_steps().len(), 2);

        let cli = state.current_cli_command().expect("cli command");
        assert!(cli.contains("--block"), "expected --block in {cli}");
        assert!(cli.contains("spirit_fade"), "expected spirit_fade in {cli}");
        assert!(cli.contains("deboss_sheet"), "expected deboss_sheet in {cli}");

        // Save from Studio and reload again to verify full round-trip preservation.
        state.trigger_save_run();
        assert!(state.error_notice.is_none(), "save error: {:?}", state.error_notice);
        let resaved_id = state.runs[0].record.run_id.clone();
        assert_ne!(resaved_id, saved_rec.run_id);

        let reloaded = StudioState::new_for_launch(
            dir.clone(),
            Some(&resaved_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );
        let rs = reloaded.params.as_ref().expect("reloaded session");
        assert_eq!(rs.extra_appended_steps.len(), 1);
        assert!(rs.stack_passes.deboss_relief);
        let cli2 = reloaded.current_cli_command().expect("reloaded cli");
        assert!(cli2.contains("spirit_fade"), "expected spirit_fade after resave in {cli2}");
        assert!(cli2.contains("deboss_sheet"), "expected deboss_sheet after resave in {cli2}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn polish_title_case_labels_duplicate_click_guard_seed_sync_and_cli_fallback() {
        let presets = available_presets();
        assert_eq!(
            short_preset_label("mixed-screen-riso", &presets),
            "Mixed Screen Riso"
        );
        assert_eq!(short_preset_label("riso-pink-blue", &presets), "Riso Pink/Blue");

        let dir = unique_temp_dir("async_guards");
        let rec = engine::generate_sample_run(&dir).expect("generate sample run");
        let mut state = StudioState::new_for_launch(
            dir.clone(),
            Some(&rec.run_id),
            None,
            &[],
            false,
            Some(true),
            true,
            None,
            None,
        );

        // Fallback input path in current_cli_command when source.input_path is None:
        // 1) falls back to record.input
        if let Some(src) = state.source_cache.get_mut(&rec.run_id) {
            src.input_path = None;
        }
        if let Some(item) = state.runs.iter_mut().find(|r| r.record.run_id == rec.run_id) {
            item.record.input = Some("/tmp/fallback-spec.yaml".to_string());
        }
        let cmd_input = state.current_cli_command().expect("cli with record.input fallback");
        assert!(cmd_input.contains("--spec /tmp/fallback-spec.yaml"));

        // 2) falls back to record.image when record.input is also None
        if let Some(item) = state.runs.iter_mut().find(|r| r.record.run_id == rec.run_id) {
            item.record.input = None;
        }
        let cmd_img = state.current_cli_command().expect("cli with record.image fallback");
        assert!(cmd_img.contains("--artwork "));
        assert!(cmd_img.contains(&rec.image));

        // Duplicate-click guard while loading a recipe run (params == None && rendering == true)
        state.source_cache.clear();
        state.params = None;
        state.rendering = true;
        let load_seq_before = state.load_seq;
        state.select_run(&rec.run_id, false);
        assert_eq!(
            state.load_seq, load_seq_before,
            "double-clicking an already-loading run with params == None must not restart load"
        );

        // Seed sync when user modified another slider while loading
        let mut sess = ParamSession::from_preset(&rec.preset).unwrap();
        sess.set(SliderId::PaperYellowing, 0.31);
        assert_eq!(sess.baseline.page.seed, 0);
        assert_eq!(sess.current.page.seed, 0);
        state.params = Some(sess);
        state.load_seq = 55;
        let loaded = engine::load_run_source(&rec).expect("load source");
        assert_eq!(loaded.seed, 42);
        state.finish_load_source(55, rec.run_id.clone(), Ok(loaded));
        let synced = state.params.as_ref().unwrap();
        assert_eq!(synced.baseline.page.seed, 42);
        assert_eq!(
            synced.current.page.seed, 42,
            "current seed should sync with loaded seed when user did not edit seed"
        );
        assert!(synced.is_dirty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
