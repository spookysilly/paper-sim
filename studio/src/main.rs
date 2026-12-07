mod engine;
mod params;
mod state;
mod ui;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use clap::Parser;
use papel::store;
use rune::{App, AppSpec, Chrome, ColorScheme, Key, KeyEvent, Tx};

use crate::engine::RenderWorker;
use crate::params::StackPasses;
use crate::state::StudioState;

#[derive(Parser, Debug)]
#[command(
    name = "papel-studio",
    about = "Native Rune desktop gallery and live print parameter studio for papel"
)]
struct Cli {
    /// Managed runs store directory (defaults to PAPEL_RUNS_DIR / XDG / ~/.local/share/papel/runs)
    #[arg(long, value_name = "DIR")]
    runs_dir: Option<PathBuf>,

    /// Initial run to select by run ID, bundle directory name, unique ID prefix, or 0-based index
    #[arg(long, value_name = "ID_OR_PREFIX")]
    run: Option<String>,

    /// Switch the initially selected run to this preset on startup
    #[arg(long, value_name = "NAME")]
    preset: Option<String>,

    /// Append composable stack pass(es) on startup (e.g. xerox:2, deboss:0.85, bleed:180, thermal:0.65, roller:0.50)
    #[arg(long = "stack", value_name = "PASS[:VAL]")]
    stack: Vec<String>,

    /// Start with 1:1 pixel Loupe toggled on
    #[arg(long)]
    loupe: bool,

    /// Render the real Rune UI headlessly to a PNG screenshot and exit
    #[arg(long, value_name = "OUT.png")]
    screenshot: Option<PathBuf>,

    /// Window or screenshot width in points
    #[arg(long, default_value_t = 1360.0)]
    width: f32,

    /// Window or screenshot height in points
    #[arg(long, default_value_t = 860.0)]
    height: f32,

    /// Screenshot scale factor (HiDPI multiplier)
    #[arg(long, default_value_t = 2.0)]
    scale: f32,

    /// Initial color theme: "dark", "light", or "system"
    #[arg(long, default_value = "dark")]
    theme: String,
}

fn parse_theme(raw: &str) -> Result<(Option<bool>, &'static str, ColorScheme)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "dark" => Ok((Some(true), "dark", ColorScheme::Dark)),
        "light" => Ok((Some(false), "light", ColorScheme::Light)),
        "system" | "auto" => Ok((None, "dark", ColorScheme::System)),
        other => bail!("invalid --theme '{other}' (expected 'dark', 'light', or 'system')"),
    }
}

fn handle_key(s: &mut StudioState, ev: &KeyEvent, tx: &mut Tx) -> bool {
    if ev.is_command('s') && !ev.mods.shift && !ev.mods.alt {
        s.trigger_save_run();
        return true;
    }

    if tx.text_focused() {
        return false;
    }

    match &ev.key {
        Key::Escape => s.exit_modes(),
        Key::Up if !ev.mods.cmd && !ev.mods.ctrl && !ev.mods.alt => {
            s.select_adjacent_run(-1);
            true
        }
        Key::Down if !ev.mods.cmd && !ev.mods.ctrl && !ev.mods.alt => {
            s.select_adjacent_run(1);
            true
        }
        Key::Text(ch) if !ev.mods.cmd && !ev.mods.ctrl && !ev.mods.alt => {
            match ch.as_str() {
                "l" | "L" => {
                    s.toggle_loupe();
                    true
                }
                "o" | "O" => {
                    s.toggle_original();
                    true
                }
                "r" | "R" => {
                    s.refresh_runs();
                    true
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn build_spec(width: f32, height: f32) -> AppSpec<StudioState> {
    let mut spec = AppSpec::new(
        "Papel",
        (width, height),
        StudioState::empty_placeholder,
        ui::view,
    );
    spec.min_size = Some((960.0, 620.0));
    spec.on_key = Some(handle_key);
    spec
}

fn studio_chrome() -> Chrome {
    Chrome {
        full_size_content: false,
        traffic_lights: None,
        drag_regions: false,
    }
}

fn validate_cli(cli: &Cli) -> Result<()> {
    if !cli.width.is_finite() || !(320.0..=16384.0).contains(&cli.width) {
        bail!(
            "invalid --width '{}' (expected finite value in 320..=16384)",
            cli.width
        );
    }
    if !cli.height.is_finite() || !(240.0..=16384.0).contains(&cli.height) {
        bail!(
            "invalid --height '{}' (expected finite value in 240..=16384)",
            cli.height
        );
    }
    if !cli.scale.is_finite() || !(0.25..=8.0).contains(&cli.scale) {
        bail!(
            "invalid --scale '{}' (expected finite value in 0.25..=8.0)",
            cli.scale
        );
    }
    let mut stack_check = StackPasses::default();
    for spec in &cli.stack {
        stack_check.apply_cli_spec(spec)?;
    }
    Ok(())
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    validate_cli(&cli)?;
    let (dark_mode, rune_theme, color_scheme) = parse_theme(&cli.theme)?;
    let store_root = store::resolve_runs_dir(cli.runs_dir.as_deref());

    if let Some(out_path) = cli.screenshot {
        let state = StudioState::new_for_launch(
            store_root,
            cli.run.as_deref(),
            cli.preset.as_deref(),
            &cli.stack,
            cli.loupe,
            dark_mode,
            true,
            None,
            None,
        );

        let size_arg = format!(
            "{}x{}",
            cli.width.round() as u32,
            cli.height.round() as u32
        );
        let scale_arg = format!("{}", cli.scale);
        let rune_args = vec![
            "--snap".to_string(),
            out_path.to_string_lossy().into_owned(),
            "--size".to_string(),
            size_arg,
            "--scale".to_string(),
            scale_arg,
            "--theme".to_string(),
            rune_theme.to_string(),
            "--settle".to_string(),
        ];

        App::new(build_spec(cli.width, cli.height))
            .chrome(studio_chrome())
            .color_scheme(color_scheme)
            .init(move || state)
            .args(rune_args)
            .try_run()
            .map_err(|err| anyhow!("headless screenshot failed: {err}"))?;
        return Ok(());
    }

    rune::prewarm_gpu();

    let app = App::new(build_spec(cli.width, cli.height))
        .chrome(studio_chrome())
        .color_scheme(color_scheme)
        .args(Vec::<String>::new());
    let handle = app.handle();

    let render_handle = handle.clone();
    let worker = Arc::new(RenderWorker::spawn(move |res| {
        render_handle.update(move |s, _| {
            s.apply_render_result(res);
        });
    }));

    let state = StudioState::new_for_launch(
        store_root.clone(),
        cli.run.as_deref(),
        cli.preset.as_deref(),
        &cli.stack,
        cli.loupe,
        dark_mode,
        false,
        Some(Arc::clone(&worker)),
        Some(handle.clone()),
    );

    let watch_handle = handle.clone();
    let watch_store_root = store_root.clone();
    let watch_index = store::index_path(&watch_store_root);
    let mut last_sig = state.last_index_sig;
    let mut known_thumbs: HashMap<String, String> = state.existing_thumb_images();
    let (shutdown_tx, shutdown_rx) = mpsc::channel::<()>();

    let watch_thread = std::thread::Builder::new()
        .name("papel-index-watch".into())
        .spawn(move || loop {
            match shutdown_rx.recv_timeout(Duration::from_secs(2)) {
                Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            let sig = state::index_file_signature(&watch_index);
            if sig != last_sig {
                match state::load_disk_runs_snapshot(&watch_store_root, &known_thumbs) {
                    Ok(snap) => {
                        last_sig = snap.index_sig;
                        let mut next_known = HashMap::with_capacity(snap.records.len());
                        for rec in &snap.records {
                            let had_thumb = known_thumbs
                                .get(&rec.run_id)
                                .is_some_and(|prev_img| prev_img == &rec.image);
                            let decoded_thumb = snap
                                .thumbs
                                .get(&rec.run_id)
                                .is_some_and(|(w, h, _)| *w > 0 && *h > 0);
                            if had_thumb || decoded_thumb {
                                next_known.insert(rec.run_id.clone(), rec.image.clone());
                            }
                        }
                        known_thumbs = next_known;
                        watch_handle.update(move |s, _| {
                            s.apply_disk_runs_snapshot(snap);
                        });
                    }
                    Err(err) => {
                        last_sig = sig;
                        let msg = format!("Could not read runs index: {err}");
                        watch_handle.update(move |s, _| {
                            s.error_notice = Some(msg);
                        });
                    }
                }
            }
        })
        .ok();

    app.init(move || state).run();

    let _ = shutdown_tx.send(());
    if let Some(join_handle) = watch_thread {
        let _ = join_handle.join();
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("papel-studio: {err}");
        std::process::exit(1);
    }
}
