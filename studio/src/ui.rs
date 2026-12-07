use rune::{
    col, el, oklch, oklcha, row, spacer, text, Align, Color, Cursor, Cx, El, ImageFilter,
    ScrollSpec, Shadow, SurfaceFit,
};
use rune_kit::{
    Badge, BadgeVariant, Button, ButtonVariant, ControlSize, Divider, Kit, ScrollBar, Slider,
};

use crate::params::{
    core_sliders, process_sliders, ParamSession, PresetOption, SliderSpec, StackPassId,
};
use crate::state::{short_preset_label, RunItem, StudioState};

const SIDEBAR_WIDTH: f32 = 248.0;
const INSPECTOR_WIDTH: f32 = 316.0;
const HEADER_HEIGHT: f32 = 48.0;

/// Root 3-pane studio layout: Runs Gallery | Live Paper Canvas | Parameter Inspector.
pub fn view(s: &StudioState, cx: &mut Cx<StudioState>) -> El {
    let dark = s.dark_mode.unwrap_or_else(|| cx.system_dark());
    let k = Kit::neutral(dark);

    row()
        .w_full()
        .h_full()
        .fill(k.c.page)
        .child(runs_sidebar(s, &k, dark))
        .child(Divider::vertical().build(&k))
        .child(center_stage(s, &k, dark))
        .child(Divider::vertical().build(&k))
        .child(inspector_panel(s, &k, dark))
}

fn stage_backdrop(dark: bool) -> Color {
    if dark {
        oklch(0.162, 0.004, 265.0)
    } else {
        oklch(0.925, 0.004, 265.0)
    }
}

fn active_card_fill(dark: bool) -> Color {
    if dark {
        oklch(0.275, 0.014, 256.0)
    } else {
        oklch(0.955, 0.012, 256.0)
    }
}

// ================================================================================================
// Left Sidebar: Generated Runs Gallery
// ================================================================================================

fn runs_sidebar(s: &StudioState, k: &Kit, dark: bool) -> El {
    let header = row()
        .w_full()
        .h(HEADER_HEIGHT)
        .px(14.0)
        .gap(8.0)
        .center_y()
        .child(
            text("Papel")
                .font(k.ty.body_medium)
                .color(k.c.text_base),
        )
        .child(
            Badge::new(s.runs.len().to_string())
                .variant(BadgeVariant::Subtle)
                .mono()
                .build(k),
        )
        .child(spacer())
        .child(
            Button::new("Refresh")
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .help("Reload runs from store (R)")
                .on_press(|s: &mut StudioState| s.refresh_runs())
                .build(k),
        );

    let body = if s.runs.is_empty() {
        col()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .px(20.0)
            .center()
            .gap(10.0)
            .child(
                text("No runs yet")
                    .font(k.ty.body_medium)
                    .color(k.c.text_base)
                    .align(Align::Center),
            )
            .child(
                text("Render via papel CLI or create a starter sample.")
                    .font(k.ty.small)
                    .color(k.c.text_muted)
                    .wrap()
                    .align(Align::Center),
            )
            .child(
                Button::new(if s.generating_sample {
                    "Generating…"
                } else {
                    "Generate Sample"
                })
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Regular)
                .disabled(s.generating_sample)
                .on_press(|s: &mut StudioState| s.trigger_generate_sample())
                .build(k),
            )
    } else {
        let mut list = col()
            .key("runs-list")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .px(10.0)
            .py(10.0)
            .gap(6.0);

        for item in &s.runs {
            let selected = s.selected_run_id.as_deref() == Some(item.record.run_id.as_str());
            list = list.child(run_card(item, selected, &s.presets, k, dark));
        }
        list.scroll_bar(k)
    };

    let footer = row()
        .w_full()
        .h(40.0)
        .px(10.0)
        .gap(6.0)
        .center_y()
        .child(
            Button::new(if s.generating_sample {
                "Generating…"
            } else {
                "+ Sample"
            })
            .variant(ButtonVariant::GhostMuted)
            .control_size(ControlSize::Small)
            .disabled(s.generating_sample)
            .on_press(|s: &mut StudioState| s.trigger_generate_sample())
            .build(k),
        )
        .child(spacer())
        .child(
            Button::new(if dark { "Light Theme" } else { "Dark Theme" })
                .variant(ButtonVariant::GhostMuted)
                .control_size(ControlSize::Small)
                .help("Toggle Light / Dark theme")
                .on_press(move |s: &mut StudioState| s.toggle_theme(dark))
                .build(k),
        );

    col()
        .w(SIDEBAR_WIDTH)
        .shrink_by(0.0)
        .h_full()
        .min_h(0.0)
        .fill(k.c.bg_base)
        .child(header)
        .child(Divider::horizontal().build(k))
        .child(body)
        .child(Divider::horizontal().build(k))
        .child(footer)
}

fn run_card(
    item: &RunItem,
    selected: bool,
    presets: &[PresetOption],
    k: &Kit,
    dark: bool,
) -> El {
    let run_id = item.record.run_id.clone();
    let short_preset = short_preset_label(&item.record.preset, presets);
    let short_id: String = item.record.run_id.chars().take(8).collect();
    let meta = match item.record.tag.as_deref().filter(|t| !t.is_empty()) {
        Some(tag) => format!("{} · {}", item.timestamp_short, tag),
        None => format!("{} · {}", item.timestamp_short, short_id),
    };

    let thumb_base = el()
        .w(44.0)
        .h(56.0)
        .shrink_by(0.0)
        .radius(k.radius.sm)
        .fill(stage_backdrop(dark))
        .border(0.5, k.c.border_base);

    let thumb = if item.thumb_size == (0, 0) {
        thumb_base
            .center()
            .child(text("—").font(k.ty.small).color(k.c.text_faint))
    } else {
        thumb_base.pixels_fit(&item.thumb, SurfaceFit::Fit)
    };

    let info = col()
        .grow(1.0)
        .min_w(0.0)
        .gap(4.0)
        .child(
            text(&item.display_name)
                .font(k.ty.ui_medium)
                .color(k.c.text_base)
                .truncate(),
        )
        .child(
            row().w_full().center_y().child(
                Badge::new(short_preset)
                    .variant(BadgeVariant::Subtle)
                    .build(k),
            ),
        )
        .child(
            text(meta)
                .font(k.ty.small)
                .color(k.c.text_faint)
                .truncate(),
        );

    let card = row()
        .key(format!("run-card-{}", item.record.run_id))
        .w_full()
        .padding(8.0)
        .gap(10.0)
        .items_center()
        .radius(k.radius.md)
        .cursor(Cursor::Pointer)
        .child(thumb)
        .child(info)
        .on_press(move |s: &mut StudioState| s.select_run(&run_id, false));

    if selected {
        card.fill(active_card_fill(dark))
            .border(1.0, k.c.bg_accent)
    } else {
        k.interactive(card.border(1.0, Color::TRANSPARENT))
    }
}

// ================================================================================================
// Center Canvas: Top Bar & Paper Preview Viewport
// ================================================================================================

fn center_stage(s: &StudioState, k: &Kit, dark: bool) -> El {
    let has_selection = s.selected_run().is_some();
    let is_dirty = s.is_dirty();

    let title = s
        .selected_run()
        .map(|r| r.display_name.as_str())
        .unwrap_or("Papel");

    let active_preset = s
        .params
        .as_ref()
        .map(|p| short_preset_label(&p.preset_name, &s.presets));

    let mut left_cluster = row()
        .grow(1.0)
        .min_w(0.0)
        .gap(8.0)
        .center_y()
        .child(
            text(title)
                .font(k.ty.body_medium)
                .color(k.c.text_base)
                .truncate(),
        );

    if let Some(preset_label) = active_preset {
        left_cluster = left_cluster.child(
            Badge::new(preset_label)
                .variant(BadgeVariant::Neutral)
                .build(k),
        );
    }

    if s.has_unsaved_changes() {
        left_cluster = left_cluster.child(
            Badge::new("Modified")
                .variant(BadgeVariant::Warning)
                .build(k),
        );
    }

    if s.show_original {
        left_cluster = left_cluster.child(
            Badge::new("Original")
                .variant(BadgeVariant::Warning)
                .build(k),
        );
    } else if s.rendering {
        left_cluster = left_cluster.child(
            text("Rendering…")
                .font(k.ty.mono)
                .color(k.c.text_muted),
        );
    } else if let Some(ms) = s.last_render_ms {
        left_cluster = left_cluster.child(
            text(format!("{ms:.0} ms"))
                .font(k.ty.mono)
                .color(k.c.text_muted),
        );
    }

    let right_cluster = row()
        .gap(6.0)
        .center_y()
        .shrink_by(0.0)
        .child(
            Button::new("Loupe 1:1")
                .variant(if s.loupe_mode {
                    ButtonVariant::Contrast
                } else {
                    ButtonVariant::Outline
                })
                .control_size(ControlSize::Small)
                .pressed(s.loupe_mode)
                .disabled(!has_selection)
                .help("Toggle 1:1 pixel loupe (L)")
                .on_press(|s: &mut StudioState| s.toggle_loupe())
                .build(k),
        )
        .child(
            Button::new("Original")
                .variant(if s.show_original {
                    ButtonVariant::Contrast
                } else {
                    ButtonVariant::Outline
                })
                .control_size(ControlSize::Small)
                .pressed(s.show_original)
                .disabled(!has_selection)
                .help("Compare against original render (O)")
                .on_press(|s: &mut StudioState| s.toggle_original())
                .build(k),
        )
        .child(
            Button::new("Copy CLI")
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .disabled(!has_selection)
                .help("Copy reproducible papel CLI command")
                .on_press(|s: &mut StudioState| s.copy_cli_command())
                .build(k),
        )
        .child(
            Button::new("Reset")
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .disabled(!is_dirty)
                .help("Reset sliders and stack passes to defaults")
                .on_press(|s: &mut StudioState| s.reset_params())
                .build(k),
        )
        .child(
            Button::new(if s.saving { "Saving…" } else { "Save Run" })
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Small)
                .disabled(!has_selection || s.saving)
                .help("Save full-resolution tweaked run (Cmd/Ctrl+S)")
                .on_press(|s: &mut StudioState| s.trigger_save_run())
                .build(k),
        );

    let top_bar = row()
        .w_full()
        .h(HEADER_HEIGHT)
        .px(16.0)
        .gap(12.0)
        .center_y()
        .fill(k.c.bg_base)
        .child(left_cluster)
        .child(right_cluster);

    let viewport = preview_viewport(s, k, dark);

    col()
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .child(top_bar)
        .child(Divider::horizontal().build(k))
        .child(viewport)
}

fn notice_badge(s: &StudioState, k: &Kit) -> Option<El> {
    if let Some(err) = &s.error_notice {
        Some(
            Badge::new(err.clone())
                .variant(BadgeVariant::Danger)
                .build(k),
        )
    } else {
        s.status_notice.as_ref().map(|notice| {
            Badge::new(notice.clone())
                .variant(BadgeVariant::Success)
                .build(k)
        })
    }
}

fn preview_viewport(s: &StudioState, k: &Kit, dark: bool) -> El {
    let stage = col()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .fill(stage_backdrop(dark))
        .padding(24.0)
        .center()
        .gap(12.0);

    if s.selected_run().is_none() {
        let mut empty = stage
            .child(
                text("No run selected")
                    .font(k.ty.body_medium)
                    .color(k.c.text_base),
            )
            .child(
                text("Select a run from the gallery or generate a starter sample to start tweaking print parameters.")
                    .font(k.ty.small)
                    .color(k.c.text_muted)
                    .wrap()
                    .align(Align::Center),
            )
            .child(
                Button::new(if s.generating_sample {
                    "Generating…"
                } else {
                    "Generate Sample"
                })
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Regular)
                .disabled(s.generating_sample)
                .on_press(|s: &mut StudioState| s.trigger_generate_sample())
                .build(k),
            );
        if let Some(badge) = notice_badge(s, k) {
            empty = empty.child(badge);
        }
        return empty;
    }

    let (pw, ph) = s.preview_dims;
    if pw == 0 || ph == 0 {
        let mut placeholder = stage.child(
            text(if s.rendering {
                "Rendering print simulation…"
            } else {
                "Preview unavailable"
            })
            .font(k.ty.ui)
            .color(k.c.text_muted),
        );
        if let Some(badge) = notice_badge(s, k) {
            placeholder = placeholder.child(badge);
        }
        return placeholder;
    }

    let ratio = pw as f32 / ph.max(1) as f32;
    let frame_border = if dark {
        oklcha(1.0, 0.0, 0.0, 0.12)
    } else {
        oklcha(0.0, 0.0, 0.0, 0.14)
    };
    let drop_ambient = Shadow {
        x: 0.0,
        y: 12.0,
        blur: 32.0,
        spread: 0.0,
        color: if dark {
            oklcha(0.0, 0.0, 0.0, 0.55)
        } else {
            oklcha(0.15, 0.01, 265.0, 0.18)
        },
        inset: false,
    };
    let drop_contact = Shadow {
        x: 0.0,
        y: 2.0,
        blur: 6.0,
        spread: 0.0,
        color: if dark {
            oklcha(0.0, 0.0, 0.0, 0.35)
        } else {
            oklcha(0.15, 0.01, 265.0, 0.08)
        },
        inset: false,
    };

    let mut frame_el = el().key("preview-frame").aspect_fit(ratio);
    if s.loupe_mode {
        frame_el = frame_el.max_w(pw as f32).max_h(ph as f32);
    }

    let paper_frame = frame_el
        .radius(2.0)
        .border(1.0, frame_border)
        .box_shadow(drop_ambient)
        .box_shadow(drop_contact)
        .pixels_fit(&s.preview_pixels, SurfaceFit::Fit)
        .image_filter(if s.loupe_mode {
            ImageFilter::Nearest
        } else {
            ImageFilter::Linear
        })
        .cursor(Cursor::Pointer)
        .on_press_tx(|s: &mut StudioState, tx| {
            if let Some(pt) = tx.press_point()
                && pt.w > 1.0
                && pt.h > 1.0
            {
                s.handle_canvas_click(pt.x / pt.w, pt.y / pt.h);
            }
        });

    let caption = if s.loupe_mode && s.show_original {
        format!(
            "1:1 Pixel Loupe (Original Render) · {}×{} px · Focus {:.0}%, {:.0}% · Click to pan",
            pw,
            ph,
            s.loupe_focus[0] * 100.0,
            s.loupe_focus[1] * 100.0
        )
    } else if s.loupe_mode {
        format!(
            "1:1 Pixel Loupe · {}×{} px · Focus {:.0}%, {:.0}% · Click to pan",
            pw,
            ph,
            s.loupe_focus[0] * 100.0,
            s.loupe_focus[1] * 100.0
        )
    } else if s.show_original {
        format!(
            "Original Render · {}×{} px · Press O to return to live print",
            pw, ph
        )
    } else if s.preview_full_dims.0 > 0 && s.preview_full_dims.1 > 0 {
        format!(
            "{}×{} preview · Full {}×{} px · Click artwork to inspect 1:1",
            pw, ph, s.preview_full_dims.0, s.preview_full_dims.1
        )
    } else {
        format!("{}×{} preview · Click artwork to inspect 1:1", pw, ph)
    };

    let mut footer_row = row()
        .w_full()
        .center()
        .gap(8.0)
        .child(text(caption).font(k.ty.small).color(k.c.text_faint).truncate());
    if let Some(badge) = notice_badge(s, k) {
        footer_row = footer_row.child(badge);
    }

    stage.child(paper_frame).child(footer_row)
}

// ================================================================================================
// Right Panel: Live Parameter Inspector
// ================================================================================================

fn inspector_panel(s: &StudioState, k: &Kit, dark: bool) -> El {
    let mut header = row()
        .w_full()
        .h(HEADER_HEIGHT)
        .px(14.0)
        .gap(8.0)
        .center_y()
        .child(
            text("Controls")
                .font(k.ty.body_medium)
                .color(k.c.text_base),
        )
        .child(spacer());

    if let Some(session) = &s.params {
        if session.is_recipe() {
            header = header.child(
                Badge::new("Recipe")
                    .variant(BadgeVariant::Neutral)
                    .build(k),
            );
        } else {
            header = header.child(
                Badge::new(session.process_kind().label())
                    .variant(BadgeVariant::Neutral)
                    .build(k),
            );
        }
    }

    let body = match &s.params {
        Some(session) => inspector_body(session, &s.presets, k, dark),
        None => col()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .px(16.0)
            .py(20.0)
            .child(
                text("Select a run to inspect and tweak print parameters.")
                    .font(k.ty.small)
                    .color(k.c.text_muted)
                    .wrap(),
            ),
    };

    col()
        .w(INSPECTOR_WIDTH)
        .shrink_by(0.0)
        .h_full()
        .min_h(0.0)
        .fill(k.c.bg_base)
        .child(header)
        .child(Divider::horizontal().build(k))
        .child(body)
}

fn inspector_body(session: &ParamSession, presets: &[PresetOption], k: &Kit, dark: bool) -> El {
    let kind = session.process_kind();
    let process_presets: Vec<&PresetOption> = presets
        .iter()
        .filter(|p| p.category == "process")
        .collect();
    let publication_presets: Vec<&PresetOption> = presets
        .iter()
        .filter(|p| p.category != "process")
        .collect();

    let mut scroll_col = col()
        .key("inspector-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .px(14.0)
        .py(10.0)
        .gap(9.0);

    let active_preset_name = if session.is_recipe() {
        ""
    } else {
        session.preset_name.as_str()
    };

    // Section 1: Process / Preset Selector
    let mut preset_section = col()
        .w_full()
        .gap(6.0)
        .child(section_heading("PROCESS", k))
        .child(preset_chip_grid(
            &process_presets,
            active_preset_name,
            k,
            dark,
        ));

    if !publication_presets.is_empty() {
        preset_section = preset_section
            .child(el().h(2.0))
            .child(section_heading("VINTAGE", k))
            .child(preset_chip_grid(
                &publication_presets,
                active_preset_name,
                k,
                dark,
            ));
    }

    scroll_col = scroll_col
        .child(preset_section)
        .child(Divider::horizontal().build(k));

    // Section 2: Active Process Sliders (or Recipe summary + Seed for custom recipe runs)
    if let Some(recipe) = &session.active_recipe {
        let step_count = recipe.steps.len() + session.extra_appended_steps.len();
        let step_label = if step_count == 1 { "step" } else { "steps" };
        let mut recipe_section = col()
            .w_full()
            .gap(6.0)
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(section_heading("RECIPE", k))
                    .child(spacer())
                    .child(
                        text(format!("{step_count} {step_label}"))
                            .font(k.ty.mono)
                            .color(k.c.text_faint),
                    ),
            );
        if let Some(seed_spec) = core_sliders().first() {
            recipe_section =
                recipe_section.child(slider_row(seed_spec, session.get(seed_spec.id), k));
        }
        scroll_col = scroll_col
            .child(recipe_section)
            .child(Divider::horizontal().build(k));
    } else {
        let proc_specs = process_sliders(kind);
        if !proc_specs.is_empty() {
            let mut proc_section = col()
                .w_full()
                .gap(6.0)
                .child(section_heading(&kind.label().to_uppercase(), k));
            for spec in proc_specs {
                proc_section = proc_section.child(slider_row(spec, session.get(spec.id), k));
            }
            scroll_col = scroll_col
                .child(proc_section)
                .child(Divider::horizontal().build(k));
        }
    }

    // Section 3: Composable Stack Passes
    scroll_col = scroll_col.child(stack_passes_section(session, k, dark));

    // Section 4: Paper & Scan (Core Sliders for preset runs)
    if !session.is_recipe() {
        let mut core_section = col()
            .w_full()
            .gap(6.0)
            .child(section_heading("PAPER & SCAN", k));
        for spec in core_sliders() {
            core_section = core_section.child(slider_row(spec, session.get(spec.id), k));
        }
        scroll_col = scroll_col
            .child(Divider::horizontal().build(k))
            .child(core_section);
    }

    scroll_col.child(el().h(4.0)).scroll_bar(k)
}

fn stack_passes_section(session: &ParamSession, k: &Kit, dark: bool) -> El {
    let active_fill = if dark {
        oklch(0.50, 0.17, 256.0)
    } else {
        k.c.bg_accent
    };

    let enabled_count = session.stack_passes.enabled_count();
    let mut heading_row = row()
        .w_full()
        .center_y()
        .child(section_heading("STACK PASSES", k))
        .child(spacer());
    if enabled_count > 0 {
        let clear_btn = k.interactive(
            row()
                .key("stack-passes-clear")
                .h(18.0)
                .px(6.0)
                .center()
                .radius(k.radius.sm)
                .cursor(Cursor::Pointer)
                .child(
                    text("Clear")
                        .font(k.ty.small_medium)
                        .color(k.c.text_muted),
                )
                .on_press(|s: &mut StudioState| s.reset_stack_passes()),
        );
        heading_row = heading_row
            .gap(6.0)
            .child(
                text(format!("{enabled_count} active"))
                    .font(k.ty.mono)
                    .color(k.c.text_muted),
            )
            .child(clear_btn);
    }

    let mut chip_grid = row().w_full().flex_wrap().gap(4.0);
    for pass in StackPassId::ALL {
        let active = session.stack_passes.is_enabled(pass);
        let chip = row()
            .key(format!("stack-chip-{}", pass.key()))
            .h(22.0)
            .px(7.0)
            .center()
            .radius(k.radius.sm)
            .cursor(Cursor::Pointer)
            .child(
                text(pass.chip_label())
                    .font(if active { k.ty.small_medium } else { k.ty.small })
                    .color(if active { k.c.white } else { k.c.text_base }),
            )
            .on_press(move |s: &mut StudioState| s.toggle_stack_pass(pass));

        let styled = if active {
            chip.fill(active_fill)
        } else {
            k.interactive(chip.fill(k.c.layer_02).border(0.5, k.c.border_base))
        };
        chip_grid = chip_grid.child(styled);
    }

    let mut section = col().w_full().gap(6.0).child(heading_row).child(chip_grid);
    for pass in StackPassId::ALL {
        if session.stack_passes.is_enabled(pass) {
            let spec = pass.slider_spec();
            section = section.child(slider_row(spec, session.get(spec.id), k));
        }
    }
    section
}

fn section_heading(label: &str, k: &Kit) -> El {
    text(label)
        .font(k.ty.small_medium.tracking(0.6))
        .color(k.c.text_muted)
}

fn preset_chip_grid(presets: &[&PresetOption], active_name: &str, k: &Kit, dark: bool) -> El {
    let active_fill = if dark {
        oklch(0.50, 0.17, 256.0)
    } else {
        k.c.bg_accent
    };
    let mut grid = row().w_full().flex_wrap().gap(4.0);
    for preset in presets {
        let active = preset.name == active_name;
        let name = preset.name.clone();
        let chip = row()
            .key(format!("preset-chip-{}", preset.name))
            .h(22.0)
            .px(7.0)
            .center()
            .radius(k.radius.sm)
            .cursor(Cursor::Pointer)
            .child(
                text(&preset.short_label)
                    .font(if active { k.ty.small_medium } else { k.ty.small })
                    .color(if active { k.c.white } else { k.c.text_base }),
            )
            .on_press(move |s: &mut StudioState| s.select_preset(&name, false));

        let styled = if active {
            chip.fill(active_fill)
        } else {
            k.interactive(chip.fill(k.c.layer_02).border(0.5, k.c.border_base))
        };
        grid = grid.child(styled);
    }
    grid
}

fn slider_row(spec: &SliderSpec, value: f32, k: &Kit) -> El {
    let formatted = spec.format_value(value);
    let slider_id = spec.id;

    let label_row = row()
        .w_full()
        .center_y()
        .gap(8.0)
        .child(
            text(spec.label)
                .font(k.ty.small_medium)
                .color(k.c.text_base)
                .truncate(),
        )
        .child(spacer())
        .child(
            text(formatted.clone())
                .font(k.ty.mono)
                .color(k.c.text_muted)
                .shrink_by(0.0),
        );

    let slider = Slider::new(format!("slider-{}", spec.key), value)
        .range(spec.min..=spec.max)
        .step(spec.step)
        .label(spec.label)
        .hide_label()
        .value_text(formatted)
        .control_size(ControlSize::Small)
        .fill()
        .on_change(move |s: &mut StudioState, v, _done| s.set_slider(slider_id, v))
        .build(k);

    col()
        .key(format!("param-{}", spec.key))
        .w_full()
        .gap(2.0)
        .child(label_row)
        .child(slider)
}
