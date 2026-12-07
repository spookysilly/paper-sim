---
name: papel
description: >-
  Compose physical print simulations (paper stock, custom ink separations,
  halftones, dithering, Risograph drums, opaque silkscreen, letterpress deboss,
  photocopy generations, scanner optics) with the `papel` CLI. Use whenever
  designing or rendering printed posters, ads, zines, sleeves, or physical
  print treatments.
---

# papel

Run `papel` from PATH (or `./rust/target/release/papel` inside the repo). Build once if missing:

```sh
cargo build --release --manifest-path rust/Cargo.toml
papel fonts check || papel fonts fetch
```

## Non-Negotiable Craft Rules

1. **References on disk first.** Before designing a poster, ad, or campaign, collect real period/print references into `refs/` with a short `refs/notes.md` noting layout, typography, paper stock, ink count, and screening. Never draw complex objects, illustrations, or maps from memory—cite specific files from `refs/` for every piece.
2. **Compose from primitives, don't reach for canned filters.** Treat `papel` like a real print shop, not a preset dropdown. Decide the physical process that fits *this* piece—paper stock, exact ink pigments, per-plate screening, transfer imperfections, deposit mode, and secondary passes—and compose a custom pipeline YAML via `papel primitives --json` → `papel render --recipe -`.
3. **Design print-native; never fake paper in CSS.** Create clean, high-contrast artwork (1–4 flat ink plates, crisp type, or halftoned photography) and run **every** piece through `papel render`. Never ship raw HTML/CSS screenshots with synthetic CSS noise or paper tints.
4. **Visual QA before handoff.** Inspect both thumbnails (does the silhouette read at small size?) and 1:1 crops (dots, edges, registration, deboss) before showing results. Verify real-world geometry (maps, racetracks, products) against real data. Cut weak pieces instead of padding a gallery.

## Primitives-First Loop (Discover → Compose → Render → Inspect)

Query the live primitive catalog instead of guessing parameter names:

```sh
papel primitives --json          # all composable stages, params, types & ranges
papel <subcommand> --help        # exact flags
```

Compose a physical pipeline across these stages:

`substrate` → `separate` (`cmyk` | `spot_drums` | `posterize` | `luminance`) → `screen` (`am_halftone` | `stochastic_grain` | `dither` | `threshold_crush` | `flat`) → `transfer` (`misregister` | `ink_bleed` | `squash_halo` | `mesh_tooth` | `woodgrain`) → `deposit` (`translucent` | `opaque` | `deboss_relief`) → `sheet_fx` (`roller_marks` | `spirit_fade` | `thermal_head` | `xerox_copy` | `deboss_sheet` | `dye_bleed` | `scan`) → optional `flatten` (re-print the already-printed sheet in another pass).

Pipe your custom recipe directly via stdin (`--recipe -`). Omit `-o` so `papel` allocates a collision-free bundle in the managed runs store (`~/.local/share/papel/runs`, override with `--runs-dir` or `$PAPEL_RUNS_DIR`):

```sh
cat <<'EOF' | papel render --recipe - --artwork art.png --session s1 --tag v1
name: custom-2c-press
dpi: 300
seed: 7
steps:
  - substrate: { color: [0.95, 0.92, 0.85], fibres: 0.35, grain: 0.03 }
  - separate:
      mode: spot_drums
      drums:
        - { name: ink_a, color: [0.85, 0.16, 0.14], density: 1.05 }
        - { name: ink_b, color: [0.08, 0.22, 0.42], density: 1.05 }
  - screen: { plates: [ink_a], method: am_halftone, lpi: 55, dot_shape: round, angle: 15 }
  - screen: { plates: [ink_b], method: stochastic_grain, grain: 0.30, lpi: 75 }
  - transfer: { misregister: { offsets_um: { ink_a: [110, -70], ink_b: [-80, 60] } } }
  - deposit: { mode: translucent, overprint_multiply: 0.95 }
  - sheet_fx: { scan: { blur_um: 10, noise: 0.004 } }
EOF
```

Read back exact output paths and metadata from the managed runs store (never overwrite `out.jpg`):

```sh
papel runs latest --session s1 --json
papel runs list --session s1 --limit 20 --json
papel runs show <run-id-prefix> --json
papel runs clean --keep 30
```

Pass `--json -` on `render` or `sweep` to stream result JSON to stdout. Same inputs + `--seed N` are byte-identical.

## Using Presets as Reference Baselines

Presets are starting examples to inspect and remix—not a fixed menu:

```sh
papel presets list --json
papel presets export-recipe <name>          # inspect how a classic look is built, then modify
papel render --preset <name> --artwork art.png --append '{"xerox_copy":{"generations":2}}'
```

## On-Demand References

- Custom multi-stage recipes, `flatten` chains, and `--set` aliases → [references/recipes.md](references/recipes.md)
- YAML ad specs (`--spec`), calibrated 1960s publications, `papel sweep`, and `papel score` → [references/specs.md](references/specs.md)
- Interactive gallery & live slider UI → `cargo +1.99.1 run --release --manifest-path studio/Cargo.toml` (`--screenshot out.png` for headless capture)
