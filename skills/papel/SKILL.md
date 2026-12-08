---
name: papel
description: >-
  Physical print simulation CLI for posters, ads, bills, labels, zines, and
  editorial layouts. Use when preparing artwork and rendering vintage paper
  stock, spot-ink separations, halftones, Risograph drums, letterpress deboss,
  photocopy passes, or thermal dithering with `papel`.
---

# papel

Physical print simulator CLI (`papel`, or `./rust/target/release/papel` inside this repo).

## Source Rule

Check the live CLI before guessing preset names, primitive stages, or flags:

```sh
papel presets list --json               # all available presets & categories
papel presets export-recipe <name>      # exact YAML steps behind any preset
papel primitives --json                 # all composable stages, params & defaults
papel render --help                     # exact CLI flags
```

Build and fetch fonts once if missing:

```sh
cargo build --release --manifest-path rust/Cargo.toml
papel fonts check || papel fonts fetch
```

## Branch Chooser

Read only the reference doc that matches the task:

- Custom multi-stage YAML recipes, per-plate `screen`/`transfer`, `flatten` chains, or `--set` aliases: read [references/recipes.md](references/recipes.md).
- YAML ad specs (`--spec`), `papel sweep`, or `papel score`: read [references/specs.md](references/specs.md).
- Interactive gallery and live sliders (`papel-studio`): run `cargo +1.99.1 run --release --manifest-path studio/Cargo.toml`.

## How `papel` Works

- **`#ffffff` is bare paper:** Paper tone, fibres, grain, aging, and show-through come from the press simulation.
- **Spot-plate press (`--inks`):** Unmixes flat RGB artwork via exact pseudoinverse into 1–5 ink plates (`K` plus up to 4 spots). `K` runs through the fitted solid/type ink model (fine solid mottle, pinholes, ink swell); other ink letters print as spot plates on the selected calibrated stock.
- **Presets are compiled recipes:** Every preset expands to composable primitive stages (`papel presets export-recipe <name>`), so you can inspect or remix any baseline via `--recipe -`.
- **Managed runs store:** Omitting `-o` writes each render into a unique timestamped bundle in `~/.local/share/papel/runs` (override with `--runs-dir` or `$PAPEL_RUNS_DIR`).

## Artwork Workflows

Choose the artwork pipeline that fits the piece (or confirm with the user):

- **HTML / SVG:** Author flat-color layouts (1–4 exact RGB inks on `#ffffff`) at full print resolution (e.g. `1800x2550` at 300 DPI) and screenshot to PNG.
- **Image model:** Generate pictorial illustrations on pure `#ffffff` in 1–3 flat colors for clean plate separation.
- **Hybrid (image model + HTML/SVG):** Generate the illustration on `#ffffff`, snap near-white background pixels (`RGB > 245`) to `#ffffff`, sample its dominant ink hexes, composite it into a 300-DPI HTML/CSS layout with typography and logos, and print the combined PNG through `papel`.

Collect period references in `refs/` (recording layout, stock, ink count, and screening in `refs/notes.md`) before designing.

## Quick Selection Guide

- **Standard vintage poster, ad, bill, or label (1–5 flat inks):** `--preset literary-weekly-1960-bw --artwork poster.png --inks '{"K":"#000000","R":"#c83228"}' --paper '#e8dcbd' --kd 1.6 --seed 7`
- **Heavier groundwood pulp stock:** `--preset science-mechanics-1960-backpage` with `--inks` / `--paper` / `--kd`
- **Thin catalogue stock with show-through:** `--preset mail-order-catalog-1963` with `--inks` / `--paper` / `--kd`
- **Coarse newsprint:** `--preset newspaper-1961` with `--inks` / `--paper` / `--kd`
- **Multi-drum Risograph soy ink:** `--preset riso-pink-blue` or `riso-3c-zine` (export and edit drum colors to match your inks)
- **4-color offset magazine or Ben-Day comic:** `--preset cmyk-offset-vintage` or `cmyk-comic-1964`
- **Deep platen deboss & woodgrain:** `--preset letterpress-broadside`
- **Multi-generation photocopy:** `--preset xerox-zine-1982`
- **203 DPI Atkinson-dithered thermal receipt:** `--preset thermal-receipt`
- **Custom per-plate screens or multi-pass chains:** `papel presets export-recipe <base>` → edit YAML → pipe to `papel render --recipe -`

## Spot-Plate Flags & Runs Store

```sh
papel render --preset literary-weekly-1960-bw \
  --artwork poster.png \
  --inks '{"K":"#000000","R":"#c83228"}' \
  --paper '#e8dcbd' --kd 1.6 --seed 7 --json -
```

- **`--inks`**: JSON hex map (`'{"K":"#000000","R":"#c83228"}'`), shorthand (`K=#000000,R=#c83228`), or JSON RGB arrays (`'{"K":[0,0,0],"R":[200,50,40]}'`).
- **`--paper`**: Paper stock tint (`#hex`).
- **`--kd`**: Black ink density (`1.0` fine type & rules, `1.2–1.6` mixed type & solids, `1.6–1.8` heavy display, `2.0–2.4` large black fills).
- **`--seed`**: Deterministic seed for fibres, grain, pinholes, and registration.

```sh
papel runs latest --session s1 --json
papel runs list --session s1 --limit 20 --json
papel runs show <run-id-prefix> --json
papel runs clean --keep 30
```

## Verify

1. **Check `ink_coverage`** in `--json -` output to confirm every declared ink plate printed with expected area.
2. **Inspect at thumbnail size (~300px)** to verify silhouette, scale contrast, and reading hierarchy.
3. **Inspect a 1:1 native crop** to verify ink mottle, pinholes, registration, screening, and edge softness.
