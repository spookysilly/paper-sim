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

```sh
cargo build --release --manifest-path rust/Cargo.toml   # build once if missing
papel fonts check || papel fonts fetch                   # fetch bundled fonts
```

## Workflows

Choose the artwork workflow that fits the project (or confirm with the user):

- **HTML / SVG:** Author flat-color layouts (1–4 exact RGB colors on `#ffffff` bare paper) at full print resolution (e.g. `1800x2550` at 300 DPI) and screenshot to PNG.
- **Image model:** Generate pictorial illustrations on a pure `#ffffff` background in 1–3 flat colors so plates separate cleanly on press.
- **Hybrid (image model + HTML/SVG):** Generate the illustration on `#ffffff`, snap near-white background pixels (`RGB > 245`) to `#ffffff`, sample its dominant ink hexes, composite it into a 300-DPI HTML/CSS layout with crisp typography and logos, and print the combined PNG through `papel`.

Gather period references in `refs/` (recording layout, stock, ink count, and screening in `refs/notes.md`), then inspect finished renders at both thumbnail size (~300px) and 1:1 crop.

## Printing Artwork

### Spot-Plate Press (Default)

Render clean flat-color artwork through a calibrated 1960s publication press using four flags:

```sh
papel render --preset literary-weekly-1960-bw \
  --artwork poster.png \
  --inks '{"K":"#000000","R":"#c83228"}' \
  --paper '#e8dcbd' --kd 1.6 --seed 7 --json -
```

- **`--inks`**: 1–5 inks (`K` plus up to 4 spot inks) as JSON hexes (`'{"K":"#000000","R":"#c83228"}'`), shorthand (`K=#000000,R=#c83228`), or RGB arrays (`'{"K":[0,0,0],"R":[200,50,40]}'`). Unmixes plates automatically and reports per-plate `ink_coverage` in JSON output.
- **`--paper`**: Paper stock tint (`#hex`).
- **`--kd`**: Black ink density (`1.0` fine type & rules, `1.2–1.6` mixed type & solids, `1.6–1.8` heavy display, `2.0–2.4` large black fills).
- **`--seed`**: Deterministic seed for fibres, grain, pinholes, and registration.

### Fitted Publication Presets

| Preset | Stock & Character |
|---|---|
| `literary-weekly-1960-bw` | Smooth uncoated 1960s stock, crisp type, fine solid mottle & pinholes |
| `science-mechanics-1960-backpage` | Heavier groundwood pulp stock, coarser ink |
| `mail-order-catalog-1963` | Thin catalogue stock, pronounced show-through |
| `newspaper-1961` | Rough newsprint, heavier ink bleed & grain |

### Process Presets & Composable Primitives

Use specialty process presets directly, or export a preset to YAML and customize its ink colors, screening, transfers, and sheet effects via stdin (`--recipe -`):

| Preset | Process |
|---|---|
| `riso-pink-blue`, `riso-3c-zine` | Multi-drum Risograph soy ink & grain |
| `cmyk-offset-vintage`, `cmyk-comic-1964` | 4-color offset / Ben-Day CMYK halftones |
| `letterpress-broadside` | Deep platen deboss, woodgrain & squash halo |
| `xerox-zine-1982` | Multi-generation photocopy toner crush |
| `thermal-receipt` | 203 DPI Atkinson-dithered thermal receipt |

```sh
papel presets list --json               # list all presets
papel presets export-recipe <name>      # export a preset to editable YAML
papel primitives --json                 # inspect all composable pipeline stages & params
```

## Runs Store

Omit `-o` to store each render in a unique bundle under `~/.local/share/papel/runs` (override with `--runs-dir` or `$PAPEL_RUNS_DIR`):

```sh
papel runs latest --session s1 --json
papel runs list --session s1 --limit 20 --json
papel runs show <run-id-prefix> --json
papel runs clean --keep 30
```

## References

- Composable multi-stage recipes, `flatten` chains, and `--set` aliases → [references/recipes.md](references/recipes.md)
- YAML ad specs (`--spec`), `papel sweep`, and `papel score` → [references/specs.md](references/specs.md)
- Interactive gallery & live controls (`papel-studio`) → `cargo +1.99.1 run --release --manifest-path studio/Cargo.toml`
