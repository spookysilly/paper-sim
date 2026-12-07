---
name: papel
description: "Pure-Rust physical print simulator, native typesetter, realism scorer, composable primitives CLI (`papel`), and native Rune studio (`papel-studio`). Use when artwork or ad copy must look physically printed—via 9 print processes (CMYK comic/offset, 2/3-drum Risograph, 1982 Xerox zine, deep-deboss letterpress, silkscreen, spirit-duplicator Ditto, thermal receipt), 5 calibrated 1960s publication presets, or custom composable multi-pass recipes (`primitives --json` -> `--recipe -` / `--append`)."
---

# papel (Agent Operating Manual)

`papel` is a 100% pure-Rust CLI (`rust/target/release/papel`) with a native desktop studio (`papel-studio` / `studio/target/release/papel-studio`). Same inputs + `--seed` produce byte-identical outputs.

## Build & Font Bootstrap

Run from the repository root:

```sh
cargo build --release --manifest-path rust/Cargo.toml
./rust/target/release/papel fonts check || ./rust/target/release/papel fonts fetch
```

- Fonts are verified by SHA-256 and cached in `$PAPEL_CACHE/fonts` (default `~/.cache/papel/fonts`).
- Export fonts + licenses (`data/licenses/`) for external design tools: `./rust/target/release/papel fonts export <DIR>`.
- List or verify pinned fonts (`data/font-pins.json`, machine-readable): `./rust/target/release/papel fonts list --json`, `./rust/target/release/papel fonts check --json`, `./rust/target/release/papel fonts fetch [--force] [--json]`.
- Optional environment overrides: `$PAPEL_RUNS_DIR`, `$PAPEL_SESSION`, `$PAPEL_CACHE`, `$PAPEL_PRESETS`, `$PAPEL_DATA`.

---

## Core Code-Mode Workflow (Composable Primitives)

Use this tight loop when building custom or hybrid print treatments:

### 1. Discover primitives and presets (machine-readable)

```sh
./rust/target/release/papel primitives --json
./rust/target/release/papel presets list --json
./rust/target/release/papel presets show riso-pink-blue --json
```

Stages in execution order: `substrate` → `separate` (`cmyk` | `spot_drums` | `posterize` | `luminance`) → `screen` (`am_halftone` | `stochastic_grain` | `dither` | `threshold_crush` | `flat`) → `transfer` (`misregister` | `ink_bleed` | `squash_halo` | `mesh_tooth` | `woodgrain`) → `deposit` (`translucent` | `opaque` | `deboss_relief`) → `sheet_fx` (`roller_marks` | `spirit_fade` | `thermal_head` | `xerox_copy` | `deboss_sheet` | `dye_bleed` | `scan`) → optional `flatten` to re-run downstream passes on the rendered sheet.

### 2. Render from a preset, recipe file, or stdin (`--recipe -`)

Omit `-o` to auto-allocate a collision-free run bundle in the managed runs store (`$PAPEL_RUNS_DIR` or `~/.local/share/papel/runs`, fallback `./.papel/runs`), grouped by `--session` and `--tag`:

```sh
# Fast iteration from a preset + extra physical passes via --append
./rust/target/release/papel render \
  --preset riso-pink-blue \
  --artwork poster.png \
  --append '{"xerox_copy":{"generations":2,"color_ghost":0.20}}' \
  --session zine-exp --tag r1

# Export any preset into a composable recipe, customize, or pipe via stdin (`--recipe -`)
./rust/target/release/papel presets export-recipe cmyk-comic-1964 --json

cat <<'EOF' | ./rust/target/release/papel render --recipe - --artwork poster.png --session zine-exp --tag custom-chain
name: custom-riso-deboss
dpi: 300
seed: 7
steps:
  - substrate: { color: [0.96, 0.935, 0.875], fibres: 0.35, grain: 0.03 }
  - separate:
      mode: spot_drums
      drums:
        - { name: pink, color: [0.98, 0.24, 0.52], density: 1.05 }
        - { name: teal, color: [0.00, 0.50, 0.54], density: 1.05 }
  - screen: { method: stochastic_grain, grain: 0.34, lpi: 78 }
  - transfer: { misregister: { offsets_um: { pink: [140, -90], teal: [-100, 85] } } }
  - deposit: { mode: translucent, overprint_multiply: 0.96, ink_grain: 0.20 }
  - sheet_fx: { deboss_sheet: { depth: 0.80, light_angle_deg: 135, width_um: 165 } }
  - sheet_fx: { scan: { blur_um: 10, noise: 0.004 } }
EOF
```

Built-in hybrid recipes in `presets/recipes/`:
- `riso-then-xerox.yaml`
- `cmyk-letterpress-deboss.yaml`
- `mixed-screen-riso.yaml`
- `silkscreen-thermal-kraft.yaml`
- `ditto-zine-xerox.yaml`

### 3. Read back structured run metadata & image paths

```sh
./rust/target/release/papel runs latest --session zine-exp --json
./rust/target/release/papel runs list --session zine-exp --limit 10 --json
./rust/target/release/papel runs show <RUN_ID_OR_PREFIX> --json
./rust/target/release/papel runs path --json
./rust/target/release/papel runs clean --keep 25 --dry-run --json
```

Use `--json -` on `render` or `sweep` to stream the full result JSON directly to stdout, or pass `-o out.jpg` to write an explicit output image plus `out.json` sidecar.

---

## Presets Quick Reference

**9 Physical Print Processes (`presets/processes/`):**
- `cmyk-comic-1964` (`comic-1964`, `ben-day`, `pulp-comic`) — 52 LPI Ben-Day CMYK newsprint comic
- `cmyk-offset-vintage` (`offset-vintage`, `cmyk-magazine`, `offset-1960s`) — 95 LPI 1960s offset magazine
- `riso-pink-blue` (`riso-2c`, `risograph-pink-blue`, `riso`) — 2-drum Fluorescent Pink + Federal Blue Risograph
- `riso-3c-zine` (`riso-3c`, `risograph-3c`, `riso-zine`) — 3-drum Teal + Sunflower + Orange zine
- `xerox-zine-1982` (`xerox`, `photocopy`, `punk-zine`) — 3rd-gen 1982 photocopy zine
- `letterpress-broadside` (`letterpress`, `woodblock`, `broadside`) — deep-deboss letterpress & woodgrain
- `screenprint-poster` (`screenprint`, `silkscreen`, `serigraph`) — 3-layer opaque silkscreen on kraft
- `mimeograph-ditto-1968` (`mimeograph`, `ditto`, `spirit-duplicator`) — aniline violet spirit duplicator
- `thermal-receipt` (`thermal`, `receipt`, `atkinson`) — 203 DPI Atkinson-dithered thermal receipt

**5 Calibrated Vintage Publication Presets (`presets/`):**
- `literary-weekly-1960-bw` — 8.25×11 in, 3-col B&W literary weekly (fitted to 1960–64 *Florida Wildlife*)
- `science-mechanics-1960-backpage` — 8.25×10.75 in, dense mail-order back page (fitted to Apr 1960 *Science and Mechanics*)
- `newspaper-1961` — 15×22.75 in, 8-col broadsheet (fitted to 1961 Chronicling America)
- `mail-order-catalog-1963` — 8.5×11 in, 3×3 catalog grid (fitted to 1964 *W. Bell & Co.*)
- `general-weekly-1962-4c` — 10.5×13.5 in, 4-color weekly *(experimental: reference scans diverge; check `presets show`)*

---

## Rendering, Sweeping & Scoring Commands

### Render (`--spec` or `--artwork`)

```sh
# Fast preview while iterating layout or composition
./rust/target/release/papel render \
  --preset literary-weekly-1960-bw \
  --spec examples/specs/one-thing.yaml \
  --preview --max-px 900 --no-realism --seed 1 -o preview.jpg

# Full-resolution page render with realism scoring
./rust/target/release/papel render \
  --preset literary-weekly-1960-bw \
  --spec examples/specs/one-thing.yaml \
  --seed 1 --set halftone.lpi=85 --set paper.age=0.08 -o page.jpg

# Isolated ad block only (skip surrounding filler page)
./rust/target/release/papel render \
  --preset science-mechanics-1960-backpage \
  --spec examples/specs/lost-cat.yaml \
  --block --seed 4 -o block.jpg
```

Key flags: `--preset NAME` | `--recipe PATH|-`, `--append STEP`, `--spec YAML` | `--artwork PNG`, `--page` (default) | `--block`, `--slot SLOT` (`full`, `half`, `vertical-half`, `two-thirds`, `column`, `third`, `quarter`, `small-space`, `cell`), `--preview`, `--max-px N`, `--seed N`, `--dpi F`, `--set KEY=VAL` (repeatable), `--no-realism` (`--no-score`), `--quality 1..100`, `-o OUT.jpg`, `--json PATH|-`, `--runs-dir DIR`, `--session ID`, `--tag LABEL`.

Common `--set` aliases: `halftone.lpi` (`lpi`), `halftone.angle`, `halftone.dot_shape`, `halftone.screening`, `dot_gain`, `ink.density`, `ink.spread`, `ink.black`, `type.ink_bleed`, `type.roughness`, `paper.tint`, `paper.age`, `show_through`, `misregistration`, `scan.blur`, `scan.jpeg`, `scan.skew`, `seed`, `dpi`.

### Parameter Sweep (Multithreaded Contact Sheet)

```sh
./rust/target/release/papel sweep \
  --preset science-mechanics-1960-backpage \
  --spec examples/specs/lost-cat.yaml \
  --param halftone.lpi=65:120:4 \
  --param dot_gain=0.05:0.30:3 \
  --seed 4 -o sheet.jpg
```

- `--param` supports `path=start:stop:count`, `path=v1,v2,v3`, or `path=*` (1 or 2 axes).
- Add `--full` to render and score every cell at full resolution (needed when sweeping halftone LPI or fine type edges).
- Without `-o`, the contact sheet and per-cell artifacts are stored in a managed run bundle.

### Standalone Realism Scoring

```sh
./rust/target/release/papel score \
  --image page.jpg \
  --preset literary-weekly-1960-bw \
  --json
```

**Reading realism scores:** scores compare print statistics (paper tone/grain/spectrum, ink black, edge width/spread, halftone screen, photo tone, lighting) against that single preset's reference publication. Always compare against the preset's reference range rather than across presets, and inspect 100% crops visually—statistical realism does not judge typography taste or composition.

### Ad Spec Schema (Minimal Reference)

```yaml
id: lost-cat
archetype: small-space   # think-small | long-copy | small-space | catalog | coupon | manual | headline-only
headline: "Lost: Grey Tabby Cat"
body:
  - "First paragraph of copy."
  - "Second paragraph of copy."
signoff: "Mrs. E. Hollis, 14 Orchard Lane"
mark: "THE MAKER"
slot: small-space        # optional slot override
image: { file: lamp.png, treatment: cutout, scale: 1.0 }
```

---

## `papel-studio` (Interactive & Headless Verification)

Launch the native Rune studio against the managed runs store:

```sh
cargo +1.99.1 run --release --manifest-path studio/Cargo.toml
```

Capture a headless HiDPI PNG screenshot of Studio (useful for visual verification without opening a window):

```sh
cargo +1.99.1 run --release --manifest-path studio/Cargo.toml -- \
  --runs-dir "$(./rust/target/release/papel runs path)" \
  --preset riso-pink-blue \
  --stack xerox:2 \
  --stack deboss:0.85 \
  --loupe \
  --theme dark \
  --width 1360 --height 860 --scale 2.0 \
  --screenshot studio-check.png
```

Useful Studio flags: `--runs-dir DIR`, `--run ID_OR_PREFIX`, `--preset NAME`, `--stack PASS[:VAL]` (`xerox`, `deboss`, `bleed`, `thermal`, `roller`), `--loupe`, `--screenshot OUT.png`, `--width W`, `--height H`, `--scale S`, `--theme dark|light|system`.
