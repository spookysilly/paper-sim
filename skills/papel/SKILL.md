---
name: papel
description: >-
  Render physical print simulations with the `papel` CLI—defaulting to the
  fitted 1960s spot-plate press (`--inks`, `--paper`, `--kd`) for vintage
  ink-on-paper, plus specialty process presets and composable primitives (paper
  stock, halftones, dithering, Risograph drums, letterpress deboss, photocopy
  generations, scanner optics). Use whenever designing or rendering printed
  posters, ads, bills, labels, zines, sleeves, or physical print treatments.
---

# papel

Run `papel` from PATH (or `./rust/target/release/papel` inside the repo). Build once if missing:

```sh
cargo build --release --manifest-path rust/Cargo.toml
papel fonts check || papel fonts fetch
```

## Non-Negotiable Craft Rules

1. **Real period references on disk (`refs/`) first.** Model composition, proportions, lettering, and palette on a specific real piece; note layout, stock, ink count, and screening in `refs/notes.md`. Never invent complex objects, maps, or illustrations from memory.
2. **Flat 1–4 exact spot inks on `#fff` bare paper.** Design crisp, high-contrast flat RGB plates with no CSS gradients, drop shadows, CSS noise, or fake paper tints. Let `papel` supply paper stock, ink texture, bleed, and scan optics.
3. **Use the 4-knob Fitted Spot-Plate Press by default.** Never hand-write 60-line primitive recipes to replicate normal vintage ink-on-paper. Check the `ink_coverage` JSON field (and stderr warnings) so no plate silently drops.
4. **Visual QA at both thumbnail (~300px) and 1:1 crop before handoff.** Verify silhouette and hierarchy at small size, and inspect ink grain, pinholes, registration, and edge softness at 1:1.

## Default Fast Path: Fitted 1960s Spot-Plate Press

For vintage posters, ads, bills, labels, and Swiss/Constructivist/mid-century graphics, render directly through the 4-knob fitted press:

```sh
papel render --preset literary-weekly-1960-bw \
  --artwork poster.png \
  --inks '{"K":"#000000","R":"#c83228"}' \
  --paper '#e8dcbd' --kd 1.6 --seed 7
```

- **`--inks`** accepts JSON hex maps, shorthand (`--inks K=#000000,R=#c83228`), or JSON RGB arrays (`'{"K":[0,0,0],"R":[200,50,40]}'`). Supports **1–5 inks** (`K` + up to 4 spot inks), unmixes via exact pseudoinverse, routes `K` through fitted solid/type ink physics and spot inks to press plates, and warns to stderr if any ink has `< 0.05%` coverage.
- **`--paper`** overrides the stock tint (`#hex`) while keeping calibrated paper fibres, grain, show-through, and scan optics.
- **`--kd`** (black density multiplier) matches K laydown to the artwork's black mass:
  - `1.0` — fine type & rules
  - `1.2–1.6` — mixed type & solids
  - `1.6–1.8` — heavy display
  - `2.0–2.4` — huge black masses
- **`--seed N`** locks fibres, grain, pinholes, and registration for byte-identical reruns.

### Fitted Publication Presets

| Preset | Stock & Ink Character |
|---|---|
| `literary-weekly-1960-bw` | **Default** — smooth uncoated 1960s magazine stock, crisp type + fine solid mottle & pinholes |
| `science-mechanics-1960-backpage` | Heavier pulp magazine stock, coarser ink |
| `mail-order-catalog-1963` | Thin catalog stock, high show-through |
| `newspaper-1961` | Rough newsprint, heavier bleed & grain |

## Specialty Process Presets & Optional Primitive Remix

Only reach for specialty process presets (`riso-pink-blue`, `riso-3c-zine`, `cmyk-offset-vintage`, `cmyk-comic-1964`, `letterpress-broadside`, `xerox-zine-1982`, `thermal-receipt`) or `papel presets export-recipe <preset>` → `--recipe -` when the piece specifically calls for Risograph grain, Ben-Day halftones, photocopy crush, letterpress deboss, thermal dither, or multi-pass `flatten` stacks.

Never ship an uncustomized specialty preset whose baked-in ink colors fight the artwork, and never hand-write 60-line primitive recipes for normal vintage ink-on-paper.

```sh
papel presets list --json
papel presets export-recipe <name> > base.yaml
papel primitives --json
```

## Optional: Hybrid Raster / Generated Illustrations

Pure HTML/SVG vector vs. incorporating generated illustrations or photos is always the user's choice—**do not switch to image generation unasked.** If the user asks for a hybrid workflow (e.g., an illustrated car, portrait, or scene paired with crisp poster typography):

1. **Generate only the artwork:** prompt for a pure `#ffffff` background, 1–3 flat spot inks with hard edges, **no text or logos**, and **no fake paper texture or aging**.
2. **Clean & color-match before compositing:** snap near-white background halos (`RGB > 245`) to exact `#ffffff` (avoids a faint rectangular box on paper) and sample the illustration's exact dominant ink hexes so your HTML typography and `--inks` match seamlessly.
3. **Unify on press:** composite the illustration with 300-DPI HTML/CSS type and brand logos on `#ffffff`, then run the full sheet through `papel render` (`--preset literary-weekly-1960-bw --inks ...` for spot-plate prints, or `cmyk-comic-1964` / `cmyk-offset-vintage` for halftoned illustrations).

## Managed Runs Store

Omit `-o` so `papel` allocates a collision-free bundle in `~/.local/share/papel/runs` (override with `--runs-dir` or `$PAPEL_RUNS_DIR`), and read back exact paths instead of overwriting `out.jpg`:

```sh
papel runs latest --session s1 --json
papel runs list --session s1 --limit 20 --json
papel runs show <run-id-prefix> --json
papel runs clean --keep 30
```

Pass `--json -` on `render` or `sweep` to stream result JSON (including `ink_coverage` when `--inks` is used) to stdout. Same inputs + `--seed N` are byte-identical.

## On-Demand References

- Specialty multi-stage recipes, per-plate `screen`/`transfer` filters, `flatten` chains, and `--set` aliases → [references/recipes.md](references/recipes.md)
- YAML ad specs (`--spec`), calibrated 1960s publications, `papel sweep`, and `papel score` → [references/specs.md](references/specs.md)
- Interactive gallery & live slider UI → `cargo +1.99.1 run --release --manifest-path studio/Cargo.toml` (`--screenshot out.png` for headless capture)
