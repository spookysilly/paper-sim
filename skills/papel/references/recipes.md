# Composable Print Recipes

> **When to use recipes:** Composable YAML recipes are for **specialty processes and multi-pass stacks**—Risograph grain, Ben-Day CMYK halftones, letterpress deboss, Xerox photocopy generations, thermal dithering, or `flatten` chains. For standard vintage ink-on-paper posters, ads, bills, and labels, use the 4-knob fitted spot-plate press instead:
> `papel render --preset literary-weekly-1960-bw --artwork poster.png --inks '{"K":"#000000","R":"#c83228"}' --paper '#e8dcbd' --kd 1.6 --seed 7`

Follow **Bakeoff → Export → Remix**: test 2–3 calibrated process presets on the artwork first, export the winning baseline to YAML, then customize pigments, screening, transfers, and sheet wear. Query `papel primitives --json` for exact parameter names, types, defaults, and ranges.

## Stage Order

`substrate` → `separate` → `screen` → `transfer` → `deposit` → `sheet_fx` → `flatten`

- **Substrate** (`substrate:`): generates linear-RGB paper stock (`color`, `fibres`, `grain`, `mottle`, `yellowing`, `fold`, `creases`, `edge_wear`).
- **Plate-tier stages** (`separate:`, `screen:`, `transfer:`, `deposit:`): operate on named ink plates (`C`, `M`, `Y`, `K`, or custom spot drums). Both `screen:` and `transfer:` accept an optional `plates: [...]` filter so individual inks can use distinct screening or transfer physics.
- **Sheet-tier stages** (`sheet_fx:`): operate on the physical RGB sheet (`roller_marks`, `thermal_head`, `xerox_copy`, `deboss_sheet`, `scan`).
- **Multi-pass presses** (`flatten: {}`): snapshots the printed sheet back into source artwork so downstream stages physically re-print it (e.g., Risograph → `flatten: {}` → 2nd-gen Xerox).

## Bakeoff → Export → Remix

1. **Bakeoff** 2–3 process baselines (`<1s` total) and compare thumbnails + 1:1 crops:

```sh
for p in riso-pink-blue letterpress-broadside cmyk-offset-vintage; do
  papel render --preset "$p" --artwork poster.png --session lab --tag "bakeoff-$p"
done
```

2. **Export** the winning baseline to inspect its canonical `steps:` YAML (never ship an uncustomized preset whose baked-in ink colors fight the artwork):

```sh
papel presets export-recipe riso-pink-blue > base.yaml
papel presets export-recipe letterpress-broadside --json
```

3. **Remix** via stdin (`--recipe -`) using canonical `transfer:` and `sheet_fx:` wrappers, with per-plate `plates: [...]` filtering on both `screen:` and `transfer:`:

```sh
cat <<'EOF' | papel render --recipe - --artwork poster.png --session lab --tag remix
name: hybrid-press-remix
dpi: 300
seed: 7
steps:
  - substrate: { color: [0.96, 0.935, 0.875], fibres: 0.35, grain: 0.03, fold: 0.30, creases: 1 }
  - separate:
      mode: spot_drums
      drums:
        - { name: cobalt, color: [0.08, 0.24, 0.62], density: 1.08 }
        - { name: orange, color: [0.92, 0.34, 0.10], density: 1.05 }
        - { name: black,  color: [0.09, 0.09, 0.10], density: 1.12 }
  - screen: { plates: [cobalt], method: am_halftone, lpi: 52, dot_shape: round, angle: 15 }
  - screen: { plates: [orange], method: stochastic_grain, grain: 0.32, lpi: 75 }
  - screen: { plates: [black],  method: flat, threshold: 0.50, softness: 0.05 }
  - transfer: { plates: [cobalt, orange], misregister: { offsets_um: { cobalt: [130, -85], orange: [-95, 75] } } }
  - transfer: { plates: [orange], ink_bleed: { bleed_um: 65, fiber_wick: 0.35, edge_roughness_um: 5.5 } }
  - transfer: { plates: [black], squash_halo: { strength: 0.48, rim_width_um: 40 } }
  - transfer: { plates: [black], ink_lay: { solid_mottle: 0.12, mottle_mm: 5, solid_density: 0.9, pinholes: 4 } }  # cloudy solids + pinholes, type stays crisp; best on unscreened/flat plates (before am/stochastic screens)
  - deposit: { mode: translucent, overprint_multiply: 0.96, ink_grain: 0.18 }
  - sheet_fx: { deboss_sheet: { depth: 0.65, light_angle_deg: 135, width_um: 160 } }
  - flatten: {}
  - sheet_fx: { xerox_copy: { generations: 1, contrast: 1.35, color_ghost: 0.35 } }
  - sheet_fx: { scan: { blur_um: 10, noise: 0.004 } }
EOF
```

Quickly prototype extra sheet passes on a preset with `--append` (for bakeoff exploration before exporting and customizing pigments):

```sh
papel render --preset cmyk-offset-vintage --artwork poster.png \
  --append '{"sheet_fx":{"deboss_sheet":{"depth":0.8,"light_angle_deg":135}}}' \
  --append '{"sheet_fx":{"xerox_copy":{"generations":2,"color_ghost":0.25}}}'
```

Built-in hybrid examples live in `presets/recipes/`:
`riso-then-xerox.yaml`, `cmyk-letterpress-deboss.yaml`, `mixed-screen-riso.yaml`.

## Common `--set` Aliases

- **For `--preset` / `sweep`:** `halftone.lpi` (`lpi`), `halftone.angle`, `halftone.dot_shape`, `halftone.screening`, `dot_gain`, `ink.density`, `ink.spread`, `ink.black`, `type.ink_bleed`, `type.roughness`, `paper.tint`, `paper.age`, `show_through`, `misregistration`, `scan.blur`, `scan.jpeg`, `scan.skew`, `seed`, `dpi`.
- **For `--recipe`:** use JSON dot-paths into the recipe (e.g., `--set steps.0.substrate.grain=0.04`, `--set steps.0.substrate.color=#f0e6d2`, `--set seed=42`).
