# Composable Print Recipes

Use `papel primitives --json` to inspect every stage, parameter name, range, and default.

## Stage Order

`substrate` → `separate` → `screen` → `transfer` → `deposit` → `sheet_fx` → `flatten`

- **Plate-tier stages** (`separate`, `screen`, `transfer`, `deposit`) operate on named ink plates (`C`, `M`, `Y`, `K`, or arbitrary custom spot drums). `screen` and `transfer` accept an optional `plates: [...]` filter so different drums can use different screening or bleed.
- **Sheet-tier stages** (`substrate`, `sheet_fx`) operate on the physical RGB sheet (`roller_marks`, `spirit_fade`, `thermal_head`, `xerox_copy`, `deboss_sheet`, `dye_bleed`, `scan`).
- **`flatten`** snapshots the current sheet back into source artwork so downstream stages physically re-print the already-printed sheet (e.g., Risograph → `flatten` → 2nd-gen Xerox).

## Remixes & Stdin Recipes

Export any built-in preset to see its exact recipe:

```sh
papel presets export-recipe riso-pink-blue
papel presets export-recipe cmyk-comic-1964 --json
```

Append one or more sheet passes directly onto any preset:

```sh
papel render --preset riso-pink-blue --artwork poster.png \
  --append '{"deboss_sheet":{"depth":0.8,"light_angle_deg":135}}' \
  --append '{"xerox_copy":{"generations":2,"color_ghost":0.25}}'
```

Pipe a custom recipe over stdin (`--recipe -`):

```sh
cat <<'EOF' | papel render --recipe - --artwork poster.png --session lab --tag hybrid
name: mixed-riso-deboss
dpi: 300
seed: 7
steps:
  - substrate: { color: [0.96, 0.935, 0.875], fibres: 0.35, grain: 0.03 }
  - separate:
      mode: spot_drums
      drums:
        - { name: pink, color: [0.98, 0.24, 0.52], density: 1.05 }
        - { name: teal, color: [0.00, 0.50, 0.54], density: 1.05 }
  - screen: { plates: [teal], method: dither, algorithm: atkinson, dot_px: 2 }
  - screen: { plates: [pink], method: am_halftone, lpi: 52, dot_shape: round, angle: 15 }
  - transfer: { misregister: { offsets_um: { pink: [140, -90], teal: [-100, 85] } } }
  - deposit: { mode: translucent, overprint_multiply: 0.96, ink_grain: 0.20 }
  - sheet_fx: { deboss_sheet: { depth: 0.80, light_angle_deg: 135, width_um: 165 } }
  - sheet_fx: { scan: { blur_um: 10, noise: 0.004 } }
EOF
```

Built-in hybrid examples live in `presets/recipes/`:
`riso-then-xerox.yaml`, `cmyk-letterpress-deboss.yaml`, `mixed-screen-riso.yaml`, `silkscreen-thermal-kraft.yaml`, `ditto-zine-xerox.yaml`.

## Common `--set` Aliases

`halftone.lpi` (`lpi`), `halftone.angle`, `halftone.dot_shape`, `halftone.screening`, `dot_gain`, `ink.density`, `ink.spread`, `ink.black`, `type.ink_bleed`, `type.roughness`, `paper.tint`, `paper.age`, `show_through`, `misregistration`, `scan.blur`, `scan.jpeg`, `scan.skew`, `seed`, `dpi`.
