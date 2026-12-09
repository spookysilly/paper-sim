---
name: papel
description: >-
  Physical print simulation CLI and graphic-poster workflow for vintage prints,
  posters, sleeves, bills, and ephemera. Use when designing artwork and rendering
  aged paper stock, spot-ink separations, halftones, Risograph drums, letterpress
  deboss, photocopy passes, or thermal dithering with `papel`.
---

# papel

Physical print simulator CLI (`papel`, or `./rust/target/release/papel` inside `paper-sim`).

## Source Rule

Check the live CLI before guessing presets, primitives, or flags:

```sh
papel presets list --json
papel presets export-recipe <name>
papel primitives --json
papel render --help
```

## Workflow (Follow in Order)

### Step 0 — Project Brief & Period Fonts
- If `./PAPEL.md` (or `.papel/brief.md`) exists in the workspace, read it first for real facts, voice, separator, and local fonts. Never invent stats, prices, dates, or names not provided by the user or `PAPEL.md`.
- Use real period display/body fonts (`fonts.css` / `FONTS.txt` in workspace, `~/.local/share/papel/fonts`, or `papel fonts check`). Never design a period print in default browser Helvetica/Times/Georgia.

### Step 1 — Invent ONE Subject-Native Visual Idea First (Never a Datasheet)
The two failure modes are (a) cramming every fact into a multi-box spec sheet, and (b) pouring a brand into a generic geometric cliché. **Facts are a menu, not a checklist.**

- **Before picking a style or opening references**, write one sentence naming a **visual object, pun, or scale contrast that belongs ONLY to this subject** (e.g. a birdcage + vinyl LP for a browser-free music player, a push-broom for a corner called *The Sweeper*, a schedule table smashed by one giant red `DRIVE`, or 143 black circles vs. 1 red dot).
- Pick **1–3 facts max** that serve that one idea; drop the rest. State each fact **once** — never repeat numbers across headers, diagrams, and footers.
- **One monumental hero occupies 55%–80% of the sheet** with **15:1+ scale contrast** against whisper-small supporting copy (`1.5%–2%` of sheet width) and generous unbroken ink fields or empty paper.
- **Never build multi-box dashboards/datasheets** (no 3+ bordered panels, no `FIG. 1` / `PLATE II` widget grids, no dense 3-column essays).
- Read [references/compositions.md](references/compositions.md) (and `~/.config/papel/formats/*.md` if present) to match your subject-native idea to a period grammar and Wikimedia queries.

### Step 2 — References Gate (Historical Grammar, Never Tracing or Cloned HTML)
Before writing HTML, download **2 real historical prints** of your chosen era/medium from Wikimedia Commons into `refs/`:

```sh
python3 -c '
import json, urllib.request, urllib.parse
q = urllib.parse.quote("YOUR_QUERY")
url = f"https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch={q}&prop=imageinfo&iiprop=url|extmetadata&iiurlwidth=1200&format=json"
req = urllib.request.Request(url, headers={"User-Agent": "papel-ref-fetch/1.0"})
data = json.loads(urllib.request.urlopen(req).read())
for p in list(data.get("query", {}).get("pages", {}).values())[:6]:
    ii = p.get("imageinfo", [{}])[0]
    print(p.get("title"), "->", ii.get("thumburl") or ii.get("url"))
'
```

Open and inspect both images visually. Borrow the **era's structural grammar** (scale ratio, margins, ink palette, type weight) — **never trace a famous painting's exact shapes** (e.g. concentric *Beethoven* arcs or *Red Wedge* triangles) and **never clone another project's `.html`/SVG or visual gag**.

### Step 3 — Press Routing & Flat Artwork Contract
Route your artwork to the matching press:

| Artwork | Command |
|---|---|
| **Flat 1–3 orthogonal RGB inks on `#ffffff`** (posters, Plakatstil, woodtype bills, Polish cut-paper, data graphics, LP sleeves, labels) | `--preset literary-weekly-1960-bw --inks '{"K":"#000000","R":"#c83228"}' --paper '#ece3c8' --kd 2.2 --seed 7 --block` |
| **Colored-ink ephemera with no black plate** | Same `--preset literary-weekly-1960-bw --inks '{"F":"#1c406c","R":"#c62220"}' --paper '#e2c992' --block` |
| **Two-drum Risograph / coarse stochastic soy grain** | Export `riso-pink-blue`, set 2 drum RGBs, render with `--recipe <file> --block` |
| **Shaded photos, cel art, or 3D renders** | `--preset cmyk-offset-vintage`, `cmyk-comic-1964`, or `newspaper-1961` (never pass continuous-tone photos into `--inks`) |

- **`#ffffff` is bare paper** (never paint beige/cream paper in CSS — stock tone comes from `--paper`).
- **Flat `--inks` rules:** Strictly 1–3 orthogonal flat RGB hexes + `#ffffff`. Zero CSS gradients, zero shadows, zero opacity/blur. Make tints only via solid-ink SVG stripes, dots, or hatching.
- **`--kd`:** `1.4–1.6` fine type/rules; `2.0–2.4` heavy display type & large black masses (`< 1.8` prints big blacks grey).
- **Play to code's strengths:** Monumental typography, extreme geometric ratios, repeated units (Isotype/Du Bois), bold flat or hand-cut polygon silhouettes, computed patterns, full-bleed color fields. Avoid hand-coded anatomical faces/figures.
- **Type & copy:** Minimum cap height `≥ 26px` on 1800px (`≥ 32px` bold for white-on-ink reverse type). Short, dry, punchy copy (often 3–12 words total). Zero SaaS taglines, zero `LABEL: VALUE` colons.

### Step 4 — Print + 3-Round Wall-Test Loop
1. Rasterize via headless Chrome (`--headless=new --disable-gpu --no-sandbox --hide-scrollbars --window-size=W,H --force-device-scale-factor=1 --user-data-dir=/tmp/chrome-<slug> --screenshot=art.png`).
2. Print via `papel render ... --json -` and confirm every declared ink has `ink_coverage > 0`.
3. **Inspect BOTH a 240px thumbnail AND 1:1 native crops** across **3 rounds**:
   - **240px wall test:** Does ONE bold, subject-specific shape or word hit you in 0.5 seconds from across a room? If it reads as a busy form, wireframe, or multi-panel dashboard, delete 70% of the elements and scale the hero 2× bigger.
   - **1:1 crop test:** Velvety ink mottle, crisp separation, zero clipped/wrapping lines, zero filled-in small type.

## Branch Chooser

Read only the extra reference doc you need:

- Graphic poster & ephemera archetypes + Wikimedia queries: [references/compositions.md](references/compositions.md) (plus optional `~/.config/papel/formats/*.md`).
- Custom multi-stage YAML recipes & `--set`: [references/recipes.md](references/recipes.md).
- YAML ad specs (`--spec`), `papel sweep`, `papel score`: [references/specs.md](references/specs.md).
- Managed runs store: `papel runs list --session <name> --json`, `papel runs latest --json`, `papel runs clean --keep 30`.
