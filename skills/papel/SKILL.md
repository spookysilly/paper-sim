---
name: papel
description: >-
  Physical print simulation CLI and dynamic print-design workflow for posters,
  sleeves, bills, zines, labels, and ephemera. Supports fast press rendering on
  existing artwork (Mode A) or a full reference-driven creative workflow from
  scratch in any aesthetic or era (Mode B).
---

# papel

Physical print simulator CLI (`papel`, or `./target/papel` built via `blood build papel.main --opt 3 -o target/papel` inside `paper-sim`).

## Source Rule

Check the live CLI before guessing presets, primitives, or flags:

```sh
papel presets list --json
papel presets export-recipe <name>
papel primitives --json
papel render --help
```

## Choose Your Mode First

- **Mode A — Fast Press (user already has artwork or an exact layout):** Skip creative research and go straight to **Press Routing** + **Verify** below.
- **Mode B — Create From Scratch (user wants a compelling print piece designed for them):** Follow Steps 1–5 below dynamically for *whatever* era, culture, medium, or aesthetic fits the subject.

---

## Mode B — Dynamic Creative Workflow (Zero Hardcoded Styles)

### Step 1 — Facts & Physical Print Object
- Read `./PAPEL.md` (or `.papel/brief.md`) if present. Never invent prices, dates, addresses, or facts not given by the user.
- **Facts are a menu, not a checklist.** Choose **1–3 facts max** that carry the sharpest tension or dry wit; drop the rest. State each fact **once** (never repeat it across headers, graphics, and footers).
- Decide **what real physical printed object** belongs naturally to this subject and world (e.g., matchbook cover, concert handbill, record sleeve, theater B2 sheet, punch card, club membership card, gallery placard, tape box, riso zine, transit timetable, bottle/crate label, woodblock broadside — invent whatever fits *this* prompt).
- Write a **1-sentence Concept Brief**: name ONE subject-native visual metaphor, pun, or focal graphic occupying **55%–80% of the sheet** with **15:1+ scale contrast** against whisper-small supporting copy. **Never** build a multi-box infographic, bento grid, or datasheet.

### Step 2 — Dynamic Reference Study (Mandatory Before Writing HTML)
Invent search queries tailored to the **exact era, culture, and physical object** you chose in Step 1 — do not default to generic Swiss concentric arcs or famous single paintings. Fetch **2–4 real historical examples** from Wikimedia Commons into `refs/`:

```sh
python3 -c '
import json, urllib.request, urllib.parse
q = urllib.parse.quote("YOUR_ERA_AND_OBJECT_QUERY")
url = f"https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch={q}&prop=imageinfo&iiprop=url|extmetadata&iiurlwidth=1200&format=json"
req = urllib.request.Request(url, headers={"User-Agent": "papel-ref-fetch/1.0"})
data = json.loads(urllib.request.urlopen(req).read())
for p in list(data.get("query", {}).get("pages", {}).values())[:8]:
    ii = p.get("imageinfo", [{}])[0]
    print(p.get("title"), "->", ii.get("thumburl") or ii.get("url"))
'
```

Open and **visually inspect** at least 2 downloaded images, then write a short `refs/study.md` recording 4 concrete visual observations from what you actually saw:
1. **Scale ratio & focal mass:** How much of the sheet does the hero fill, and how small is the secondary copy?
2. **Ink count & stock:** How many inks, what paper tone, where are the solid floods vs. bare paper?
3. **Typography voice:** Exact face class (condensed gothic, fat woodtype, grotesque, brush, serif, mono) and alignment rhythm.
4. **Structural grammar to borrow (and what NOT to copy):** Borrow the era's proportions, framing, and ink balance — **never trace a famous painting's exact shapes** and **never clone another project's `.html`/SVG**.

### Step 3 — Build Press-Native Artwork
- **Fonts:** Check local period fonts (`fonts.css` / `FONTS.txt` in workspace, `~/.local/share/papel/fonts`, or `papel fonts check`). Never use default browser Helvetica/Times/Georgia.
- **Canvas:** Pure HTML/CSS/inline SVG at full print pixels sized to the real physical object (`1800×2550`, `2400×2400`, `2400×1650`, `1300×2600`, etc.). Set `html,body{margin:0;overflow:hidden;background:#ffffff}`.
- **`#ffffff` is bare paper:** Never paint cream/beige paper in CSS — stock color comes from `--paper`.
- **Flat spot-ink contract (`--inks`):** Strictly **1–3 orthogonal flat RGB hexes** + `#ffffff` (zero gradients, zero CSS shadows, zero opacity/blur). Make tints only via solid-ink SVG hatching, stripes, or dots.
- **Play to code's strengths:** Monumental typography, extreme scale ratios, repeated units, bold flat or hand-cut polygon silhouettes, computed patterns/dials/forms, and full-bleed color floods. Avoid hand-coded anatomical faces/figures or shaded AI photos dropped into 3-column text templates.
- **Type & copy:** Cap height `≥ 1.5%` of sheet width (`≥ 26px` on 1800px; `≥ 32px` bold for reverse white-on-ink). Keep copy short, dry, and native to the physical object — zero SaaS taglines, zero `LABEL: VALUE` colons.

### Step 4 — Press Routing

| Artwork type | Press command |
|---|---|
| **Flat 1–3 orthogonal RGB inks on `#ffffff`** | `papel render --preset literary-weekly-1960-bw --inks '{"K":"#000000","R":"#c83228"}' --paper '#ece3c8' --kd 2.2 --seed 7 --block --artwork art.png -o out.jpg --json -` |
| **Colored-ink ephemera (no black plate)** | Same `--preset literary-weekly-1960-bw --inks '{"F":"#1c406c","R":"#c62220"}' --paper '#e2c992' --block` |
| **Two-drum Risograph / coarse stochastic grain** | Export `riso-pink-blue` (or `riso-3c-zine`), edit drum RGBs, render with `--recipe <file> --block` |
| **Continuous-tone photos, cel art, or 3D renders** | `--preset cmyk-offset-vintage`, `cmyk-comic-1964`, or `newspaper-1961` (**never** pass shaded photos into `--inks`) |
| **Deep platen deboss / photocopy / thermal receipt** | `--preset letterpress-broadside`, `xerox-zine-1982`, or `thermal-receipt` |

- **`--kd` (`K` plate density):** `1.2–1.6` fine rules/type; `2.0–2.4` heavy display type & large black fills (`< 1.8` prints big blacks grey).

### Step 5 — Print + 3-Round Wall-Test Loop (Verify)
1. Rasterize via headless Chrome (`--headless=new --disable-gpu --no-sandbox --hide-scrollbars --window-size=W,H --force-device-scale-factor=1 --user-data-dir=/tmp/chrome-<slug> --screenshot=art.png`).
2. Run `papel render ... --json -` and confirm every declared ink has `ink_coverage > 0`.
3. **Inspect BOTH a 240px thumbnail AND 1:1 native crops** across **at least 2–3 rounds**:
   - **240px wall test:** Does ONE bold, unmistakable shape or word hit you in 0.5 seconds from across a room? Does it feel like a real physical object from its era rather than a web page or datasheet? If not, delete elements and scale the hero bigger.
   - **1:1 crop test:** Crisp ink separation, velvety mottle, zero clipped/wrapping lines, zero filled-in small type.

## Extra References (Read Only If Needed)

- Custom multi-stage YAML recipes & `--set`: [references/recipes.md](references/recipes.md).
- YAML ad specs (`--spec`), `papel sweep`, `papel score`: [references/specs.md](references/specs.md).
- Managed runs store: `papel runs list --session <name> --json`, `papel runs latest --json`, `papel runs clean --keep 30`.
