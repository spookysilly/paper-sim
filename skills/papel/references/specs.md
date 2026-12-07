# Ad Specs, Sweeps & Realism Scoring

## Minimal Ad Spec YAML (`--spec`)

```yaml
id: lost-cat
archetype: small-space   # think-small | long-copy | small-space | catalog | coupon | manual | headline-only
headline: "Lost: Grey Tabby Cat"
body:
  - "First paragraph of copy."
  - "Second paragraph of copy."
signoff: "Mrs. E. Hollis, 14 Orchard Lane"
mark: "THE MAKER"
slot: small-space        # full | half | vertical-half | two-thirds | column | third | quarter | small-space | cell
image: { file: lamp.png, treatment: cutout, scale: 1.0 }
```

Use `--block` to render only the ad block, or `--page` (default) for a full page. Add `--preview --max-px 900 --no-realism` while iterating layout; drop both for final full-res renders.

## Parameter Sweeps

Generate a labelled 1D or 2D contact sheet (multithreaded):

```sh
papel sweep --preset science-mechanics-1960-backpage \
  --spec examples/specs/lost-cat.yaml \
  --param halftone.lpi=65:120:4 \
  --param dot_gain=0.05:0.30:3 \
  --seed 4 --session sweep-1
```

- `--param` formats: `path=start:stop:count`, `path=v1,v2,v3`, or `path=*`.
- Add `--full` when sweeping fine-resolution parameters like halftone LPI or type edge roughness.

## Realism Scoring (`papel score`)

```sh
papel score --image page.jpg --preset literary-weekly-1960-bw --json
```

Scores compare print statistics (paper color/grain/spectrum, black point, type edge width/spread, halftone period/angle, lighting) against that preset's reference publication. Always compare against the preset's own reference range (`papel presets show <name>`) rather than across different presets, and always inspect 1:1 crops visually—statistical realism never measures graphic taste or layout quality.
