---
name: papel
description: >-
  Simulate physical printing (CMYK halftones, Risograph drums, silkscreen,
  letterpress deboss, Xerox photocopies, mimeograph, thermal dither, and
  vintage publication layouts) with the `papel` CLI. Use whenever creating or
  iterating on printed posters, ads, zines, sleeves, or physical print effects.
---

# papel

Run `papel` from PATH (or `./rust/target/release/papel` inside the repo). Build once if missing:

```sh
cargo build --release --manifest-path rust/Cargo.toml
papel fonts check || papel fonts fetch
```

## Non-Negotiable Craft Rules

1. **References on disk first.** Before designing a poster, ad, or graphic campaign, collect real period or print references into a local `refs/` folder with a short `refs/notes.md` recording layout, typography, ink count, and era. Do not draw complex objects, illustrations, or maps from memory—cite specific files from `refs/` in every design brief.
2. **Design print-native; never fake paper in CSS.** Produce clean, high-contrast artwork (1–4 flat ink plates, crisp typography, or public-domain halftoned photography) and run **every** piece through `papel render`. Never ship raw HTML/CSS screenshots with synthetic CSS noise or paper tints.
3. **Visual QA before handoff.** Inspect both thumbnails (does the silhouette read at small size?) and 1:1 crops (dots, type edges, misregistration) before showing results. Verify any real-world geometry (maps, racetracks, product silhouettes) against real source data. Cut weak pieces instead of shipping filler.

## Agent Loop (Discover → Render → Inspect)

Query live capabilities instead of memorizing flags or preset names:

```sh
papel presets list --json        # all print processes & vintage presets
papel primitives --json          # composable pipeline stages & schemas
papel <subcommand> --help        # exact flags
```

**Render into the managed runs store** by omitting `-o`. Each call creates a collision-free bundle under `~/.local/share/papel/runs` (override with `--runs-dir` or `$PAPEL_RUNS_DIR`), indexed in `index.jsonl`:

```sh
papel render --preset riso-pink-blue --artwork poster.png --session s1 --tag v1
papel render --preset cmyk-comic-1964 --artwork poster.png \
  --append '{"deboss_sheet":{"depth":0.85}}' --session s1 --tag v2
papel render --recipe presets/recipes/mixed-screen-riso.yaml --artwork poster.png --session s1
```

**Read back output paths & metadata** (never guess paths or overwrite `out.jpg`):

```sh
papel runs latest --session s1 --json
papel runs list --session s1 --limit 20 --json
papel runs show <run-id-prefix> --json
papel runs clean --keep 30
```

Pass `--json -` on `render` or `sweep` to stream the full result JSON directly to stdout. Same inputs + `--seed N` produce byte-identical output.

## Choosing a Mode

- **Existing artwork / posters (`--artwork`):** Start from one of the 9 physical processes (`cmyk-comic-1964`, `cmyk-offset-vintage`, `riso-pink-blue`, `riso-3c-zine`, `screenprint-poster`, `letterpress-broadside`, `xerox-zine-1982`, `mimeograph-ditto-1968`, `thermal-receipt`). Use `--set` to tweak parameters or `--append` to stack extra physical passes.
- **Custom or hybrid print media (`--recipe`):** Compose arbitrary multi-stage pipelines (`substrate` → `separate` → `screen` → `transfer` → `deposit` → `sheet_fx` → `flatten`). Read [references/recipes.md](references/recipes.md) when writing custom YAML/JSON recipes.
- **Typeset vintage ads & pages (`--spec`):** Use calibrated publication presets (`literary-weekly-1960-bw`, `science-mechanics-1960-backpage`, `newspaper-1961`, `mail-order-catalog-1963`). Read [references/specs.md](references/specs.md) for the ad-spec YAML schema, sweeps, and `papel score`.
- **Interactive tuning (`papel-studio`):** Launch `cargo +1.99.1 run --release --manifest-path studio/Cargo.toml` to watch the runs store live, drag sliders, inspect 1:1 loupes, or capture headless UI PNGs (`--screenshot out.png`).
