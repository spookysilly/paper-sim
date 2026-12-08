# papel

A Rust CLI and desktop studio for simulating physical print — paper stock, ink plates, halftones, Risograph drums, letterpress debossing, Xerox photocopies, thermal dithering, and scanner optics.

<p>
  <img src="examples/readme/cmyk-comic.jpg" width="24%" alt="CMYK Comic 1964">
  <img src="examples/readme/riso-pink-blue.jpg" width="24%" alt="Risograph Pink & Blue">
  <img src="examples/readme/letterpress.jpg" width="24%" alt="Letterpress Broadside">
  <img src="examples/readme/xerox-zine.jpg" width="24%" alt="Xerox Zine 1982">
</p>

<img src="examples/readme/studio.jpg" width="100%" alt="Papel Studio">

## Install

```sh
cargo install --path rust
papel fonts fetch
```

Or run without installing: `cargo build --release --manifest-path rust/Cargo.toml` (binary at `./rust/target/release/papel`).

## Usage

**Print an image** through a preset (renders in ~50–180 ms):

```sh
papel render --preset riso-pink-blue --artwork poster.png -o out.jpg
```

**Fitted Spot-Plate Press** — print flat 1–5 ink artwork (`K` plus up to 4 spot inks) onto calibrated 1960s paper stock with exact ink unmixing (`--inks`), custom paper tint (`--paper`), and black density multiplier (`--kd`):

```sh
papel render --preset literary-weekly-1960-bw --artwork poster.png \
  --inks '{"K":"#000000","R":"#c83228"}' --paper '#e8dcbd' --kd 1.6 --seed 7 -o out.jpg

# Shorthand form (also accepts JSON RGB arrays like '{"K":[0,0,0],"R":[200,50,40]}')
papel render --preset literary-weekly-1960-bw --artwork poster.png \
  --inks K=#000000,R=#c83228 --paper '#e8dcbd' --kd 1.6 -o out.jpg
```

`--paper` also works on any `--preset` render without `--inks`, and `--kd` scales `K` density on fitted publication and CMYK presets.

**Typeset and print from a YAML ad spec** (see `examples/specs/`):

```sh
papel render --preset literary-weekly-1960-bw --spec examples/specs/one-thing.yaml -o out.jpg
```

**Override any parameter** with `--set`, or sweep a grid into a contact sheet:

```sh
papel render --preset cmyk-comic-1964 --artwork poster.png \
  --set press.lpi=48 --set press.dot_gain=0.28 -o out.jpg

papel sweep --preset science-mechanics-1960-backpage \
  --spec examples/specs/lost-cat.yaml \
  --param lpi=65:120:4 --param dot_gain=0.05:0.30:3 -o sheet.jpg
```

**Stack or invent print processes** with composable primitives:

```sh
# Append extra physical passes onto any preset
papel render --preset cmyk-comic-1964 --artwork poster.png \
  --append '{"deboss_sheet":{"depth":0.85}}' \
  --append '{"xerox_copy":{"generations":2}}' -o hybrid.jpg

# Run a multi-stage YAML recipe (or pipe one via `--recipe -`)
papel render --recipe presets/recipes/mixed-screen-riso.yaml --artwork poster.png -o out.jpg

# Inspect a preset as an editable primitive recipe
papel presets export-recipe riso-pink-blue
```

## Managed Runs Store (for agents & parallel work)

Omit `-o` on `render` or `sweep` and `papel` writes each output into its own timestamped bundle under `~/.local/share/papel/runs` (override with `--runs-dir` or `$PAPEL_RUNS_DIR`), indexed in `index.jsonl` so concurrent runs never overwrite each other:

```sh
papel render --preset riso-pink-blue --artwork poster.png --session study-1 --tag v1
papel runs list --session study-1 --json
papel runs latest --session study-1 --json
papel runs clean --keep 30
```

## Studio UI

`papel-studio` is a native desktop gallery and live slider playground built with [Rune](https://github.com/anomalyco/rune). It watches the runs store live, lets you drag process sliders and toggle stacked passes at ~60–90 ms per update, inspect 1:1 halftone dots with a loupe, and copy the exact `papel` CLI command.

Requires Rust `1.99.1` (`studio/rust-toolchain.toml`):

```sh
cargo +1.99.1 run --release --manifest-path studio/Cargo.toml
```

## Presets & Recipes

Run `papel presets list` for full details and aliases.

- **Print processes (`presets/processes/`):** `cmyk-comic-1964`, `cmyk-offset-vintage`, `riso-pink-blue`, `riso-3c-zine`, `letterpress-broadside`, `xerox-zine-1982`, `thermal-receipt`
- **Calibrated vintage publications (`presets/`):** `literary-weekly-1960-bw`, `science-mechanics-1960-backpage`, `mail-order-catalog-1963`, `newspaper-1961`, `general-weekly-1962-4c` *(experimental)*
- **Hybrid recipes (`presets/recipes/`):** `riso-then-xerox`, `cmyk-letterpress-deboss`, `mixed-screen-riso`

## Commands

| Command | Description |
|---|---|
| `papel render` | Render artwork or a YAML spec through a preset or recipe |
| `papel sweep` | Render a 1D/2D parameter grid into a contact sheet |
| `papel score` | Compare an image's print statistics against a calibrated preset |
| `papel presets` | `list`, `show <name>`, `export-recipe <name>` |
| `papel primitives` | List composable pipeline stages (`--json` for agents) |
| `papel runs` | `list`, `latest`, `show <id>`, `path`, `clean` |
| `papel fonts` | `list`, `check`, `fetch`, `export <dir>` |

Run `papel <command> --help` for flags.

## For Agents

Install the skill into OpenCode, Claude Code, or Codex:

```sh
npx skills add spookysilly/paper-sim
```

Every command supports `--json` and deterministic `--seed`. Start with:

```sh
papel presets list --json
papel primitives --json
```

See [skills/papel/SKILL.md](skills/papel/SKILL.md) for the agent skill and [FONTS.md](FONTS.md) for pinned font hashes and licenses.
