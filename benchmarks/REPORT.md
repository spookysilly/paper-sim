# paper-sim: Python vs Rust Engine Benchmark Report

- **Generated (UTC):** `2026-12-07T09:07:43.608694+00:00`
- **Platform:** `macOS-27.2.1-arm64-arm-64bit` (18 CPUs)
- **Rust binary:** `rust/target/release/paper-sim-rs`
- **Baseline snapshot:** `benchmarks/baseline_python.json` (captured `2026-12-07T07:23:08.580497+00:00`)

## Executive Summary

| Category | Geometric Mean Speedup / Metric | Notes |
|---|---:|---|
| Benchmark A — Simulator (Preview, in-process `total`) | **4.19x** | Exact same PageArtwork layers |
| Benchmark A — Simulator (Full, in-process `total`) | **9.78x** | Full-res wall speedup: **8.68x** (Py in-proc vs Rs CLI subprocess) |
| Realism Scorer (`api.realism` vs `paper-sim-rs score`) | **27.25x** | Same saved full-res JPGs (in-proc; Rs subprocess wall: **25.38x**) |
| Benchmark B — End-to-end CLI `render` (wall) | **37.36x** | Full process startup -> typeset -> print -> realism (median of 3 trials) |
| Benchmark C — CLI `sweep` throughput (wall) | **32.09x** | Multi-cell full-res parameter grids (median of 3 trials) |
| Ground-Truth Realism Parity (Bench A Full, `Rs - Py`) | `+0.1258` | Range `-0.0044` to `+0.4444` |
| Native Scorer Parity (`|Rs Score - Py Judge|`, 8 Bench A Full JPGs) | mean `0.0116` | max `0.0461` |

## Benchmark A — Isolated 5-Stage Simulator (Identical Input Layers)

*Timing note:* `Py Sim (ms)` and `Rs Sim (ms)` both measure the in-process 5-stage simulator (`total`). `Py Wall (ms)` is the in-process `simulate.render` call from `baseline_python.json`, whereas `Rs Wall (ms)` is full subprocess wall time including process startup, layer PNG I/O, simulation, and JPEG encode.

| Case | Res | Size (px) | Py Sim (ms) | Rs Sim (ms) | Sim Speedup | Py Wall (ms) | Rs Wall (ms) | Wall Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `lost_cat_block` | preview | 796x583 | 422.7 | 83.7 | **5.05x** | 422.8 | 93.9 | **4.50x** |
| `lost_cat_block` | full | 796x583 | 414.8 | 92.4 | **4.49x** | 414.9 | 103.2 | **4.02x** |
| `lost_cat_page` | preview | 691x900 | 837.1 | 241.6 | **3.46x** | 837.6 | 266.1 | **3.15x** |
| `lost_cat_page` | full | 2300x2997 | 6790.9 | 504.4 | **13.46x** | 6794.0 | 553.8 | **12.27x** |
| `one_thing_block` | preview | 704x900 | 648.1 | 111.3 | **5.82x** | 648.1 | 147.8 | **4.38x** |
| `one_thing_block` | full | 2861x3655 | 8928.5 | 560.4 | **15.93x** | 8934.7 | 669.8 | **13.34x** |
| `free_booklet_block` | preview | 266x900 | 292.7 | 97.1 | **3.01x** | 292.7 | 110.5 | **2.65x** |
| `free_booklet_block` | full | 796x2695 | 1840.5 | 193.5 | **9.51x** | 1841.2 | 213.4 | **8.63x** |

### Benchmark A — Per-Stage Timing Breakdown (Full Resolution, ms)

| Case | Stage | Python (ms) | Rust (ms) | Speedup |
|---|---|---:|---:|---:|
| `lost_cat_block` | `paper` | 116.81 | 22.41 | **5.21x** |
| `lost_cat_block` | `photo` | 0.05 | 0.01 | **5.20x** |
| `lost_cat_block` | `type` | 199.20 | 46.60 | **4.28x** |
| `lost_cat_block` | `screen` | 66.66 | 13.41 | **4.97x** |
| `lost_cat_block` | `ink` | 10.95 | 3.13 | **3.50x** |
| `lost_cat_block` | `scan` | 20.59 | 6.67 | **3.09x** |
| `lost_cat_block` | `total` | 414.85 | 92.38 | **4.49x** |
| `lost_cat_page` | `paper` | 1581.55 | 129.30 | **12.23x** |
| `lost_cat_page` | `photo` | 166.35 | 6.97 | **23.87x** |
| `lost_cat_page` | `type` | 3269.74 | 234.65 | **13.94x** |
| `lost_cat_page` | `screen` | 1007.57 | 49.19 | **20.48x** |
| `lost_cat_page` | `ink` | 159.17 | 12.47 | **12.76x** |
| `lost_cat_page` | `scan` | 602.48 | 69.72 | **8.64x** |
| `lost_cat_page` | `total` | 6790.90 | 504.36 | **13.46x** |
| `one_thing_block` | `paper` | 2013.25 | 156.96 | **12.83x** |
| `one_thing_block` | `photo` | 33.33 | 25.90 | **1.29x** |
| `one_thing_block` | `type` | 4232.16 | 211.93 | **19.97x** |
| `one_thing_block` | `screen` | 1620.46 | 20.28 | **79.91x** |
| `one_thing_block` | `ink` | 252.80 | 15.78 | **16.02x** |
| `one_thing_block` | `scan` | 770.09 | 123.49 | **6.24x** |
| `one_thing_block` | `total` | 8928.47 | 560.42 | **15.93x** |
| `free_booklet_block` | `paper` | 476.40 | 53.36 | **8.93x** |
| `free_booklet_block` | `photo` | 0.08 | 0.03 | **2.80x** |
| `free_booklet_block` | `type` | 906.82 | 103.28 | **8.78x** |
| `free_booklet_block` | `screen` | 304.67 | 14.48 | **21.04x** |
| `free_booklet_block` | `ink` | 49.81 | 7.10 | **7.02x** |
| `free_booklet_block` | `scan` | 101.20 | 14.60 | **6.93x** |
| `free_booklet_block` | `total` | 1840.55 | 193.52 | **9.51x** |

### Benchmark A — Image Parity Statistics (Saved JPG Comparison)

| Case | Res | Size Match | Mean Abs RGB Diff | Mean Lum Diff (`Rs-Py`) | Std Lum Diff (`Rs-Py`) | Lum p05 (`Py` / `Rs`) | Lum p50 (`Py` / `Rs`) | Lum p95 (`Py` / `Rs`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `lost_cat_block` | preview | yes | 0.0236 (6.0/255) | +0.0014 | -0.0052 | 0.255 / 0.275 | 0.812 / 0.812 | 0.855 / 0.855 |
| `lost_cat_block` | full | yes | 0.0236 (6.0/255) | +0.0014 | -0.0052 | 0.255 / 0.275 | 0.812 / 0.812 | 0.855 / 0.855 |
| `lost_cat_page` | preview | yes | 0.0636 (16.2/255) | -0.0021 | +0.0066 | 0.314 / 0.298 | 0.718 / 0.718 | 0.792 / 0.796 |
| `lost_cat_page` | full | yes | 0.0543 (13.8/255) | -0.0028 | +0.0086 | 0.349 / 0.318 | 0.718 / 0.718 | 0.784 / 0.796 |
| `one_thing_block` | preview | yes | 0.0185 (4.7/255) | -0.0001 | -0.0019 | 0.886 / 0.887 | 0.922 / 0.922 | 0.944 / 0.944 |
| `one_thing_block` | full | yes | 0.0154 (3.9/255) | -0.0001 | -0.0009 | 0.894 / 0.895 | 0.922 / 0.922 | 0.940 / 0.940 |
| `free_booklet_block` | preview | yes | 0.0239 (6.1/255) | +0.0004 | +0.0020 | 0.780 / 0.776 | 0.820 / 0.820 | 0.847 / 0.851 |
| `free_booklet_block` | full | yes | 0.0214 (5.4/255) | +0.0006 | -0.0004 | 0.780 / 0.784 | 0.816 / 0.820 | 0.847 / 0.847 |

### Benchmark A (Full) — Ground-Truth Realism & Native Scorer Comparison

Both Python and Rust full-resolution outputs are scored by **Python's original `paper_sim.api.realism`** (ground-truth judge), and Rust's native `paper-sim-rs score` is timed and checked for agreement on the exact same JPGs. `Py Judge (ms)` times in-process `api.realism` on a pre-loaded image, `Rs Score (ms)` times in-process `score_image`, and `Rs Wall (ms)` is full subprocess wall time including process startup, JPEG decode, preset load, scoring, and JSON output.

| Case | GT Judge on Py | GT Judge on Rs | GT Delta (`Rs-Py`) | Rs Score on Py | Rs Score on Rs | Py Judge (ms) | Rs Score (ms) | Rs Wall (ms) | Speedup (in-proc / wall) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lost_cat_block` | 0.1845 | 0.1962 | +0.0117 | 0.1832 | 0.1980 | 8599.9 | 273.0 | 283.5 | **31.50x** / 30.33x |
| `lost_cat_page` | 0.1713 | 0.6157 | +0.4444 | 0.1708 | 0.5696 | 16690.7 | 553.3 | 596.9 | **30.17x** / 27.96x |
| `one_thing_block` | 0.6820 | 0.6776 | -0.0044 | 0.6991 | 0.6600 | 17918.9 | 702.0 | 762.1 | **25.53x** / 23.51x |
| `free_booklet_block` | 0.3860 | 0.4373 | +0.0513 | 0.3799 | 0.4397 | 4155.1 | 182.7 | 199.7 | **22.74x** / 20.80x |

#### Benchmark A (Full) — Ground-Truth Realism Subscores (`Python Judge`)

**`lost_cat_block`**

| Subscore | Py Render | Rs Render | Delta (`Rs-Py`) |
|---|---:|---:|---:|
| `black_point` | 0.9482 | 0.9560 | +0.0078 |
| `edge_spread` | 0.2356 | 0.1492 | -0.0864 |
| `edge_width` | 0.3375 | 0.1985 | -0.1390 |
| `impression_levels` | 0.7812 | 0.6828 | -0.0984 |
| `lighting` | 0.4689 | 0.7323 | +0.2634 |
| `noise` | 0.8320 | 0.8480 | +0.0160 |
| `paper_bands` | 0.8022 | 0.9224 | +0.1202 |
| `paper_color` | 0.6217 | 0.7167 | +0.0950 |
| `paper_grain` | 0.6681 | 0.7044 | +0.0363 |
| `paper_mottle` | 0.4918 | 0.4927 | +0.0009 |
| `paper_specks` | 0.9297 | 0.9297 | +0.0000 |
| `paper_spectrum` | 0.7317 | 0.8239 | +0.0922 |
| `picture_tone` | 0.3997 | 0.4343 | +0.0346 |
| `screen_period` | 0.0000 | 0.0000 | +0.0000 |
| `tone_range` | 0.9930 | 0.9930 | +0.0000 |
| `type_core` | 0.3413 | 0.9712 | +0.6299 |
| `type_spectrum` | 0.8790 | 0.8877 | +0.0087 |
| `type_tone` | 0.8703 | 0.8438 | -0.0265 |

**`lost_cat_page`**

| Subscore | Py Render | Rs Render | Delta (`Rs-Py`) |
|---|---:|---:|---:|
| `black_point` | 0.9482 | 0.9482 | +0.0000 |
| `edge_spread` | 0.0327 | 0.1341 | +0.1014 |
| `edge_width` | 0.2700 | 0.4551 | +0.1851 |
| `glyph_scatter` | 0.2639 | 0.5590 | +0.2951 |
| `impression_levels` | 0.5969 | 0.6481 | +0.0512 |
| `lighting` | 0.2766 | 0.0011 | -0.2755 |
| `noise` | 0.6712 | 0.7707 | +0.0995 |
| `paper_bands` | 0.9249 | 0.8835 | -0.0414 |
| `paper_color` | 0.6933 | 0.6406 | -0.0527 |
| `paper_grain` | 0.8583 | 0.9752 | +0.1169 |
| `paper_mottle` | 0.7441 | 0.6334 | -0.1107 |
| `paper_specks` | 0.9297 | 0.9297 | +0.0000 |
| `paper_spectrum` | 0.8333 | 0.8677 | +0.0344 |
| `picture_tone` | 0.1430 | 0.2594 | +0.1164 |
| `screen_angle` | n/a | 0.9943 | n/a |
| `screen_period` | 0.0000 | 0.9987 | +0.9987 |
| `stroke_width` | 0.8077 | 0.8078 | +0.0001 |
| `tone_range` | 0.9930 | 0.9982 | +0.0052 |
| `type_core` | 0.2250 | 0.6895 | +0.4645 |
| `type_spectrum` | 0.6058 | 0.7418 | +0.1360 |
| `type_tone` | 0.9353 | 0.9490 | +0.0137 |

**`one_thing_block`**

| Subscore | Py Render | Rs Render | Delta (`Rs-Py`) |
|---|---:|---:|---:|
| `black_point` | 0.9475 | 0.9526 | +0.0051 |
| `edge_spread` | 0.3361 | 0.0777 | -0.2584 |
| `edge_width` | 0.9952 | 0.9951 | -0.0001 |
| `impression_levels` | 0.5000 | 0.6058 | +0.1058 |
| `lighting` | 0.6609 | 0.7362 | +0.0753 |
| `noise` | 0.9122 | 0.9157 | +0.0035 |
| `paper_bands` | 0.9184 | 0.9468 | +0.0284 |
| `paper_color` | 0.8749 | 0.8749 | +0.0000 |
| `paper_grain` | 0.8141 | 0.8239 | +0.0098 |
| `paper_mottle` | 0.8736 | 0.9470 | +0.0734 |
| `paper_specks` | 0.0929 | 0.0724 | -0.0205 |
| `paper_spectrum` | 0.4073 | 0.4524 | +0.0451 |
| `picture_tone` | 0.9114 | 0.9713 | +0.0599 |
| `tone_range` | 0.9927 | 0.9918 | -0.0009 |
| `type_core` | 0.5700 | 0.9215 | +0.3515 |
| `type_spectrum` | 0.9223 | 0.9079 | -0.0144 |
| `type_tone` | 0.9838 | 0.9763 | -0.0075 |

**`free_booklet_block`**

| Subscore | Py Render | Rs Render | Delta (`Rs-Py`) |
|---|---:|---:|---:|
| `black_point` | 0.9398 | 0.9398 | +0.0000 |
| `edge_spread` | 0.0004 | 0.0025 | +0.0021 |
| `edge_width` | 0.1639 | 0.2169 | +0.0530 |
| `impression_levels` | 0.5588 | 0.6803 | +0.1215 |
| `lighting` | 0.1649 | 0.1377 | -0.0272 |
| `noise` | 0.8476 | 0.7979 | -0.0497 |
| `paper_bands` | 0.8037 | 0.8614 | +0.0577 |
| `paper_color` | 0.6695 | 0.6695 | +0.0000 |
| `paper_grain` | 0.9012 | 0.8804 | -0.0208 |
| `paper_mottle` | 0.9483 | 0.9316 | -0.0167 |
| `paper_specks` | 0.9297 | 0.9297 | +0.0000 |
| `paper_spectrum` | 0.5330 | 0.6485 | +0.1155 |
| `picture_tone` | 0.0858 | 0.1131 | +0.0273 |
| `tone_range` | 0.9930 | 0.9930 | +0.0000 |
| `type_core` | 0.3577 | 0.2764 | -0.0813 |
| `type_spectrum` | 0.8122 | 0.7686 | -0.0436 |
| `type_tone` | 0.7195 | 0.7459 | +0.0264 |

## Benchmark B — End-to-End CLI `render`

| Case | Size (Py / Rs) | Py Wall (s) | Rs Wall (s) | Wall Speedup | Py (`set`/`print`/`real`) | Rs (`set`/`print`/`real`) | GT Realism (`Py` / `Rs`) | Rs Reported Realism |
|---|---|---:|---:|---:|---|---|---:|---:|
| `e2e_lost_cat_block_preview` | 796x583 / 796x575 | 15.57 | 0.41 | **37.98x** | 5.08 / 0.46 / 9.34 | 0.01 / 0.10 / 0.29 | 0.1414 / 0.1863 | 0.1748 |
| `e2e_lost_cat_block_full` | 796x583 / 796x575 | 16.58 | 0.38 | **43.18x** | 5.65 / 0.50 / 9.74 | 0.01 / 0.09 / 0.27 | 0.1845 / 0.1863 | 0.1748 |
| `e2e_lost_cat_page_preview` | 691x900 / 691x900 | 34.61 | 0.85 | **40.63x** | 14.27 / 1.06 / 18.58 | 0.07 / 0.26 / 0.51 | 0.3891 / 0.3941 | 0.4103 |
| `e2e_lost_cat_page_full` | 2300x2997 / 2300x2997 | 41.84 | 1.17 | **35.62x** | 14.63 / 8.75 / 17.70 | 0.07 / 0.56 / 0.51 | 0.1713 / 0.2032 | 0.6192 |
| `e2e_one_thing_block_full` | 2861x3655 / 2861x3655 | 38.39 | 1.25 | **30.66x** | 11.51 / 9.53 / 16.53 | 0.03 / 0.58 / 0.61 | 0.6820 / 0.6983 | 0.7482 |

*Note:* Rust `Rs Wall (s)` and stage timings report the median of 3 trials (`wall_s_trials` in JSON). In `page` mode, GT realism differences between Python and Rust reflect different RNG filler-layout draws (e.g. whether a halftone photo lands on the page); Benchmark A (identical exported layers) measures true simulator and scorer parity.

## Benchmark C — Multi-Render / Sweep Throughput

| Case | Cells | Realism | Py Wall (s) | Rs Wall (s) | Py s/cell | Rs s/cell | Speedup |
|---|---:|---|---:|---:|---:|---:|---:|
| `sweep_6cell_norealism` | 6 | no | 8.51 | 0.25 | 1.42 | 0.04 | **33.43x** |
| `sweep_4cell_realism` | 4 | yes | 44.71 | 1.45 | 11.18 | 0.36 | **30.81x** |

*Note:* Rust `Rs Wall (s)` and `Rs s/cell` report the median of 3 trials (`wall_s_trials` in JSON).

## Comparison Output Images

| Benchmark | Case | Python Output | Rust Output |
|---|---|---|---|
| A | `lost_cat_block` (preview) | `benchmarks/out/py_sim_lost_cat_block_preview.jpg` | `benchmarks/out/rs_sim_lost_cat_block_preview.jpg` |
| A | `lost_cat_block` (full) | `benchmarks/out/py_sim_lost_cat_block_full.jpg` | `benchmarks/out/rs_sim_lost_cat_block_full.jpg` |
| A | `lost_cat_page` (preview) | `benchmarks/out/py_sim_lost_cat_page_preview.jpg` | `benchmarks/out/rs_sim_lost_cat_page_preview.jpg` |
| A | `lost_cat_page` (full) | `benchmarks/out/py_sim_lost_cat_page_full.jpg` | `benchmarks/out/rs_sim_lost_cat_page_full.jpg` |
| A | `one_thing_block` (preview) | `benchmarks/out/py_sim_one_thing_block_preview.jpg` | `benchmarks/out/rs_sim_one_thing_block_preview.jpg` |
| A | `one_thing_block` (full) | `benchmarks/out/py_sim_one_thing_block_full.jpg` | `benchmarks/out/rs_sim_one_thing_block_full.jpg` |
| A | `free_booklet_block` (preview) | `benchmarks/out/py_sim_free_booklet_block_preview.jpg` | `benchmarks/out/rs_sim_free_booklet_block_preview.jpg` |
| A | `free_booklet_block` (full) | `benchmarks/out/py_sim_free_booklet_block_full.jpg` | `benchmarks/out/rs_sim_free_booklet_block_full.jpg` |
| B | `e2e_lost_cat_block_preview` | `benchmarks/out/py_e2e_lost_cat_block_preview.jpg` | `benchmarks/out/rs_e2e_lost_cat_block_preview.jpg` |
| B | `e2e_lost_cat_block_full` | `benchmarks/out/py_e2e_lost_cat_block_full.jpg` | `benchmarks/out/rs_e2e_lost_cat_block_full.jpg` |
| B | `e2e_lost_cat_page_preview` | `benchmarks/out/py_e2e_lost_cat_page_preview.jpg` | `benchmarks/out/rs_e2e_lost_cat_page_preview.jpg` |
| B | `e2e_lost_cat_page_full` | `benchmarks/out/py_e2e_lost_cat_page_full.jpg` | `benchmarks/out/rs_e2e_lost_cat_page_full.jpg` |
| B | `e2e_one_thing_block_full` | `benchmarks/out/py_e2e_one_thing_block_full.jpg` | `benchmarks/out/rs_e2e_one_thing_block_full.jpg` |
| C | `sweep_6cell_norealism` | `benchmarks/out/py_sweep_6cell_norealism.jpg` | `benchmarks/out/rs_sweep_6cell_norealism.jpg` |
| C | `sweep_4cell_realism` | `benchmarks/out/py_sweep_4cell_realism.jpg` | `benchmarks/out/rs_sweep_4cell_realism.jpg` |
