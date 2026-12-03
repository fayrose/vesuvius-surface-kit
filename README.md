# `vesuvius-surface-kit`

[![CI](https://github.com/fayrose/vesuvius-surface-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/fayrose/vesuvius-surface-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Weights: Hugging Face](https://img.shields.io/badge/Hugging%20Face-larlyssa%2Fvesuvius--atlas--aff18-yellow.svg)](https://huggingface.co/larlyssa/vesuvius-atlas-aff18)

**Open-source tools to unroll crushed 3D X-ray scans of ancient Herculaneum scrolls and repair surface drift so hidden Greek ink becomes readable.**

Two thousand years after Mount Vesuvius buried the Herculaneum library, the carbonized papyrus scrolls are too fragile to open physically—we read them virtually from 3D X-ray CT scans. Today, two geometric failures hide huge amounts of text: **(1) tightly crushed papyrus layers glue together** so 3D tracers fracture or jump across sheets, and **(2) existing unwrapped meshes drift off the papyrus into empty air gaps**. `vesuvius-surface-kit` fixes both problems with fast, drop-in MIT tools.

![Two Complementary Surface Fixes: 3D Sheet Separation and Air-Gap Surface Snap](docs/images/hero_3_end_to_end_stacking.png)

> **How both steps work together:** **Step 1 (3D Sheet Separation)** traces intact pages directly from raw 3D CT where crushed wraps glue together; **Step 2 (Air-Gap Surface Snap)** runs either right on top of freshly unrolled pages to clear residual drift (`0.40% → 0.00%` void, `0.00%` sheet-jump) or on existing community `.tifxyz` meshes to repair off-sheet craters and restore hidden Greek ink without smudging background (`--max-slope 0.10` cliff-guarded multiscale smoothing). All benchmarks and visuals use strictly **public, non-embargoed scrolls** (`Scroll 1 / PHercParis4`, `PHerc0211`, `PHerc0846A`, `PHerc1447`, and public `ATLAS-15k` cubes), zero synthetic drift, identical defaults across scrolls, and the frozen external **`Reader V4`** ink detector (`DomRusso2/reader-v4`).

---

## What's Included?

| Tool | Problem It Solves | Key Result | CLI Command |
|---|---|---|---|
| **1. 3D Sheet Separation & Unrolling** (`layer_separator_3d` + `sheet_unroller`) | Crushed papyrus wraps touch and fuse into unreadable tangles during 3D tracing | **13.6× fewer glued-sheet errors** (`~0.23 s`/cube CPU); **8×–53× more Greek ink** unrolled blindly | `vesuvius-separate-layers`, `vesuvius-unroll-sheets` |
| **2. Air-Gap Surface Snap** (`fix_airgaps`) | Unwrapped `.tifxyz` surfaces drift off the papyrus into dark air gaps, hiding ink | **4×–7× less zoom air-gap void** at native `1 vx/px` with cliff guard & multiscale `--max-slope 0.10`; improves peak ink with zero background smudge | `vesuvius-fix-airgaps` |
| **3. Ink Change Maps & Hotspots** (`ink_diff`) | Hard to tell if a surface or model change revealed real letters or just muddy noise | Pure-CPU signed Red/Green diff maps + physical-micron hotspot ranking (`<0.5 s`) | `vesuvius-ink-diff` |

*License boundary:* All code in this repository is **MIT**. The optional pretrained `Atlas-Aff18` 3D affinity weights (fine-tuned from `Qualzz20/atlas-mini-h` on `Qualzz20/ATLAS-15k`) inherit **CC BY-NC 4.0** and are hosted separately on Hugging Face at **[`larlyssa/vesuvius-atlas-aff18`](https://huggingface.co/larlyssa/vesuvius-atlas-aff18)**; the C++17 3D solver itself is model-agnostic.

---

## Quick Install

```bash
git clone https://github.com/fayrose/vesuvius-surface-kit.git
cd vesuvius-surface-kit
pip install -e ".[hf]"

# Compile the zero-dependency C++17 3D layer separator and run its unit tests
bash csrc/build_layer_separator_3d.sh --test
```

*(Optional, for end-to-end raw CT inference with `Atlas-Aff18` / `AtlasMiniH`:)*
```bash
git clone https://huggingface.co/Qualzz20/atlas-mini-h ./atlas-mini-h
export ATLAS_MINI_H_DIR="$(pwd)/atlas-mini-h"

# Download pretrained Atlas-Aff18 weights (270 MB, CC BY-NC 4.0) from Hugging Face
hf download larlyssa/vesuvius-atlas-aff18 atlas_aff18_flagship.safetensors --local-dir ./weights
```

---

## 1. 3D Sheet Separation & Isometric Unrolling (`layer_separator_3d` + `sheet_unroller`)

- **The problem:** Standard 3D connected-components on Qual's open-source `AtlasMiniH` only checks whether a voxel is papyrus. Whenever two crushed wraps touch by even a single voxel, it glues them into one mega-blob—swallowing 90%+ of a wrap into its neighbor (leaving thin 5–7% ribbons surrounded by lost black regions) or looping into blurred hairpins right over the text.
- **Our fix:** `Atlas-Aff18` (`66M` params, same `~2–3 GB` VRAM footprint as `AtlasMiniH`) adds 15 multi-scale 3D repulsive affinities (`2–8` voxels across XY, diagonals, and Z) that push adjacent wraps apart. Our zero-dependency C++17 3D Mutex Watershed solver (`csrc/layer_separator_3d.cpp`) separates each `128³` cube in **`~0.23 s` on CPU**, and `sheet_unroller` exports 1:1 isometric `.tifxyz` pages with zero rubber-band warping.
- **Headline results:**
  - **Public `ATLAS-15k` (`N=110` strictly unseen cubes):** Sheet accuracy **ARI `0.876 → 0.967`**, total error **VOI `0.226 → 0.087` (2.60× lower)**, glued-sheet merges **`0.207 → 0.015` (13.6× fewer)**.
  - **Blind wide unrolling on `Scroll 1` (`2.77 × 2.31+ cm` pages, zero manual seeds):** **13/13 wraps improved** — unveils crisp upright Ancient Greek (`Ο Υ Τ Ε`, `Η Ι Κ`) with **8×–53× more ink**, up to **11.5× fewer hairpins**, and **0** ink regressions.
  - **Strictly unseen scroll `PHerc0211`:** **13/14 wraps improved** (up to `49% → 97%` full intact page, `0` hairpins).

![Separating Crushed Papyrus Layers in 3D X-Ray Scans](docs/images/hero_1_layer_separation.png)

![Blind 3D Unrolling Through Crushed Papyrus to Readable Ancient Greek](docs/images/hero_1b_unrolled_greek_pages.png)

### Usage (CLI & Python)

```bash
# End-to-end from a raw uint8 [0..255] 3D CT cube -> separated 3D labels + standard .tifxyz pages
vesuvius-separate-layers --ct ct_cube_128.tif \
    --checkpoint ./weights/atlas_aff18_flagship.safetensors --atlas-dir ./atlas-mini-h \
    --export-tifxyz --voxel-um 9.032 --out-dir ./sep_out

# Or CPU-only from precomputed (band, aff18) arrays from any compatible affinity model
vesuvius-separate-layers --band band_prob.npy --aff aff18_prob.npy --export-tifxyz --out-dir ./sep_out

# Standalone zero-warp 1:1 .tifxyz export from any 3D sheet-ID volume (.tif/.npy)
vesuvius-unroll-sheets --labels ./sep_out/labels_3d.tif --voxel-um 9.032 --out-dir ./tifxyz_sheets
```

```python
import tifffile
from huggingface_hub import hf_hub_download
from vesuvius_surface_toolkit import (
    LayerSeparatorConfig, UnrollConfig, export_labels_to_tifxyz, load_atlas_aff18,
    load_layer_separator_3d, predict_cube, render_layer_overlay_rgb,
    resolve_layer_separator_lib, separate_layers_3d,
)

ckpt = hf_hub_download("larlyssa/vesuvius-atlas-aff18", "atlas_aff18_flagship.safetensors")
model = load_atlas_aff18(ckpt, atlas_dir="./atlas-mini-h")
ct_u8 = tifffile.imread("ct_cube_128.tif")  # raw uint8 [0..255] (NOT [0..1] float)
band_prob, norm_3d, aff18_prob, off_3d = predict_cube(model, ct_u8)

lib = load_layer_separator_3d(resolve_layer_separator_lib())
labels_i32, n_sheets = separate_layers_3d(lib, band_prob, aff18_prob, config=LayerSeparatorConfig())
overlay_rgb = render_layer_overlay_rgb(labels_i32[labels_i32.shape[0] // 2], ct_u8[ct_u8.shape[0] // 2])
exported = export_labels_to_tifxyz(labels_i32, "./tifxyz_sheets", config=UnrollConfig(voxel_um=9.032))
```

<details>
<summary><b>Full Benchmarks, Mode Details, 18-Channel Spec & Honest Limits</b></summary>

#### Two Composable Modes
1. **Direct Full-3D Cube Segmentation (`128³` cubes — `vesuvius-separate-layers` / `separate_layers_3d`):** Runs `mutex_watershed_3d_full(Z, H, W, ...)` with all **15 repulsive edges** (6 core XY + 9 extra 3D Z & long-range XY/diagonal channels, `band_thr=90`, `rep_boost=-2`).
2. **Multi-Slice Scroll Unrolling (`vesuvius-bench-tifxyz` / `solve_gasp_average_linkage`):** Runs multi-threaded 2D slicewise `mutex_watershed_3d_full(1, H, W, ...)` every `dz_step=4` slices using **11 XY repulsive edges** (`band_thr=95`, `rep_boost=-2`), then stitches across Z with **Normal-Bundle GASP** (`ch 10` `dz=4` affinities + same-slice normal-ray hard mutex).

#### Held-Out Public `ATLAS-15k` Cubes (Direct Full-3D 15-Edge Mode, Validation-Locked `rb=-2`)

| Method | **Unseen `N=110` ARI ↑** | **Unseen `N=110` `VOI_tot` ↓** | **Unseen `N=110` `VOI_merge` ↓** | **Unseen `N=110` `VOI_split` ↓** | **Unseen Dense-40 `VOI_tot` ↓** |
|---|---:|---:|---:|---:|---:|
| `AtlasMiniH` (3D CC) | `0.8762` | `0.2258` | `0.2071` | `0.0188` | `0.2655` |
| `Atlas-Aff18 + XY-6 Mutex (rb=+8)` | `0.9271` | `0.1549` | `0.1245` | `0.0304` | `0.2101` |
| **`Atlas-Aff18 + Full-3D Long-Range (rb=-2)`** | **`0.9668`** (+9.1 pts) | **`0.0867`** (**2.60× lower**) | **`0.0152`** (**13.6× fewer**) | `0.0714` | **`0.0977`** (**2.72× lower**) |

#### Real 3D Scroll Unrolling (4 Public Scrolls)

| Public Scroll ROI | Method | Clean Area (`cm²`) ↑ | Hairpin Rate ↓ | Frozen `Reader V4` `p995` ↑ | `V4 > 0.5` Ink Area ↑ | CPU Solve* |
|---|---|---:|---:|---:|---:|---:|
| **`Scroll 1` Core** (`128×512×512`) | `AtlasMiniH` (2D CC+GASP) | `1.521` | `61.2%` | `0.773` | `6.5%` | `1.38 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`1.856` (+22%)** | **`25.8%` (2.4× less)** | **`0.910`** | **`33.5%` (5.2×)** | `1.94 s` |
| **`Scroll 1` Tall Core** (`512³`) | `AtlasMiniH` → **`Atlas-Aff18`** | `3.49` → **`6.52` (+87%)** | — | — | — | — |
| **`PHerc0846A` S-Fold** (`128×512×640`) | `AtlasMiniH` (2D CC+GASP) | `1.624` | `74.1%` | `0.330` | `0.0%` | `1.87 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`2.101` (+29%)** | **`60.5%`** | **`0.528`** | **`2.1%`** | `2.18 s` |
| **`PHerc1447` Hard Crush** (`128×512×512`) | `AtlasMiniH` (2D CC+GASP) | `0.322` | `80.0%` | `0.362` | `0.0%` | `1.12 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`0.481` (+49%)** | `77.8%` | **`0.684`** | **`16.6%`** | `1.20 s` |
| **`PHerc1447` Tall Crush** (`384×512×512`) | `AtlasMiniH` → **`Atlas-Aff18`** | `0.20` → **`1.18` (5.9×)** | — | — | — | — |

#### Large-Area Blind Isometric Unrolling → Readable Greek Pages (`layer_separator_3d` + `sheet_unroller`)

| Public Scroll ROI | Wraps Improved | Page Coverage ↑ | Hairpin Slices ↓ | `Reader V4` `p995` ↑ | Ink Area (`V4 > 0.5`) ↑ | CPU Solve* |
|---|---:|---:|---:|---:|---:|---:|
| **`Scroll 1` Wide** (`3072×768×2560`, `78 keV`) | **`13 / 13` (100%)** | `24.4% -> 75.1%` (#00) | `23 -> 2` (`11.5×`, #03) | `0.59 -> 0.91` (#08) | `0.003 -> 0.171 cm²` (**`53×`**, #08; **`25×`** #02 `ΟΥΤΕ`) | `310.1 s` (1-core) |
| **`Scroll 1`** (`2048×512×1536`, `78 keV`) | **`13 / 14`** | `17.5% -> 57.9%` (`3.3×`, #00) | `21 -> 4` (#04) | `0.33 -> 0.87` (#04) | `0.041 -> 0.169 cm²` (`4.1×`, #00) | `84.2 s` |
| **`PHerc0211`** (`1280×704×1152`, **unseen** `113 keV`) | **`13 / 14`** | **`49.0% -> 97.0%`** (#01) | **`1 -> 0`** (#01) | `0.40 -> 0.78` (#13) | `0.034 -> 0.082 cm²` (`2.4×`, #01; `17×` #00) | `40.4 s` |

*\*CPU Solve measures Mutex Watershed + Normal-Bundle GASP on CPU (excluding GPU tile inference). Scroll-overlap disclosure: `PHerc0211`, `PHerc0846A`, and `PHerc1447` are strictly unseen; `Scroll 1` is a novel `9.03 µm` ROI from a scroll represented in `ATLAS-15k`.*

#### 18-Channel Affinity Layout (`aff18`: `0` = different sheets, `1` = same sheet)
- `ch 0..2` (**3 attractive**): `(0,0,1), (0,1,0), (1,0,0)`
- `ch 3..4, 6..9` (**6 core XY repulsive**): `(0,0,2), (0,2,0), (0,0,4), (0,4,0), (0,3,3), (0,3,-3)`
- `ch 5, 10..17` (**9 extra 3D Z & long-range repulsive**): `(2,0,0), (4,0,0), (2,0,3), (0,0,8), (0,8,0), (0,6,6), (0,6,-6), (8,0,0), (0,4,-7)`

#### Honest Limits & Calibration Notes
- `VOI_split` is higher than `AtlasMiniH` (`0.0714` vs `0.0188` on `N=110`) in exchange for cutting `VOI_merge` **13.6×** and total `VOI` **2.60×**.
- `rep_boost=-2` is calibrated for `Atlas-Aff18`'s probability scale; tune `LayerSeparatorConfig(rep_boost=...)` on validation data for other affinity models.
- `ATLAS-15k` GT cubes are local `128³` (`~1.1 mm`) patches; wide physical cracks (`>5 vx`) intentionally split fragments rather than hallucinating bridges across wraps, and zero-gap pinches below `~9 µm` resolution can still bridge locally.

</details>

---

## 2. Air-Gap Surface Snap (`fix_airgaps`)

- **The problem:** Existing community `.tifxyz` meshes frequently drift 4–12 voxels off the papyrus into adjacent dark air voids, blurring CT fibers and hiding ink whenever drift exceeds an ink detector's 3D slab depth. Conversely, naive per-pixel snapping across tight multi-wrap air gaps creates steep `dz` cliffs that shear 17-slice 3D ink detectors and smudge the background.
- **Our fix:** `vesuvius-fix-airgaps` audits any `.tifxyz` mesh (fast `<0.5 s` CPU scale check + 2D FFT fiber-tilt detector) and non-destructively snaps off-sheet air-gap pockets back onto the **same** papyrus sheet using three safeguards: (1) a single-lobe non-valley corridor, (2) an **opposite-wrap cliff guard** (with a `±1.5 vx` on-sheet deadzone so benign single-sheet blisters are never vetoed and physical holes stay `0.0`), and (3) **multiscale (`4× → 2× → 1×`) anisotropic slope-limited diffusion** (`--max-slope 0.10`, zero flux where `|∇dz| ≤ max_slope`, hole-masked) so repaired surfaces converge smoothly across wide canyons without blurring flat papyrus.
- **Headline results:** Improves `Reader V4` ink across wide **`1.5–2.0 cm` multi-line Greek pages** on unmodified public scrolls with **cleaner, unsmudged backgrounds** in `~15–30 s` on a single consumer GPU — restoring the missing left leg of **`Π`**, broken middle strokes, and **`...Κ Ν Τ`** on `Scroll 1` (`1.84 × 1.84 cm`, **`5.4×`** more newly revealed ink than lost, cleaner background `0.344 → 0.338`), completing **`Μ`**'s left arm and revealing the full missing **`Π`** on unseen `PHerc0211` (`1.55 × 1.55 cm`, `98.8%` same-sheet, **`1,909` new ink px vs `0` lost**, `33.5×` overall gain/loss), and healing full upright **`...Υ Ρ Ε Ι Ν`** and its upper apex (`1.98 × 1.98 cm`, cleaner background `0.332 → 0.328`).

![Automatic Air-Gap Repair Across Unwrapped Public Scrolls](docs/images/hero_2_fix_airgaps.png)

### Usage (CLI & Python)

```bash
# Fast offline geometry & metadata scale check (CPU only, <0.5s, zero writes)
vesuvius-fix-airgaps path/to/surface.tifxyz --check-only

# Non-destructive air-gap surface snap (writes strictly to <out-dir>/repaired_tifxyz)
vesuvius-fix-airgaps path/to/surface.tifxyz --zarr path/or/s3/volume.zarr \
    --atlas-dir ./atlas-mini-h --fix --out-dir path/to/out --voxel-um 9.362 --max-slope 0.10
```

```python
from vesuvius_surface_toolkit import (
    CorridorConfig, compute_non_valley_corridor, g3_hv_corridor_refine, smooth_dz_slope_limited,
)

cfg = CorridorConfig(max_off=8, valley_thr=0.20, voxel_um=7.91, max_slope=0.10)
dz_atlas, dz_lo, dz_hi = compute_non_valley_corridor(band_stack, config=cfg)
dz_raw, hv_span = g3_hv_corridor_refine(ct_stack, dz_atlas, dz_lo, dz_hi, config=cfg)
dz_final = smooth_dz_slope_limited(dz_raw, config=cfg, vx_per_px=cfg.vx_per_px)
```

<details>
<summary><b>Full 3-Scroll Validation Table & Parameter Guidance</b></summary>

#### Validation Across Unmodified Public Scrolls (Zero Synthetic Drift, Native `1.0 vx/px`, `--max-slope 0.10`)

| Public Community Scroll Page | Air Gaps (`band < 0.20`) ↓ | Peak / In-Gap `Reader V4` `p99.5` ↑ | Background `p75` (Smudge Check) | Downstream `Reader V4` (`±8 vx` slab) Note |
|---|---:|---:|---:|---|
| **`Scroll 1 / PHercParis4` (`s5753`, `1.84×1.84 cm`, `--max-off 12`)** | `58.5% -> 17.4%` (**3.4× less**) | `0.933 -> 0.935` (`in-gap 0.922 -> 0.931`) | **`0.344 -> 0.338`** (cleaner!) | 3 full Greek lines: **`5.4×`** more new ink than lost (`25,389` vs `4,678` px); restores missing `Π` leg, middle strokes & `...Κ Ν Τ` |
| **`PHerc0211-hx5` (`W5`, `1.55×1.55 cm`, `--max-off 12`)** | `25.2% -> 4.0%` (**6.3× less**, `98.8%` same-sheet) | **`0.761 -> 0.782`** (`in-gap 0.776 -> 0.793`) | `0.344 -> 0.351` | Deep `~8–12 vx` vertical tear: **`1,909` new ink px vs `0` lost** (`33.5×` overall gain/loss); completes `Μ` arm + reveals full `Π` |
| **`Scroll 1 / PHercParis4` (`s5753`, `1.98×1.98 cm`, `--max-off 12`)** | `58.6% -> 17.9%` (**3.3× less**) | `0.930 -> 0.930` (`in-gap 0.920 -> 0.929`) | **`0.332 -> 0.328`** (cleaner!) | Full upright `...Υ Ρ Ε Ι Ν` & upper apex healed cleanly across a `2.0 × 2.0 cm` page |
| **`PHerc0846A-hx5` Intact `B2`** (`1.06×1.06 cm`, `--max-off 12`, `--max-slope 0`) | `40.7% -> 0.1%` (**407× less**, at hole floor) | `0.773 -> 0.767` (`in-gap 0.711 -> 0.728`) | — | Pure geometric CT air-gap repair (`99.6%` same-sheet) |

*Rule of thumb for parameters: keep `--max-off` at or below half the local wrap spacing (`--max-off 4..5` in tight multi-wrap cores; default `--max-off 8`, or `12` in deep single-sided air-gap canyons). Keep default `--max-slope 0.10` whenever feeding repaired surfaces into 3D/multi-slice ink detectors (`--max-slope 0` disables slope smoothing for pure geometric surface audits).*

</details>

---

## 3. Before/After Ink Change Maps & Hotspot Finder (`vesuvius-ink-diff`)

A pure-CPU utility (zero GPU required, `<0.5 s`) for evaluating any surface repair, unrolling method, or ink detector change:
- **Red/Green Ink Change Maps:** Instantly see where ink appeared (**green**) vs. where false-positive noise cleared (**red**).
- **Physical-Micron Hotspot Ranking:** Clusters localized ink gains in physical microns (invariant across `4 µm` / `8 µm` / `9.36 µm` / `20 µm` scans) and optionally computes a **geometric causality ratio** against a surface-shift map (`--dz-map`) so you can verify ink improved where the surface actually moved.

```bash
vesuvius-ink-diff before_ink.png after_ink.png \
    --black-on-white --voxel-um 9.362 --top-k 5 --out-dir ./ink_diff_out
```

```python
from vesuvius_surface_toolkit import InkDiffConfig, annotate_hotspots_rgb, find_unveiled_ink_hotspots, load_ink_map, render_ink_diff_rgb

cfg = InkDiffConfig(voxel_um=9.362, cluster_gap_um=200.0)
before = load_ink_map("before_ink.png", black_on_white=True)
after = load_ink_map("after_ink.png", black_on_white=True)
diff_rgb = render_ink_diff_rgb(before, after, config=cfg)
report = find_unveiled_ink_hotspots(before, after, config=cfg, top_k=5)
annotated_rgb = annotate_hotspots_rgb(diff_rgb, report["hotspots"])
```

---

## Running Tests

```bash
bash csrc/build_layer_separator_3d.sh --test
pytest -v -W error::RuntimeWarning tests/test_toolkit_cpu.py
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.layer_separator_3d --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.sheet_unroller --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.auto_enhance --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.ink_diff --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.benchmarks.bench_external_tifxyz --self-test
```
