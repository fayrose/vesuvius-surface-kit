# `vesuvius-surface-kit`

**Open-source tools for separating crushed 3D papyrus layers (`Atlas-Aff18` + C++17 3D Mutex Watershed), auditing/repairing `.tifxyz` air gaps, and spotting newly unveiled ink in Vesuvius Challenge scrolls (Pure MIT Code).**

All benchmarks use strictly **public, non-embargoed scrolls** (`Scroll 1 / PHercParis4`, `PHerc0211`, `PHerc0846A`, `PHerc1447`, plus public `ATLAS-15k` multi-sheet validation cubes) and frozen external **`Reader V4`** (`DomRusso2/reader-v4`) for downstream ink scoring.

---

## What's in This Kit?

| Tool | Plain-English Purpose | Entry Point | License |
|---|---|---|---|
| **1. `layer_separator_3d` + `sheet_unroller`** (`Atlas-Aff18` + C++17 3D Mutex Watershed + Normal-Bundle GASP + Isometric `.tifxyz` Exporter) | Splits tightly crushed, glued papyrus layers inside 3D X-ray CT scans (`~0.23 s` per `128³` cube on CPU) and exports zero-warp 1:1 `.tifxyz` flat sheets ready for `vc3d` / `Reader V4` | `vesuvius-separate-layers` (`--export-tifxyz`), `vesuvius-unroll-sheets`, `separate_layers_3d`, `export_labels_to_tifxyz` | **MIT** code (`vesuvius-atlas-aff18` HF weights: **CC BY-NC 4.0**) |
| **2. Air-Gap Repair** (`fix_airgaps`) | Audits `.tifxyz` scroll surfaces (`--check-only`) and non-destructively snaps off-sheet air-gap pockets back onto the same papyrus sheet (`--fix`) | `vesuvius-fix-airgaps` CLI & upstream `ScrollPrize/villa` PR (`vesuvius.fix_airgaps`) | **MIT** |
| **3. Ink Diff & Hotspot Finder** (`ink_diff`) | Compares any `before` vs `after` 2D ink map on CPU, renders a signed Red/Green Ink Change Map, and ranks localized unveiled-ink hotspots | `vesuvius-ink-diff` CLI & `vesuvius_surface_toolkit.ink_diff` | **MIT** |

---

## Tool 1 — 3D Sheet Separation (`layer_separator_3d` + `sheet_unroller`)

![Separating Crushed Papyrus Layers in 3D X-Ray Scans](docs/images/hero_1_layer_separation.png)

Standard connected-components (`AtlasMiniH` CC) fuse tightly packed papyrus wraps across single-voxel pinch bridges in crushed scroll cores and S-folds, turning whole pages into unreadable tangled fragments. `Atlas-Aff18` (`66.0M` params, fine-tuned from `Qualzz20/atlas-mini-h` on public `ATLAS-15k`) predicts 3 short-range attractive affinities plus **15 multi-scale 3D repulsive affinities** (`dx/dy = 2, 4, 8`, diagonals, and `dz = 2, 4, 8`), solved in **linear `O(E)` time (~0.23 s per `128³` cube on CPU)** by our zero-dependency C++17 3D Mutex Watershed solver (`csrc/layer_separator_3d.cpp`, compiled as `csrc/liblayer_separator_3d.{so,dylib}`).

### Two Composable Modes (Both Evaluated Below)
1. **Direct Full-3D Cube Segmentation (`128³` `ATLAS-15k` cubes — exposed directly via `vesuvius-separate-layers` CLI & `separate_layers_3d`):** Calls `mutex_watershed_3d_full(Z, H, W, ...)` using all **15 repulsive edges** (6 core XY + 9 extra 3D Z & long-range XY/diagonal edges, `band_thr=90`, `rep_boost=-2`) vs `AtlasMiniH` 3D CC.
2. **Multi-Slice Real-Scroll Volume Unrolling (`128×512×640` and tall `512³` ROIs — composed via `separate_layers_3d` + `solve_gasp_average_linkage` / `vesuvius-bench-tifxyz`):** Runs 2D slicewise `mutex_watershed_3d_full(1, H, W, ...)` every `dz_step=4` slices using **11 XY repulsive edges** (6 core XY + 5 long-range XY/diagonal channels `ch 12,13,14,15,17`, `band_thr=95`, `rep_boost=-2`), then stitches across Z with **Normal-Bundle GASP** (`ch 10` `dz=4` signed affinities + same-slice normal-ray hard mutex) vs `AtlasMiniH` (2D 8-CC + GASP).

### Held-Out Public `ATLAS-15k` Instance Segmentation (Direct Full-3D 15-Edge Mode, Validation-Locked `rb=-2`, Zero Test Peeking)

| Method | **Unseen `N=110` ARI ↑** | **Unseen `N=110` `VOI_tot` ↓** | **Unseen `N=110` `VOI_merge` ↓** | **Unseen `N=110` `VOI_split` ↓** | **Unseen Dense-40 `VOI_tot` ↓** |
|---|---:|---:|---:|---:|---:|
| `AtlasMiniH` (3D CC) | `0.8762` | `0.2258` | `0.2071` | `0.0188` | `0.2655` |
| `Atlas-Aff18 + XY-6 Mutex (rb=+8)` | `0.9271` | `0.1549` | `0.1245` | `0.0304` | `0.2101` |
| **`Atlas-Aff18 + Full-3D Long-Range (rb=-2)`** | **`0.9668`** (+9.1 pts) | **`0.0867`** (**2.60× lower**) | **`0.0152`** (**13.6× fewer**) | `0.0714` | **`0.0977`** (**2.72× lower**) |

*Honest trade-off & calibration note:* `VOI_split` is higher than `AtlasMiniH` (`0.0714` vs `0.0188` on `N=110`), in exchange for cutting `VOI_merge` **13.6×** and total `VOI` **2.60×**. The default `rep_boost=-2` is calibrated specifically for `Atlas-Aff18`'s probability distribution (letting saturated interior attractive edges `254..255` outrank repulsive edges capped at `253`); for differently calibrated affinity models or low-SNR scans, tune `LayerSeparatorConfig(rep_boost=...)` on a validation split.

### Real End-to-End 3D Volume Unrolling (4 Public Scrolls)

| Public Scroll ROI | Method | Clean Area (`cm²`) ↑ | Hairpin Rate ↓ | Frozen `Reader V4` `p995` ↑ | `V4 > 0.5` Ink Area ↑ | CPU Solve* |
|---|---|---:|---:|---:|---:|---:|
| **`Scroll 1` Core** (`128×512×512`) | `AtlasMiniH` (2D CC+GASP) | `1.521` | `61.2%` | `0.773` | `6.5%` | `1.38 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`1.856` (+22%)** | **`25.8%` (2.4× less)** | **`0.910`** | **`33.5%` (5.2×)** | `1.94 s` |
| **`Scroll 1` Tall Core** (`512³`, `4.6×4.6 mm`) | `AtlasMiniH` (2D CC+GASP) | `3.49` (`49` sheets) | — | — | — | — |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`6.52` (+87%, `67` sheets)** | — | — | — | — |
| **`PHerc0846A` S-Fold** (`128×512×640`) | `AtlasMiniH` (2D CC+GASP) | `1.624` | `74.1%` | `0.330` | `0.0%` | `1.87 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`2.101` (+29%)** | **`60.5%`** | **`0.528`** | **`2.1%`** | `2.18 s` |
| **`PHerc1447` Hard Crush** (`128×512×512`) | `AtlasMiniH` (2D CC+GASP) | `0.322` | `80.0%` | `0.362` | `0.0%` | `1.12 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`0.481` (+49%)** | `77.8%` | **`0.684`** | **`16.6%`** | `1.20 s` |
| **`PHerc1447` Tall Crush** (`384×512×512`) | `AtlasMiniH` (2D CC+GASP) | `0.20` (`7` sheets) | — | — | — | — |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`1.18` (5.9× more, `29` sheets)** | — | — | — | — |

#### Large-Area 100% Blind Isometric Unrolling → Readable Greek Pages (`layer_separator_3d` + `sheet_unroller`, Zero Per-Scroll Tuning)

![Blind 3D Unrolling Through Crushed Papyrus to Readable Ancient Greek](docs/images/hero_1b_unrolled_greek_pages.png)

| Public Scroll ROI | Stacked Wraps Improved | Representative Page Coverage ↑ | Hairpin Slices ↓ | Representative `Reader V4` `p995` ↑ | Recovered Ink Area (`V4 > 0.5`) ↑ | CPU Solve* |
|---|---:|---:|---:|---:|---:|---:|
| **`Scroll 1` Wide** (`3072×768×2560`, `78 keV`) | **`13 / 13` (100%)** | `24.4% -> 75.1%` (#00) | `23 -> 2` (`11.5×`, #03) | `0.59 -> 0.91` (#08) | `0.003 -> 0.171 cm²` (**`53×`**, #08; **`25×`** on #02 `ΟΥΤΕ`) | `310.1 s` (`768` slices) |
| **`Scroll 1`** (`2048×512×1536`, `78 keV`) | **`13 / 14`** | `17.5% -> 57.9%` (`3.3×`, #00) | `21 -> 4` (#04) | `0.33 -> 0.87` (#04) | `0.041 -> 0.169 cm²` (`4.1×`, #00) | `84.2 s` (`512` slices) |
| **`PHerc0211`** (`1280×704×1152`, **strictly unseen** `113 keV`) | **`13 / 14`** | **`49.0% -> 97.0%`** (#01) | **`1 -> 0`** (#01) | `0.40 -> 0.78` (#13) | `0.034 -> 0.082 cm²` (`2.4×`, #01; up to `17×` on #00) | `40.4 s` (`320` slices) |

#### End-to-End Stacking: 3D Sheet Separation (`layer_separator_3d`) + Air-Gap Surface Snap (`vesuvius.fix_airgaps`)

![Two Complementary Surface Fixes: 3D Sheet Separation and Air-Gap Surface Snap](docs/images/hero_3_end_to_end_stacking.png)
Across 6 blindly unrolled sheets (`4` strictly unseen `PHerc0211` + `2` `Scroll 1`), chaining Air-Gap Surface Snap (`fix_airgaps`) directly on `sheet_unroller`'s `.tifxyz` output cuts residual CT off-sheet voids **4×–50×** (`PHerc0211 #13`: `0.40% -> 0.00%`; `Scroll 1 #00`: `3.90% -> 1.01%`) with **`0.00%` sheet-jump** across all 6 sheets while strengthening stroke continuity (`Scroll 1 #00` ink `0.041 -> 0.169 -> 0.176 cm²`, `+4.2×` end-to-end).

*\*CPU Solve reports 3D Mutex Watershed + Normal-Bundle GASP clustering time on CPU (excluding GPU 3D tile inference). Scroll-overlap disclosure: `PHerc0211`, `PHerc0846A`, and `PHerc1447` are strictly unseen scrolls; `Scroll 1` (`PHercParis4`) is a novel `1.129 µm` pyramid L3 (`9.03 µm/vx`) ROI from a scroll represented in `ATLAS-15k`.*

*Honest limits:* `ATLAS-15k` GT cubes are local `128³` (`~1.1 mm`) patches whose annotations are simplified and sometimes incomplete in crushed/damaged zones—do not over-trust cube ARI alone on hard crushes or as a proxy for whole-scroll winding closure. Small local cracks/pinholes bridge across adjacent Z slices via Normal-Bundle GASP (median sheet area is `+32–33%` larger than `AtlasMiniH`), whereas wide physical cracks (`>5 vx` air gaps) intentionally split fragments rather than hallucinating cross-wrap bridges—leaving macro-reconnection to global winding/spiral fitters. Tight zero-gap sheet pinches below `~9 µm` voxel resolution (e.g. the remaining `25.8%` hairpins on `Scroll 1 Core`) can still bridge when no CT air gap resolves.

### Quickstart (Build C++17 `layer_separator_3d` + End-to-End CLI & Python)

```bash
# 1. Install package + compile zero-dep C++17 3D Mutex Watershed + run C++ tests
pip install -e .
bash csrc/build_layer_separator_3d.sh --test

# 2. Optional: clone upstream AtlasMiniH backbone for end-to-end CT cube inference
git clone https://huggingface.co/Qualzz20/atlas-mini-h ./atlas-mini-h
export ATLAS_MINI_H_DIR="$(pwd)/atlas-mini-h"

# 3A. Run end-to-end on a raw uint8 [0..255] 3D CT cube and export standard .tifxyz sheets
vesuvius-separate-layers --ct ct_cube_128.tif \
    --checkpoint atlas_aff18_flagship.safetensors --atlas-dir ./atlas-mini-h \
    --export-tifxyz --voxel-um 9.032 --out-dir ./sep_out

# 3B. Or run CPU-only on precomputed (band, aff18) arrays from any compatible affinity model
vesuvius-separate-layers --band band_prob.npy --aff aff18_prob.npy --export-tifxyz --out-dir ./sep_out

# 3C. Standalone zero-warp 1:1 isometric .tifxyz export from any 3D labels volume (.tif/.npy)
vesuvius-unroll-sheets --labels ./sep_out/labels_3d.tif --voxel-um 9.032 --out-dir ./tifxyz_sheets
```

```python
import tifffile
from vesuvius_surface_toolkit import (
    LayerSeparatorConfig, UnrollConfig, export_labels_to_tifxyz, load_atlas_aff18,
    load_layer_separator_3d, predict_cube, render_layer_overlay_rgb,
    resolve_layer_separator_lib, separate_layers_3d,
)

# End-to-end CT cube -> Atlas-Aff18 -> C++17 Full-3D Mutex Watershed (~0.23s CPU solve) -> standard .tifxyz pages
model = load_atlas_aff18("atlas_aff18_flagship.safetensors", atlas_dir="./atlas-mini-h")
ct_u8 = tifffile.imread("ct_cube_128.tif")  # raw uint8 [0..255] (uint16 auto-scaled; NOT [0..1] float)
band_prob, norm_3d, aff18_prob, off_3d = predict_cube(model, ct_u8)

lib = load_layer_separator_3d(resolve_layer_separator_lib())
cfg = LayerSeparatorConfig(rep_boost=-2, use_full_3d_long_range=True)
labels_i32, n_sheets = separate_layers_3d(lib, band_prob, aff18_prob, config=cfg)
overlay_rgb = render_layer_overlay_rgb(labels_i32[labels_i32.shape[0] // 2], ct_u8[ct_u8.shape[0] // 2])
exported_sheets = export_labels_to_tifxyz(labels_i32, "./tifxyz_sheets", config=UnrollConfig(voxel_um=9.032))
```

#### Plugging Your Own Affinity Model into `layer_separator_3d` (18-Channel Spec)
`separate_layers_3d(lib, band, aff18)` is completely model-agnostic and expects `aff18` probabilities (`0` = different sheets, `1` = same sheet) ordered as:
- `ch 0..2` (**3 attractive**): `(0,0,1), (0,1,0), (1,0,0)`
- `ch 3..4, 6..9` (**6 core XY repulsive**): `(0,0,2), (0,2,0), (0,0,4), (0,4,0), (0,3,3), (0,3,-3)`
- `ch 5, 10..17` (**9 extra 3D Z & long-range repulsive**): `(2,0,0), (4,0,0), (2,0,3), (0,0,8), (0,8,0), (0,6,6), (0,6,-6), (8,0,0), (0,4,-7)`

---

## Tool 2 — Air-Gap Surface Snap (`fix_airgaps`: Automatic `.tifxyz` Air-Gap Detection & Same-Sheet Repair)

![Automatic Air-Gap Repair Across Unwrapped Public Scrolls](docs/images/hero_2_fix_airgaps.png)

Public community `.tifxyz` scroll surfaces frequently drift off the papyrus sheet into adjacent air voids (breaking 2D CT texture rendering, fiber-orientation estimation, and ink detection where drift exceeds an ink detector's 3D slab depth), declare stale `meta.json` scales (`PR #2686`), or suffer subtle fiber-tilt rotation. `fix_airgaps` provides:
1. **Offline geometry check (`--check-only`):** `<0.5 s` CPU `PR #2686` grid-step vs `meta.json` scale guard (no `--zarr` required).
2. **Full CT audit (`--zarr ... --out-dir ...`):** Strict `uint8 [0..255]` CT scale guard, seam-complete sparse `128³` tile evaluation, 2D FFT dominant fiber-tilt detector (`[-90°, +90°]`), and 3-panel audit PNG.
3. **Non-destructive off-sheet air-gap repair (`--fix --out-dir ...`):** Single-lobe non-valley corridor walk + strictly localized `32 µm` off-sheet pocket snap (vs `112 µm` on-sheet continuity) + `0.45 * peak_val` papyrus-core corridor guard preventing CT Sobel air-boundary edges from pulling pixels back into dark voids. Writes strictly to `<out-dir>/repaired_tifxyz` (never modifies inputs in place).

### Validation Across 3 Public Scrolls (Zero Synthetic Drift, Native `1.0 vx/px`)

| Public Community Scroll Patch | Air Gaps (`band < 0.20`) ↓ | Mean Band ↑ | On-Sheet Valley Cross ↓* | Downstream `Reader V4` (`±8 vx` 17-slice slab) Note |
|---|---:|---:|---:|---|
| **`PHerc0211-hx5` Wide Patch** (`3.2×3.2 cm`, `10.3 cm²`, `--max-off 12`) | `34.6% -> 0.3%` (**111× less**, `3.4 cm²` repaired) | `0.42 -> 0.74` | `0.18%` | Deep `~8–12 vx` vertical tear over multi-line Greek column; zoomed `1.06 cm` box (`28.3% -> 0.5%`): in-gap ink `0.77 -> 0.80` (`Μ` arm completed + missing `Π` revealed) |
| **`Scroll 1 / PHercParis4` (`78 keV`) Wide Patch** (`3.2×3.2 cm`, `10.2 cm²`, `--max-off 5`) | `40.1% -> 1.07%` (**37× less**, `4.0 cm²` repaired) | `0.36 -> 0.67` | `0.20%` | Shallow `≤5 vx` drift already inside `Reader V4`'s `±8 vx` slab: non-destructive on multi-line `Ν Ε Κ` column (`causality 1.48×`, subtle stroke sharpening) |
| **`PHerc0846A-hx5` Intact Patch** (`1.06×1.06 cm`, `--max-off 12`) | `40.7% -> 0.1%` (**407× less**, at physical-hole floor) | `0.36 -> 0.70` | `0.36%` | `0.77 -> 0.77` (in-gap ink `0.71 -> 0.73`) |
| **`PHerc0846A-hx5` `Patch 0`** (`1.06×1.06 cm`, `--max-off 14`) | `55.7% -> 1.3%` (**43× less**, `0.1%` from floor) | `0.25 -> 0.63` | `0.82%` | `0.52 -> 0.59` (`in-gap 0.49 -> 0.57`) |
| **`PHerc0846A-hx5` `Patch 1`** (`1.05×1.06 cm`, `--max-off 9`) | `47.7% -> 2.0%` (**24× less**) | `0.32 -> 0.70` | `0.29%` | `0.70 -> 0.67` (`in-gap 0.65 -> 0.62`, neutral/slightly lower on degraded fragment) |

*\*On-sheet valley-crossing % scores pixels starting on-sheet (`b_stack[mid] >= valley_thr`); minor `<0.9%` rim crossings reflect noisy air-rim pixels where `b_bar = min(b_stack, bs) < valley_thr`. Off-sheet wrap-choice accuracy is not measured by this metric.*

*When does air-gap repair dramatically change ink detection?* Geometrically, `fix_airgaps` cleans up off-sheet CT air craters across all scrolls (`24×–407×` less void). For wide 17-slice ink detectors (`Reader V4`, `±8 vx`), dramatic newly revealed letters appear specifically when surface drift approaches or exceeds the detector's slab half-width (`~8–12 vx`, as on the `PHerc0211` wide patch); on shallower `≤5 vx` drift (`Scroll 1`), `Reader V4` already sees through the gap and repair primarily restores clean CT surface geometry and subtle stroke alignment.

*Rule of thumb for `--max-off` & resolution note:* Keep `--max-off` at or below half the local wrap spacing — use `--max-off 4..5` in tightly packed multi-wrap cores (e.g. Scroll 1 `78 keV`) so crack pixels cannot reach adjacent wraps, and default `--max-off 8` (or `12..14`) in wide single-sided air pockets (e.g. `PHerc0211-hx5`, `PHerc0846A-hx5`). Deeper cross-wrap jumps require 3D re-segmentation (`layer_separator_3d`). In-plane XY filters scale automatically with `voxel_um`, while normal-axis voxel bounds (`--max-off`, `corridor_half_width_vx`) should be scaled up for ultra-fine (`~4 µm`) scans.

### Quickstart (CLI + Typed DI Python API)

```bash
# Offline PR #2686 scale check (CPU only, <0.5s, zero writes)
vesuvius-fix-airgaps path/to/surface.tifxyz --check-only

# Non-destructive off-sheet air-gap repair (writes to path/to/out/repaired_tifxyz)
vesuvius-fix-airgaps path/to/surface.tifxyz --zarr path/or/s3/volume.zarr \
    --atlas-dir ./atlas-mini-h --fix --out-dir path/to/out --voxel-um 9.362
```

```python
from vesuvius_surface_toolkit import CorridorConfig, compute_non_valley_corridor, g3_hv_corridor_refine

cfg = CorridorConfig(max_off=8, valley_thr=0.20, voxel_um=7.91)
dz_atlas, dz_lo, dz_hi = compute_non_valley_corridor(band_stack, config=cfg)
dz_final, hv_span = g3_hv_corridor_refine(ct_stack, dz_atlas, dz_lo, dz_hi, config=cfg)
```

---

## Bundled Utility — `vesuvius-ink-diff`: Before/After Ink Change Maps & Unveiled-Ink Hotspots

Whenever you test a new surface repair, unrolling method, alignment pass, or ink detector, you have a **before** ink map `X` and an **after** ink map `Y` and want to immediately answer two questions:
1. **Where did ink appear vs disappear?** `render_ink_diff_rgb` produces a crisp signed Red/Green Ink Change Map (**Green** = newly revealed ink, **Red** = cleared false-positive noise) — ideal for side-by-side audits, benchmark reports, and visual release comparisons.
2. **Are those gains real concentrated letters or just diffuse muddy noise?** `find_unveiled_ink_hotspots` clusters closely spaced positive ink peaks in physical microns (`cluster_gap_um`, invariant across `4 µm` / `8 µm` / `9.36 µm` / `20 µm` scans), scores each hotspot for peak gain, physical area (`mm²`), stroke compactness, and low global muddiness (`muddy_frac`), and optionally computes a **geometric causality ratio** against a surface shift map (`--dz-map`) so you can confirm ink changed where the surface actually moved.

### Quickstart (CLI + 5-Line Python API — Pure CPU, Zero GPU Required)

```bash
# Compare any two 2D ink maps (.npy, .tif/.tiff, or .png) and rank top unveiled-ink hotspots
vesuvius-ink-diff before_ink.png after_ink.png \
    --black-on-white --voxel-um 9.362 --top-k 5 --out-dir ./ink_diff_out

# Optional: pass a surface-shift map (dz.npy) to verify geometric causality
vesuvius-ink-diff before_prob.npy after_prob.npy --dz-map dz_shift.npy --out-dir ./ink_diff_out
```

```python
from vesuvius_surface_toolkit import (
    InkDiffConfig, annotate_hotspots_rgb, find_unveiled_ink_hotspots, load_ink_map, render_ink_diff_rgb,
)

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
