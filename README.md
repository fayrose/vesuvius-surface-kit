# `vesuvius-surface-kit`

[![CI](https://github.com/fayrose/vesuvius-surface-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/fayrose/vesuvius-surface-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Weights: Hugging Face](https://img.shields.io/badge/Hugging%20Face-larlyssa%2Fvesuvius--atlas--aff18-yellow.svg)](https://huggingface.co/larlyssa/vesuvius-atlas-aff18)

**Open-source tools to separate crushed papyrus wraps in 3D X-ray CT scans and repair surface air-gap drift so hidden Ancient Greek ink becomes readable.**

Two geometric failures hide large amounts of text in virtually unwrapped Herculaneum scrolls:
1. **Glued wraps:** tightly crushed papyrus layers touch and fuse into unreadable tangles during 3D tracing.
2. **Surface drift:** existing `.tifxyz` meshes wander off the papyrus into dark air voids, blurring fibers and hiding ink.

`vesuvius-surface-kit` solves both with pure-MIT C++17/Python tools (plus optional separately hosted `CC BY-NC 4.0` weights). All benchmarks use **public, non-embargoed scrolls** (`Scroll 1 / PHercParis4`, `PHerc0211`, `PHerc0846A`, `PHerc1447`, `ATLAS-15k`), zero synthetic drift, and the frozen external **`Reader V4`** ink detector (`DomRusso2/reader-v4`).

![Two Complementary Surface Fixes: 3D Sheet Separation and Air-Gap Surface Snap](docs/images/hero_3_end_to_end_stacking.png)

---

## At a Glance

| Tool | What It Solves | Key Result | CLI |
|---|---|---|---|
| **1. 3D Sheet Separation & Unrolling** (`layer_separator_3d`, `sheet_unroller`) | Crushed wraps touch and fuse during 3D tracing | **10× fewer sheet merges** vs `AtlasMiniH` CC at matched `0.49` cov (`~0.23 s`/cube CPU); **~30% lower VOI** than learned 16-d embeddings; **8×–53× more ink area** unrolled on unseen `Scroll 1` | `vesuvius-separate-layers`, `vesuvius-unroll-sheets`, `vesuvius-bench-tifxyz` |
| **2. Air-Gap Surface Snap** (`fix_airgaps`) | `.tifxyz` meshes drift into dark air voids, hiding ink | **3.3×–6.3× less off-band void** (`--max-slope 0.10`) with cliff guard; strengthens in-gap `Reader V4` ink across all 3 pages | `vesuvius-fix-airgaps` |
| **3. Ink Change Maps** (`ink_diff`) | Hard to tell if a geometry or model change revealed real ink | Pure-CPU Red/Green diff maps + micron-scale hotspot ranking (`<0.5 s`) | `vesuvius-ink-diff` |

> **License boundary:** All code in this repository is **MIT**. The optional pretrained `Atlas-Aff18` weights (fine-tuned from `Qualzz20/atlas-mini-h` on `Qualzz20/ATLAS-15k`) inherit **CC BY-NC 4.0** and live separately on Hugging Face at [`larlyssa/vesuvius-atlas-aff18`](https://huggingface.co/larlyssa/vesuvius-atlas-aff18). The C++17 solver, `vesuvius-fix-airgaps --check-only`, and `vesuvius-ink-diff` run pure-CPU with MIT code only.

---

## Quick Install

```bash
git clone https://github.com/fayrose/vesuvius-surface-kit.git
cd vesuvius-surface-kit
pip install -e ".[hf]"
bash csrc/build_layer_separator_3d.sh --test   # builds zero-dependency C++17 3D solver
```

<details>
<summary><b>Optional: Raw CT Inference Setup (AtlasMiniH / Atlas-Aff18 weights, 270 MB)</b></summary>

```bash
# 1. Clone upstream AtlasMiniH model definition + ScrollPrize/villa dinovol backbone
git clone https://github.com/Qualzz/atlas-mini-h ./atlas-mini-h
git clone --filter=blob:none --sparse https://github.com/ScrollPrize/villa ./atlas-mini-h/villa
git -C ./atlas-mini-h/villa checkout f05d1c52784fff342df1ce7dd9d35b397fac2e0e
git -C ./atlas-mini-h/villa sparse-checkout set dinovol
pip install -r ./atlas-mini-h/requirements.txt
export ATLAS_MINI_H_DIR="$(pwd)/atlas-mini-h"

# 2. Download Atlas-Aff18 weights (270 MB, CC BY-NC 4.0)
#    load_atlas_aff18 skips the 2.6 GB base DINOvol download automatically.
hf download larlyssa/vesuvius-atlas-aff18 atlas_aff18_flagship.safetensors --local-dir ./weights
```

</details>

---

## 1. 3D Sheet Separation & Unrolling (`layer_separator_3d` + `sheet_unroller`)

**The problem:** Standard 3D connected-components on surface-band predictions (`AtlasMiniH`) glues neighboring papyrus wraps together whenever they touch by even one voxel—swallowing wraps into thin ribbons or hairpins right over Greek text.

**Our fix:** `Atlas-Aff18` (`66M` params, same `~2–3 GB` VRAM as `AtlasMiniH`) predicts **18 multi-scale 3D pairwise affinities** (3 attractive + 15 repulsive spanning `2–8` voxels across XY, diagonals, and Z). Our zero-dependency C++17 Full-3D Mutex Watershed solver separates a typical `128³` cube in **`~0.23 s` on CPU**, and `sheet_unroller` exports local arc-length `.tifxyz` pages.

**Headline results:**
- **Held-out public `ATLAS-15k` (`N=110`):** **`ARI 0.967 / VOI 0.057`** — **`10×` fewer merges** than `AtlasMiniH` 3D CC at matched `0.49` coverage, **`~30%` lower VOI** than compute-matched 16-d learned embeddings (`Atlas-Emb16`, 40k views), and **`~2×` lower VOI** than official 8-flip `m7` (`0.103–0.125`) with much higher coverage (`0.49` vs `0.23–0.30`) and `8×` fewer forward passes.
- **Strictly unseen `Scroll 1 / PHercParis4` (`78 keV`, `0` training patches):** **13/13 wraps improved** on wide `2.8 × 2.3 cm` blind unrolling — unveils upright Greek (`Ο Υ Τ Ε`, `Η Ι Κ`) with **8×–53× more ink area** vs our CC baseline (recovering intact pages instead of 5–7% ribbons), up to **11.5× fewer hairpins**, and **0** regressions.
- **Novel ROI on `PHerc0211` (`113 keV`, `0` overlapping cubes):** **13/14 wraps improved** (up to `49% → 97%` full intact page, `0` hairpins).

![Separating Crushed Papyrus Layers in 3D X-Ray Scans](docs/images/hero_1_layer_separation.png)

![Blind 3D Unrolling Through Crushed Papyrus to Readable Ancient Greek](docs/images/hero_1b_unrolled_greek_pages.png)

```bash
# Separate a raw uint8 [0..255] CT volume (auto-tiles >128^3 with Hann blending) -> labels + .tifxyz pages
vesuvius-separate-layers --ct ct_cube_128.tif \
    --checkpoint ./weights/atlas_aff18_flagship.safetensors --atlas-dir ./atlas-mini-h \
    --export-tifxyz --voxel-um 9.032 --out-dir ./sep_out

# Or run blind multi-slice unrolling directly on a public Zarr ROI
vesuvius-bench-tifxyz --mode volume-unroll --preset Scroll1_core \
    --atlas-ckpt ./weights/atlas_aff18_flagship.safetensors --atlas-dir ./atlas-mini-h \
    --out-dir ./scroll1_unroll
```

<details>
<summary><b>Python API, Training & Eval CLI Commands</b></summary>

```python
import tifffile
from huggingface_hub import hf_hub_download
from vesuvius_surface_toolkit import (
    LayerSeparatorConfig, UnrollConfig, export_labels_to_tifxyz, load_atlas_aff18,
    load_layer_separator_3d, predict_cube, render_layer_overlay_rgb,
    resolve_layer_separator_lib, separate_layers_3d,
)

ckpt = hf_hub_download("larlyssa/vesuvius-atlas-aff18", "atlas_aff18_flagship.safetensors")
model = load_atlas_aff18(ckpt, atlas_dir="./atlas-mini-h")  # skips 2.6 GB base DINOvol download
ct_u8 = tifffile.imread("ct_cube_128.tif")  # raw uint8 [0..255] (NOT [0..1] float)
band_prob, norm_3d, aff18_prob, off_3d = predict_cube(model, ct_u8)

lib = load_layer_separator_3d(resolve_layer_separator_lib())
labels_i32, n_sheets = separate_layers_3d(lib, band_prob, aff18_prob, config=LayerSeparatorConfig())
overlay_rgb = render_layer_overlay_rgb(labels_i32[labels_i32.shape[0] // 2], ct_u8[ct_u8.shape[0] // 2])
exported = export_labels_to_tifxyz(labels_i32, "./tifxyz_sheets", config=UnrollConfig(voxel_um=9.032))
```

```bash
# CPU-only solver from precomputed (band, aff18) arrays
vesuvius-separate-layers --band band_prob.npy --aff aff18_prob.npy --export-tifxyz --out-dir ./sep_out

# Standalone .tifxyz export from any 3D sheet-ID label volume
vesuvius-unroll-sheets --labels ./sep_out/labels_3d.tif --voxel-um 9.032 --out-dir ./tifxyz_sheets

# Reproducible training (single GPU or multi-GPU DDP) & cube evaluation
torchrun --nproc_per_node=8 -m vesuvius_surface_toolkit.train_aff18 \
    --cache-dir ./atlas15k_cubes --atlas-dir ./atlas-mini-h --out-dir ./runs/atlas_aff18
vesuvius-eval-cubes --cubes-dir ./atlas15k_cubes/validation --val-split 60 \
    --checkpoint ./weights/atlas_aff18_flagship.safetensors --atlas-dir ./atlas-mini-h
```

</details>

<details>
<summary><b>Full Benchmarks: Ablation vs. m7 / Lasagna / DINOvol / Emb16, Scroll Unrolling, Spec & Honest Limits</b></summary>

#### Controlled Ablation on Held-Out Public `ATLAS-15k` (`N=110`, `eval_cubes.py`, VOI in nats)

Evaluated on `110` held-out public multi-sheet cubes (`79 PHerc1447 + 18 PHerc0846A + 13 PHerc0211`, calibrated on a separate `dev` split) using exact CREMI foreground `(gt >= 0) & (pred > 0)` (VOI in nats; multiply by `1.443` for `log2` bits), sorted worst → best VOI:

| Method | FG Cov | `N=110` ARI ↑ | `N=110` VOI (nats) ↓ | `N=110` Merge ↓ | `Dense-40` VOI ↓ |
|---|---:|---:|---:|---:|---:|
| `scrollprize/surface_m7_nnunet` (`192³` + 8× TTA, `@0.15`) | `0.41` | `0.694` | `0.362` | `0.346` | `0.340` |
| `scrollprize/lasagna` (`model_current.pt`, `cos` CC) | `0.36` | `0.804` | `0.289` | `0.251` | `0.363` |
| `AtlasMiniH` 3D CC (`@0.35`) | `0.49` | `0.859` | `0.170` | `0.157` | `0.198` |
| ↳ `+ DINOvol /8` ViT (zero-shot) + Mutex | `0.49` | `0.882` | `0.182` | `0.092` | `0.207` |
| ↳ `+ scrollprize/surface_m7_nnunet` dec feats + Mutex | `0.49` | `0.874` | `0.174` | `0.132` | `0.190` |
| ↳ `+ scrollprize/lasagna` features + Mutex | `0.49` | `0.859` | `0.170` | `0.157` | `0.198` |
| ↳ `+ DINOvol /1` skip (zero-shot) + Mutex | `0.49` | `0.861` | `0.168` | `0.155` | `0.193` |
| `scrollprize/surface_m7_nnunet` (`192³` + 8× TTA, `@0.50`) | `0.30` | `0.910` | `0.125` | `0.088` | `0.109` |
| `scrollprize/surface_m7_nnunet` (`128³` + 8× TTA, `@0.50`) | `0.23` | `0.916` | `0.103` | `0.031` | `0.080` |
| `AtlasMiniH` 3D CC (`@0.50`) | `0.38` | `0.936` | `0.089` | `0.069` | `0.114` |
| `Atlas-Emb16` (40k views, 16-d learned) + Mutex | `0.49` | `0.960` | `0.081` | `0.023` | `0.102` |
| **`Atlas-Aff18` (40k views, single-pass) + Full-3D Mutex** | **`0.49`** | **`0.967`** | **`0.057`** | **`0.016`** | **`0.072`** |

**Key findings:**
- **Pairwise affinities vs. compute-matched 16-d learned embeddings (`Atlas-Emb16`, same `AtlasMiniH` backbone, `ATLAS-15k` cubes, `40k` views, EMA):** `Atlas-Aff18` cuts VOI by **`~30%`** on `N=110` (`0.057` vs `0.081`, paired bootstrap 95% CI `[0.0064, 0.0429]`) and `Dense-40` (`0.072` vs `0.102`), winning across all 3 test scrolls and both inside (`0.071` vs `0.108`) and outside (`0.050` vs `0.069`) the `val[:250]` EMA split. Fine-tuning the surface band alone takes plain 3D CC (`@0.35`) from `0.170 → 0.130`, and adding 18-ch affinities + Mutex cuts it to `0.057`. (Removing the 9 extra 3D/long-range edges drops `Atlas-Aff18` to `ARI 0.927`.)
- **Cross-tile seam consistency:** Shifting a `96³` crop by `32 vx` dropped `Atlas-Emb16`'s raw embedding cosine on the exact same overlap voxels to `0.37` (`0.45 → 0.37` between steps `1,667` and `3,334`), confirming embeddings rotate across tiles and cannot be directly Hann-blended. Even converting embeddings to affinities per tile first (valid interior offsets only) remained noisier on longer offsets (`0.094` vs `0.062` MAE; `0.049` vs `0.039` overall) than direct `Atlas-Aff18`.
- **vs. `m7` (`scrollprize/surface_m7_nnunet`, official `CTNormalization` + 8-flip TTA):** Single-pass `Atlas-Aff18 + Mutex` gets **`~2×` lower VOI** than 8-flip `m7 @0.50` (`0.057` vs `0.103–0.125`) with much higher coverage (`0.49` vs `0.23–0.30`) and `8×` fewer forward passes. Lowering `m7` to `@0.15` (`0.41` cov) causes heavy merges (`0.346`), while tightening Atlas to `@0.65` (`~0.25` cov) still keeps Atlas `~2×` lower VOI (`0.046–0.052`). By scroll (at `~0.25` cov): `m7` and Atlas tie on `PHerc0139` (`0.050` vs `0.057`), then diverge on `PHerc0846A` (`0.345` vs `0.035`), `PHerc0211` (`0.114` vs `0.077`), and `PHerc1447` (`0.077` vs `0.051`). *(Fair caveat: `m7` was trained on `Dataset100_VesuviusSurface` rather than `ATLAS-15k` recto bands.)*
- **vs. zero-shot `lasagna` & `DINOvol`:** `scrollprize/lasagna`'s periodic cosine & normal channels repeat on neighboring parallel sheets (great for winding fitting, not splitting touching sheets); zero-shot `DINOvol /1 & /8` did not improve VOI over plain CC at matched `0.49` coverage.

#### Real 3D Scroll Unrolling (4 Public Scrolls)

| Public Scroll ROI | Method | Clean Area (`cm²`) ↑ | Hairpin Rate ↓ | Frozen `Reader V4` `p995` ↑ | `V4 > 0.5` Ink Area ↑ | CPU Solve* |
|---|---|---:|---:|---:|---:|---:|
| **`Scroll 1` Core** (`128×512×512`, **unseen scroll**) | `AtlasMiniH` (2D CC+GASP) | `1.521` | `61.2%` | `0.773` | `6.5%` | `1.38 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`1.856` (+22%)** | **`25.8%` (2.4× less)** | **`0.910`** | **`33.5%` (5.2×)** | `1.94 s` |
| **`Scroll 1` Tall Core** (`512³`, **unseen scroll**) | `AtlasMiniH` → **`Atlas-Aff18`** | `3.49` → **`6.52` (+87%)** | — | — | — | — |
| **`PHerc0846A` S-Fold** (`128×512×640`, novel ROI) | `AtlasMiniH` (2D CC+GASP) | `1.624` | `74.1%` | `0.330` | `0.0%` | `1.87 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`2.101` (+29%)** | **`60.5%`** | **`0.528`** | **`2.1%`** | `2.18 s` |
| **`PHerc1447` Hard Crush** (`128×512×512`, novel ROI) | `AtlasMiniH` (2D CC+GASP) | `0.322` | `80.0%` | `0.362` | `0.0%` | `1.12 s` |
| | **`Atlas-Aff18 + 11-XY Mutex + GASP`** | **`0.481` (+49%)** | `77.8%` | **`0.684`** | **`16.6%`** | `1.20 s` |
| **`PHerc1447` Tall Crush** (`384×512×512`, novel ROI) | `AtlasMiniH` → **`Atlas-Aff18`** | `0.20` → **`1.18` (5.9×)** | — | — | — | — |

#### Large-Area Blind Unrolling → Readable Greek Pages (`layer_separator_3d` + `sheet_unroller`)

| Public Scroll ROI | Wraps Improved† | Page Coverage ↑ | Hairpin Slices ↓ | `Reader V4` `p995` ↑ | Ink Area (`V4 > 0.5`) ↑ | CPU Solve* |
|---|---:|---:|---:|---:|---:|---:|
| **`Scroll 1` Wide** (`3072×768×2560`, **unseen** `78 keV`) | **`13 / 13` (100%)** | `24.4% -> 75.1%` (#00) | `23 -> 2` (`11.5×`, #03) | `0.59 -> 0.91` (#08) | `0.003 -> 0.171 cm²` (`53×` #08; `25×` #02 `ΟΥΤΕ`) | `310.1 s` (1-core) |
| **`Scroll 1`** (`2048×512×1536`, **unseen** `78 keV`) | **`13 / 14`** | `17.5% -> 57.9%` (`3.3×`, #00) | `21 -> 4` (#04) | `0.33 -> 0.87` (#04) | `0.041 -> 0.169 cm²` (`4.1×`, #00) | `84.2 s` |
| **`PHerc0211`** (`1280×704×1152`, novel ROI `113 keV`) | **`13 / 14`** | **`49.0% -> 97.0%`** (#01) | **`1 -> 0`** (#01) | `0.40 -> 0.78` (#13) | `0.034 -> 0.082 cm²` (`2.4×`, #01; `17×` #00) | `40.4 s` |

*\*CPU Solve measures Mutex Watershed + Normal-Bundle GASP on CPU (excluding GPU inference). †"Wraps Improved" counts matched wraps achieving higher clean unrolled area and/or lower hairpin rate vs our `AtlasMiniH` 2D CC+GASP baseline (not a tracer published by Qual).*

#### Scroll-Overlap Disclosure, 18-Channel Spec & Honest Limits
- **Scroll overlap:** **`Scroll 1 / PHercParis4` (`78 keV`) is strictly unseen** (`0` patches in `ATLAS-15k` and `0` training cubes). `PHerc0211` (`57`), `PHerc0846A` (`430`), and `PHerc1447` (`868`) appear elsewhere in `ATLAS-15k`, while all benchmark ROIs above are spatially disjoint (`0` overlapping training cubes, `3,000–7,000+` vx away in Z). All 170 `dev60`/`N=110` cubes are excluded from training (`34/110` overlapped the `val[:250]` EMA selection split).
- **18-channel layout (`0` = different sheets, `1` = same sheet):** `ch 0..2` attractive `(0,0,1),(0,1,0),(1,0,0)`; `ch 3..4, 6..9` core XY repulsive `(0,0,2),(0,2,0),(0,0,4),(0,4,0),(0,3,3),(0,3,-3)`; `ch 5, 10..17` extra 3D Z & long-range repulsive `(2,0,0),(4,0,0),(2,0,3),(0,0,8),(0,8,0),(0,6,6),(0,6,-6),(8,0,0),(0,4,-7)`.
- **Split vs. merge:** Higher `VOI_split` (`0.041` vs `0.012` at `@0.35`) in exchange for `10×` lower `VOI_merge` (`0.016` vs `0.157`).
- **Runtime & calibration:** `~0.23 s`/cube is typical for sparse papyrus CT cubes (dense random affinities take longer); `rep_boost=-2` is calibrated for `Atlas-Aff18` (tune on val data for other models).
- **Geometry scope:** `sheet_unroller` is a local near-cylindrical open-arc ROI unroller (not closed `360°` rings or strong cones); pass `UnrollConfig(scroll_center_xy=(cx, cy))` for consistent recto/verso orientation across scroll quadrants. Wide cracks (`>5 vx`) intentionally split fragments; zero-gap pinches below `~9 µm` can still bridge locally.

</details>

---

## 2. Air-Gap Surface Snap (`fix_airgaps`)

**The problem:** Unwrapped `.tifxyz` surfaces often drift 4–12 voxels off the papyrus into empty air voids, hiding Greek ink. Naive per-pixel snapping across tight multi-wrap gaps creates steep `dz` cliffs that shear 17-slice 3D ink detectors and smudge the background.

**Our fix:** `vesuvius-fix-airgaps` runs a fast `<0.5 s` offline CPU geometry & PR #2686 (`±10%` scale) check, and non-destructively snaps off-band air-gap pockets back onto the **same** papyrus sheet using three safeguards: (1) a single-lobe non-valley corridor, (2) an opposite-wrap cliff guard, and (3) multiscale soft slope-limited diffusion (`--max-slope 0.10`) so smooth papyrus stays untouched and thin cracks never bridge.

**Headline results (real unmodified public `.tifxyz` pages, zero synthetic drift):**
- Cuts off-band void (`band < 0.20`) **`3.3×–6.3×`** across wide `1.5–2.0 cm` Greek pages in `~15–30 s` on one GPU.
- Improves frozen `Reader V4` in-gap ink across all 3 pages — strengthening **`Π`** and **`...Κ Ν Τ`** on unseen `Scroll 1` (`5.4×` more ink revealed than erased, cleaner background `0.344 → 0.338`), completing **`Μ`** and unveiling **`Π`** on `PHerc0211` (`1,909` newly revealed vs `0` erased, `98.8%` same-sheet), and sharpening upright **`...Υ Ρ Ε Ι Ν`** (`0.332 → 0.328` bg).
- Stacks cleanly on `sheet_unroller` output to clear residual drift (`0.40% → 0.00%` void, `0.00%` sheet-jump).

![Automatic Air-Gap Repair Across Unwrapped Public Scrolls](docs/images/hero_2_fix_airgaps.png)

```bash
# Fast offline geometry & PR #2686 +-10% metadata scale check (CPU only, <0.5s, zero writes)
vesuvius-fix-airgaps path/to/surface.tifxyz --check-only

# Non-destructive air-gap surface snap (writes strictly to <out-dir>/repaired_tifxyz)
vesuvius-fix-airgaps path/to/surface.tifxyz --zarr path/or/s3/volume.zarr \
    --atlas-dir ./atlas-mini-h --fix --out-dir path/to/out --voxel-um 9.362 --max-slope 0.10
```

<details>
<summary><b>Python API</b></summary>

```python
from vesuvius_surface_toolkit import (
    CorridorConfig, compute_non_valley_corridor, g3_hv_corridor_refine, smooth_dz_slope_limited,
)

cfg = CorridorConfig(max_off=8, valley_thr=0.20, voxel_um=7.91, max_slope=0.10)
dz_atlas, dz_lo, dz_hi = compute_non_valley_corridor(band_stack, config=cfg)
dz_raw, hv_span = g3_hv_corridor_refine(ct_stack, dz_atlas, dz_lo, dz_hi, config=cfg)
dz_final = smooth_dz_slope_limited(dz_raw, config=cfg, vx_per_px=1.0)
```

</details>

<details>
<summary><b>Full 3-Scroll Validation Table, Technical Details & Honest Limits</b></summary>

#### Validation Across Unmodified Public Scrolls (Zero Synthetic Drift, Native `1.0 vx/px`)

| Public Community Scroll Page | Off-Band Void (`band < 0.20`) ↓ | Peak / In-Gap `Reader V4` `p99.5` ↑ | Background `p75` | Downstream `Reader V4` (`±8 vx` slab) Note |
|---|---:|---:|---:|---|
| **`Scroll 1 / PHercParis4`** (`s5753`, unseen `78 keV`, `1.84×1.84 cm`, `--max-off 12 --max-slope 0.10`) | `58.5% -> 17.4%` (**3.4× less**) | `0.933 -> 0.935` (`in-gap 0.922 -> 0.931`) | **`0.344 -> 0.338`** | 3 Greek lines: **`5.4×`** more newly revealed (`pb<0.40→pa≥0.65`) than erased (`25,389` vs `4,678` px) |
| **`PHerc0211-hx5`** (`W5`, `113 keV`, `1.55×1.55 cm`, `--max-off 12 --max-slope 0.10`) | `25.2% -> 4.0%` (**6.3× less**, `98.8%` same-sheet) | **`0.761 -> 0.782`** (`in-gap 0.776 -> 0.793`) | `0.344 -> 0.351` | Deep `~8–12 vx` vertical tear: **`1,909` newly revealed vs `0` erased** (`33.5×` net gain/loss at `|Δ|≥0.15`); completes `Μ` + reveals `Π` |
| **`PHerc0211-hx5`** (`W5`, full `3.2×3.2 cm`, `--max-off 12 --max-slope 0`, top hero Part B) | `34.6% -> 0.3%` (**111× less**, `99.8%` same-sheet) | — | — | Pure geometric snap (`--max-slope 0`, before multiscale slope smoothing) |
| **`Scroll 1 / PHercParis4`** (`s5753`, unseen `78 keV`, `1.98×1.98 cm`, `--max-off 12 --max-slope 0.10`) | `58.6% -> 17.9%` (**3.3× less**) | `0.930 -> 0.930` (`in-gap 0.920 -> 0.929`) | **`0.332 -> 0.328`** | Upright `...Υ Ρ Ε Ι Ν` sharpened cleanly across `2.0 × 2.0 cm` |
| **`PHerc0846A-hx5`** (Intact `B2`, `1.06×1.06 cm`, `--max-off 12 --max-slope 0`) | `40.7% -> 0.1%` (**407× less**, at hole floor) | `0.773 -> 0.767` (`in-gap 0.711 -> 0.728`) | — | Pure geometric CT surface snap (`99.6%` same-sheet) |

**Safeguard & limit notes:**
- `band < 0.20` and `Reader V4` rows are measured on the native `1.0 vx/px` surface stack (before resampling onto a coarse `16–20 vx` `.tifxyz` grid); every ink claim is scored independently by frozen external **`Reader V4`** (`DomRusso2/reader-v4`).
- Opposite-wrap cliff guard uses a `σ = 350 µm` spatial preference with a `±1.5 vx` on-sheet deadzone (preserving benign single-sheet blisters while keeping holes at `0.0`); multiscale (`4× → 2× → 1×`) excess-slope diffusion enforces `den_c > 0.99` coarse hole masking so 1–3 px cracks never bridge.
- Keep `--max-off` at or below half the local wrap spacing (`--max-off 4..5` in tight multi-wrap cores; default `8`, or `12` in deep single-sided canyons). Pockets wider than `~0.35 mm` where `--max-off` exceeds half the inter-wrap spacing can still snap onto an adjacent wrap.
- `--max-slope 0.10` is a soft multiscale diffuser (keep enabled for 3D ink detectors; set `--max-slope 0` for pure geometric audits).

</details>

---

## 3. Before/After Ink Change Maps (`vesuvius-ink-diff`)

A pure-CPU utility (`<0.5 s`, zero GPU) to inspect any surface repair, unrolling method, or ink model change:
- **Signed Red/Green diff maps:** see immediately where ink probability rose (**green**) vs. dropped (**red**).
- **Physical-micron hotspot ranking:** clusters ink gains in microns (scale-invariant across `4–20 µm` scans) and optionally checks geometric causality against a `--dz-map`.

```bash
vesuvius-ink-diff before_ink.png after_ink.png \
    --black-on-white --voxel-um 9.362 --top-k 5 --out-dir ./ink_diff_out
```

<details>
<summary><b>Python API</b></summary>

```python
from vesuvius_surface_toolkit import InkDiffConfig, annotate_hotspots_rgb, find_unveiled_ink_hotspots, load_ink_map, render_ink_diff_rgb

cfg = InkDiffConfig(voxel_um=9.362, cluster_gap_um=200.0)
before = load_ink_map("before_ink.png", black_on_white=True)
after = load_ink_map("after_ink.png", black_on_white=True)
diff_rgb = render_ink_diff_rgb(before, after, config=cfg)
report = find_unveiled_ink_hotspots(before, after, config=cfg, top_k=5)
annotated_rgb = annotate_hotspots_rgb(diff_rgb, report["hotspots"])
```

</details>

---

<details>
<summary><b>Running Tests (CI & Self-Tests)</b></summary>

```bash
bash csrc/build_layer_separator_3d.sh --test
pytest -v -W error::RuntimeWarning tests/test_toolkit_cpu.py
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.layer_separator_3d --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.sheet_unroller --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.auto_enhance --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.ink_diff --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.benchmarks.bench_external_tifxyz --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.train_aff18 --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.eval_cubes --self-test
```

</details>
