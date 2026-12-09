# `vesuvius-surface-kit`

[![CI](https://github.com/fayrose/vesuvius-surface-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/fayrose/vesuvius-surface-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Weights v1.1 (MIT): Hugging Face](https://img.shields.io/badge/Hugging%20Face-larlyssa%2Fvesuvius--clean--aff18--open%20(MIT)-yellow.svg)](https://huggingface.co/larlyssa/vesuvius-clean-aff18-open)

**Pure-MIT 3D sheet-geometry weights and surface tools to separate crushed papyrus wraps in X-ray CT scans and repair `.tifxyz` surface drift so hidden Ancient Greek ink becomes readable.**

Two geometric problems still hide large amounts of text in virtually unwrapped Herculaneum scrolls:
1. **Glued papyrus layers:** tightly crushed wraps touch in the CT scan, causing tracers to fuse neighboring sheets into tangled blobs or hairpin loops.
2. **Air-gap surface drift:** unwrapped `.tifxyz` surfaces wander off the papyrus into empty air gaps, blurring fibers and erasing letters.

`vesuvius-surface-kit` ships **`Clean-Aff18-Open v1.1`** (`26.8M` params, `107 MB` pure `safetensors`, zero external repo clones) alongside a zero-dependency C++17 Full-3D Mutex Watershed solver (`layer_separator_3d`), isometric `.tifxyz` unroller (`sheet_unroller`), automatic air-gap surface snapper (`fix_airgaps`), and pure-CPU ink change mapper (`ink_diff`).

![Clean-Aff18-Open v1.1 3D Sheet Geometry and Layer Separation](docs/images/hero_clean_aff18_open_v1_1.png)

### 5-Line Drop-In Quickstart (Zero External Clones)

```bash
pip install git+https://github.com/fayrose/vesuvius-surface-kit.git huggingface-hub
```
```python
import tifffile
from vesuvius_surface_toolkit import predict_crop, save_preview_png

ct_u8 = tifffile.imread("ct_crop.tif")           # raw uint8 [0..255], any (D, H, W) <= 256^3
band_prob, normals, aff18 = predict_crop(ct_u8)  # auto-downloads 107 MB MIT safetensors (~0.15s/256^3 A100)
save_preview_png(ct_u8, band_prob, normals, "preview.png")  # optional Raw CT | Clean Sheet Overlay + White Normal Arrows PNG
```

> **`$150k` 3D Ink Prize Compliance Checklist (`Clean-Aff18-Open v1.1`):**
> - [x] **0% GP2027 data** — neither top-1/3 Z nor bottom-2/3 Z of any GP2027 reserved scroll
> - [x] **0% `ATLAS-15k` & 0% `AtlasMiniH`** — initialized from official ScrollPrize DINOvol `305k` (`scrollprize/dinovol_ps8_9.6um_101626`)
> - [x] **0% learned-tracer meshes** — zero `surface_m7`, `lasagna`, `s1_banner`, `auto_grown`, or `z_dbg_gen` cubes
> - [x] **`<= 256³` single-crop inference** — runs purely inside one local CT crop with zero external segmentation
> - [x] **Pure-MIT code & `safetensors` weights** (`107 MB`, zero pickle; see [`PROVENANCE.md`](PROVENANCE.md) for DINOvol `101626` HF tag note)
> - [x] **Full audit trail & open-bucket scripts** — [`PROVENANCE.md`](PROVENANCE.md), [`provenance.json`](provenance.json), dataset-builder & cleaned DDP trainer included

---

## What's Included

| Tool | Problem It Solves | Key Result |
|---|---|---|
| **1. `Clean-Aff18-Open v1.1`** (`predict_crop`, `predict_volume`) — **NEW (MIT)** | GP2027-free, zero-`ATLAS-15k` 3D geometry model (`band_prob`, `normals`, `aff18`) with zero external clones | **`0.765` vox** unseen `113 keV` scroll GT median surface error (`-14.0%` vs null `0.890`, matching legacy `ATLAS-15k` `0.773`); `med\|cos\| = 0.9912` (legacy `0.995`); **`void_band = 0.0052`**; `~0.15 s` / `256³` (A100) |
| **2. 3D Sheet Separation & Unrolling** (`layer_separator_3d`, `sheet_unroller`) | Crushed papyrus wraps touch and fuse into unreadable tangles | Zero-dep C++17 Full-3D Mutex Watershed (`~0.23 s` / `128³` CPU); **10× fewer glued-sheet merges** than 3D CC at matched coverage; **8×–53× more ink area** unrolled on unseen `Scroll 1` |
| **3. Air-Gap Surface Snap** (`fix_airgaps`) | Existing `.tifxyz` meshes drift off the papyrus into dark voids | **3.3×–6.3× less off-sheet void** on real community pages (`~15–30 s`/GPU); reveals missing letters verified by frozen `Reader V4` |
| **4. Ink Change Maps** (`ink_diff`) | Hard to tell if a surface or model tweak revealed real ink or noise | Pure-CPU Red/Green ink diff maps + physical-micron hotspot ranking (`<0.5 s`) |

> **License boundary:** All code in this repo and [`larlyssa/vesuvius-clean-aff18-open`](https://huggingface.co/larlyssa/vesuvius-clean-aff18-open) v1.1 weights are **MIT** (see [`PROVENANCE.md`](PROVENANCE.md) for the upstream DINOvol `101626` HF license-tag note). Legacy v1.0 [`larlyssa/vesuvius-atlas-aff18`](https://huggingface.co/larlyssa/vesuvius-atlas-aff18) weights (`ATLAS-15k` / `AtlasMiniH`) remain separately hosted under **CC BY-NC 4.0**.

---

## 1. `Clean-Aff18-Open v1.1`: Geometry Benchmarks & Provenance

For volumes larger than `256³`, `predict_crop(ct_u8)` (or `predict_volume(ct_u8, tile_size=128, stride=96)`) runs Hann-blended overlapping tiles with hemisphere-aligned unsigned normal blending.

### Geometry-Only Benchmarks (Held-Out Public Scrolls, `0` Eval Train Cubes)

| Metric | Shuffled-Offset Null | Legacy `ATLAS-15k` (`CC BY-NC`) | **`Clean-Aff18-Open v1.1` (MIT)** |
|---|---:|---:|---:|
| **Unseen `113 keV` Scroll GT Median Surface Error (vox) ↓** | `0.890` | `0.773` | **`0.765`** (`-14.0%` vs null; matches `ATLAS-15k`) |
| **Unseen `113 keV` Scroll GT Normal `med\|cos\|` ↑** | — | **`0.995`** | `0.9912` |
| **`PHerc1667` Mid-Sheet Normal `\|cos\|` ↑** | — | — | **`0.9908`** |
| **Branch B Unlabeled `113/116 keV` ST Normal `\|cos\|` ↑** | — | — | **`0.9904`** |
| **Air-Void `band_prob` (`void_band`) ↓** | — | `0.0471` (`PHerc0813` crop) | **`0.0052`** mean (`0.0058` on `PHerc0813` — **8.1× cleaner**) |
| **18-ch Same-Sheet Affinity Margin (`same - diff`) ↑** | — | — | **`0.7395`** (`same = 0.9226`, `diff = 0.1831`) |
| **Params / Size / Latency (`256³`, A100)** | — | `66.0M` · `270 MB` | **`26.8M` · `107 MB` · `~0.15 s`** |

**Honest scope:** `n_unit` is supervised on **both** `113/116 keV` scrolls (Branch B classical 3D Structure Tensor + Branch A2) and `PHerc1667` (Branch A1), whereas `band_prob`, `gap_prob`, and `aff18` are supervised strictly by **Branch A** (`PHerc1667` + pre-GP2027 `PHerc0009B`, 50/50 scroll-balanced). On unseen `113 keV` compressed cores, short-range (`r=2,4`) repulsion can be softer and compressed bundles can partially merge; tune `LayerSeparatorConfig(band_thr, rep_boost)` on a validation crop for new scan geometries.

<details>
<summary><b>Auditable Open-Bucket Lineage (`2,659` Cubes — Full Table in <code>PROVENANCE.md</code> &amp; <code>provenance.json</code>)</b></summary>

| Component | Exact Open Source | Train / Val Cubes | Compliance Verification |
|---|---|---:|---|
| **Pretrained Backbone** | ScrollPrize DINOvol `scrollprize/dinovol_ps8_9.6um_101626` (`teacher_305k.pt`) | — | **0% `AtlasMiniH`** *(MIT inferred from ScrollPrize `dinovol`; see [`PROVENANCE.md`](PROVENANCE.md))* |
| **Branch A1 (`50%` A)** | `scrollprize/datasets/pherc1667-two-faced` (Dec 6 release, 18 turns, `PHerc1667` L2 `9.596 µm`) | `652` / `60` | **0% GP2027 · 0% learned tracer** |
| **Branch A2 (`50%` A)** | 3 pre-GP2027 `PHerc0009B` segments (`20250510172639`, `20250510172804`, `20250511200236`, timestamped `2025-05-10..11`, `.obj` warp onto `8.64 µm 116 keV`) | `690` / `60` | **Pre-GP2027 segments (`2025-05-10..11`) · 0% learned tracer** |
| **Branch B (Unlabeled CT)** | Raw non-GP2027 native `113/116 keV` CT (`PHerc0009B` 156/2, `PHerc0139` 311, `PHerc0500P2` 139, `PHerc0814` 448, `PHerc0841` 98/43) | `1,152` / `45` | **ZERO `.tifxyz` · Classical 3D Structure Tensor only (`w_aff_same_st = 0.0`)** |
| **Hard Exclusions** | GP2027 reserved scrolls (top-1/3 & bottom-2/3 Z), `ATLAS-15k`, `AtlasMiniH`, `surface_m7`/`lasagna`/`s1_banner`/`auto_grown`/`z_dbg_gen`, held-out scrolls (`PHerc0172`, `PHerc0211`, `PHerc0306B`, `PHerc0343`, `PHerc0343P`, `PHerc0813`, `PHerc1218`, `PHercMAN5`) | **`0` / `0`** | **Verified `0` cubes (`margin >= 64` vox AABB & train/val disjointness)** |

</details>

---

## 2. Separating Glued Papyrus Layers (`layer_separator_3d` + `sheet_unroller`)

Multi-scale 3D affinity models (`Clean-Aff18-Open v1.1` MIT or legacy `Atlas-Aff18`) predict **18 local pairwise links** per voxel (`3` attractive along the same sheet + `15` medium/long-range `2–8` voxel repulsive links pushing adjacent wraps apart). Our zero-dependency C++17 Full-3D Mutex Watershed solver turns those affinities into separated individual sheets in **`~0.23 s` per `128³` cube on CPU**, and `sheet_unroller` exports isometric `.tifxyz` pages.

![Separating Crushed Papyrus Layers in 3D X-Ray Scans](docs/images/hero_1_layer_separation.png)

![Blind 3D Unrolling Through Crushed Papyrus to Readable Ancient Greek](docs/images/hero_1b_unrolled_greek_pages.png)

<details>
<summary><b>v1.0 Controlled Multi-Model Ablation (`N=110` Public `ATLAS-15k` Cubes &amp; 4-Scroll Blind Unrolling)</b></summary>

Evaluated on `110` held-out public `ATLAS-15k` multi-sheet cubes (`79 PHerc1447`, `18 PHerc0846A`, `13 PHerc0211`, calibrated on a separate dev split) using `vesuvius-eval-cubes` (VOI in nats, lower is better):

| Method | Cov | `N=110` ARI ↑ | `N=110` VOI ↓ | Merge Error ↓ | Dense-40 VOI ↓ |
|---|---:|---:|---:|---:|---:|
| `scrollprize/surface_m7_nnunet` (`192³` + 8× TTA, `@0.15`) | `0.41` | `0.694` | `0.362` | `0.346` | `0.340` |
| `scrollprize/lasagna` (`model_current.pt`, `cos` CC) | `0.36` | `0.804` | `0.289` | `0.251` | `0.363` |
| `AtlasMiniH` 3D CC (`@0.35`) | `0.49` | `0.859` | `0.170` | `0.157` | `0.198` |
| `scrollprize/surface_m7_nnunet` (`128³` + 8× TTA, `@0.50`) | `0.23` | `0.916` | `0.103` | `0.031` | `0.080` |
| `AtlasMiniH` 3D CC (`@0.50`) | `0.38` | `0.936` | `0.089` | `0.069` | `0.114` |
| `Atlas-Emb16` (40k views, learned 16-d embeddings) + Mutex | `0.49` | `0.960` | `0.081` | `0.023` | `0.102` |
| **`Atlas-Aff18` (40k views, single-pass) + Full-3D Mutex** | **`0.49`** | **`0.967`** | **`0.057`** | **`0.016`** | **`0.072`** |

Blind 3D scroll unrolling from raw CT with zero manual seeds (vs `AtlasMiniH` 2D CC+GASP; ink scored by frozen external **`Reader V4`**, `DomRusso2/reader-v4`):

| Public Scroll ROI | Wraps / Clean Area ↑ | Hairpins ↓ | `Reader V4` Peak ↑ | Readable Ink Area (`V4 > 0.5`) ↑ | CPU Solve* |
|---|---|---:|---:|---:|---:|
| **`Scroll 1` Wide** (`3072×768×2560`, **strictly unseen** `78 keV`) | **`13/13` improved** (page cov `24% → 75%`) | `23 → 2` (`11.5×`) | `0.59 → 0.91` | `0.003 → 0.171 cm²` (`53×`; `25×` `ΟΥΤΕ`) | `310 s` (1-core) |
| **`Scroll 1` Core** (`128×512×512`, **strictly unseen** `78 keV`) | `1.52 → 1.86 cm²` (`+22%`; Tall `512³`: `+87%`) | `61% → 26%` | `0.77 → 0.91` | `6.5% → 33.5%` (`5.2×`) | `1.9 s` |
| **`PHerc0211`** (`1280×704×1152`, novel ROI `113 keV`) | **`13/14` improved** (page cov `49% → 97%`) | `1 → 0` | `0.40 → 0.78` | `0.034 → 0.082 cm²` (`2.4×`; `17×` #00) | `40 s` |
| **`PHerc0846A` S-Fold** (`128×512×640`, novel ROI) | `1.62 → 2.10 cm²` (`+29%`) | `74% → 61%` | `0.33 → 0.53` | `0.0% → 2.1%` | `2.2 s` |
| **`PHerc1447` Hard Crush** (`128×512×512`, novel ROI) | `0.32 → 0.48 cm²` (`+49%`; Tall: **`5.9×`**) | `80% → 78%` | `0.36 → 0.68` | `0.0% → 16.6%` | `1.2 s` |

</details>

---

## 3. Fixing Air-Gap Surface Drift (`fix_airgaps`)

`vesuvius-fix-airgaps` runs a `<0.5 s` pure-CPU geometry & metadata scale check (matching `ScrollPrize/villa` PR #2686's `±10%` guard), then non-destructively snaps drifted pockets back onto the **same** papyrus sheet using a single-lobe non-valley corridor, an opposite-wrap cliff guard, and multiscale (`4× → 2× → 1×`) slope-limited smoothing (`--max-slope 0.10`) so 17-slice ink detectors stay sharp.

![Automatic Air-Gap Repair Across Unwrapped Public Scrolls](docs/images/hero_2_fix_airgaps.png)

> **v1.2.1:** offset damping on dense meshes is several times faster than v1.2 with bit-identical output, and meshes wider than 4096 stored columns no longer crash. See [`CHANGELOG.md`](CHANGELOG.md).

![Two Complementary Surface Fixes: 3D Sheet Separation and Air-Gap Surface Snap](docs/images/hero_3_end_to_end_stacking.png)

| Public Community Page (Real Unmodified `.tifxyz`) | Off-Sheet Void (`band < 0.20`) ↓ | In-Gap `Reader V4` Ink ↑ | Background Noise (`p75`) | Visual / Ink Impact |
|---|---:|---:|---:|---|
| **`Scroll 1`** (`s5753`, unseen `78 keV`, `1.84×1.84 cm`) | `58.5% → 17.4%` (**3.4× less**) | `0.922 → 0.931` | **`0.344 → 0.338`** (cleaner) | **`5.4×`** more newly revealed ink than erased (`25,389` vs `4,678` px) |
| **`PHerc0211-hx5`** (`W5`, `113 keV`, `1.55×1.55 cm`) | `25.2% → 4.0%` (**6.3× less**, `98.8%` same-sheet) | **`0.776 → 0.793`** | `0.344 → 0.351` | **`1,909` newly revealed vs `0` erased** (`33.5×` net gain/loss) |
| **`Scroll 1`** (`s5753`, unseen `78 keV`, `1.98×1.98 cm`) | `58.6% → 17.9%` (**3.3× less**) | `0.920 → 0.929` | **`0.332 → 0.328`** (cleaner) | Sharpens upright `...Υ Ρ Ε Ι Ν` cleanly across `2.0 × 2.0 cm` |

---

## 4. Before/After Ink Change Maps (`vesuvius-ink-diff`)

Pure-CPU helper (`<0.5 s`, no GPU) to verify any surface repair, unrolling method, or model change via Red/Green change maps and physical-micron hotspot ranking (`--voxel-um`, `--dz-map`).

---

## Install, Usage & Technical Reference

<details>
<summary><b>Quick Install &amp; Offline Weights</b></summary>

```bash
git clone https://github.com/fayrose/vesuvius-surface-kit.git
cd vesuvius-surface-kit
pip install -e ".[hf]"

# Optional: compile zero-dependency C++17 3D layer separator + run C++ tests
bash csrc/build_layer_separator_3d.sh --test
```

`predict_crop(ct_u8)` auto-downloads `clean_aff18_open_v1_1.safetensors` (`107 MB`, pure MIT) from [`larlyssa/vesuvius-clean-aff18-open`](https://huggingface.co/larlyssa/vesuvius-clean-aff18-open) — no external repo clones, no `timm`/`einops`, and no 2.6 GB base download required.

```bash
# Offline setup
hf download larlyssa/vesuvius-clean-aff18-open clean_aff18_open_v1_1.safetensors --local-dir ./weights
export CLEAN_AFF18_OPEN_CKPT="$(pwd)/weights/clean_aff18_open_v1_1.safetensors"
export HF_HUB_OFFLINE=1
```

</details>

<details>
<summary><b>Python API Examples (`Clean-Aff18-Open v1.1`, Mutex Watershed, Air-Gap Snap &amp; Ink Diff)</b></summary>

```python
# 1. Clean-Aff18-Open v1.1 + C++17 3D Mutex Watershed
import tifffile
from vesuvius_surface_toolkit import (
    LayerSeparatorConfig, UnrollConfig, export_labels_to_tifxyz,
    load_layer_separator_3d, predict_crop, resolve_layer_separator_lib, separate_layers_3d,
)

ct_u8 = tifffile.imread("ct_crop.tif")  # raw uint8 [0..255], any (D, H, W) <= 256^3 (auto-tiles if >256^3)
band_prob, normals, aff18 = predict_crop(ct_u8)

lib = load_layer_separator_3d(resolve_layer_separator_lib())
labels_i32, n_sheets = separate_layers_3d(lib, band_prob, aff18, config=LayerSeparatorConfig())
exported = export_labels_to_tifxyz(labels_i32, "./tifxyz_sheets", config=UnrollConfig(voxel_um=9.362))
```

```python
# 2. Air-Gap Surface Snap
from vesuvius_surface_toolkit import (
    CorridorConfig, compute_non_valley_corridor, g3_hv_corridor_refine, smooth_dz_slope_limited,
)

cfg = CorridorConfig(max_off=8, valley_thr=0.20, voxel_um=7.91, max_slope=0.10)
dz_atlas, dz_lo, dz_hi = compute_non_valley_corridor(band_stack, config=cfg)
dz_raw, hv_span = g3_hv_corridor_refine(ct_stack, dz_atlas, dz_lo, dz_hi, config=cfg)
dz_final = smooth_dz_slope_limited(dz_raw, config=cfg, vx_per_px=1.0)
```

```python
# 3. Ink Change Maps & Hotspots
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

</details>

<details>
<summary><b>CLI Commands &amp; Open-Bucket Training Scripts</b></summary>

```bash
# Optional builder deps (`zarr`, `pyarrow`; also requires `aws` CLI on PATH)
pip install -e ".[train]"

# Build open-bucket dataset from public S3 Zarrs + pherc1667-two-faced parquet
python -m vesuvius_surface_toolkit.training.build_clean_aff18_open \
    --out-dir ./clean_aff18_open_cache \
    --two-faced-parquet ./pherc1667_two_faced.parquet

# Cleaned standalone MIT DDP trainer from scrollprize/dinovol_ps8_9.6um_101626 (teacher_305k.pt) -> safetensors
torchrun --nproc_per_node=8 -m vesuvius_surface_toolkit.training.train_clean_aff18_open \
    --manifest ./clean_aff18_open_cache/manifest_clean_aff18_open.json \
    --dinovol-ckpt ./weights/teacher_305k.pt \
    --out-dir ./runs/clean_aff18_open_v1_1 --steps 1200 --batch-per-gpu 6 --w-norm-st 0.5

# Offline .tifxyz geometry & PR #2686 +-10% metadata scale check (CPU only, <0.5s, zero writes)
vesuvius-fix-airgaps path/to/surface.tifxyz --check-only

# Signed Red/Green ink diff + hotspot ranking (pure CPU, <0.5s)
vesuvius-ink-diff before_ink.png after_ink.png --black-on-white --voxel-um 9.362 --top-k 5 --out-dir ./ink_diff_out
```

</details>

<details>
<summary><b>Technical Specs, 18-Channel Affinity Layout &amp; Honest Limits</b></summary>

- **Raw `uint8 [0..255]` CT convention:** Always pass raw `uint8 [0..255]` (or `uint16`, auto-scaled). Passing `[0..1]` or `[-1..1]` normalized floats raises a `ValueError` guard to prevent silent collapse.
- **18-channel affinity layout (`0` = different sheets, `1` = same sheet):** `ch 0..2` attractive `(0,0,1),(0,1,0),(1,0,0)`; `ch 3..4, 6..9` core XY repulsive `(0,0,2),(0,2,0),(0,0,4),(0,4,0),(0,3,3),(0,3,-3)`; `ch 5, 10..17` extra 3D Z & long-range repulsive `(2,0,0),(4,0,0),(2,0,3),(0,0,8),(0,8,0),(0,6,6),(0,6,-6),(8,0,0),(0,4,-7)`.
- **Unroller & air-gap scope:** `sheet_unroller` targets local near-cylindrical open-arc ROIs (wide cracks `>5 vx` intentionally split fragments; zero-gap pinches below `~9 µm` can still bridge locally). For `fix_airgaps`, keep `--max-off` at or below half the local wrap spacing and default `--max-slope 0.10` when feeding 17-slice ink models.

</details>

<details>
<summary><b>Running Tests (CI &amp; Self-Tests)</b></summary>

```bash
bash csrc/build_layer_separator_3d.sh --test
pytest -v -W error::RuntimeWarning tests/
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.models.clean_aff18_open --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.layer_separator_3d --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.sheet_unroller --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.auto_enhance --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.ink_diff --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.benchmarks.bench_external_tifxyz --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.train_aff18 --self-test
python -W error::RuntimeWarning -m vesuvius_surface_toolkit.eval_cubes --self-test
```

</details>
