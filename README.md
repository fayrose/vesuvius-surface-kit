# `vesuvius-surface-kit`

[![CI](https://github.com/fayrose/vesuvius-surface-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/fayrose/vesuvius-surface-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Weights: Hugging Face](https://img.shields.io/badge/Hugging%20Face-larlyssa%2Fvesuvius--atlas--aff18-yellow.svg)](https://huggingface.co/larlyssa/vesuvius-atlas-aff18)

**Open-source tools to unroll crushed 3D X-ray scans of ancient Herculaneum scrolls and repair surface drift so hidden Ancient Greek ink becomes readable.**

Two geometric problems still hide large amounts of text in virtually unwrapped scrolls:
1. **Glued papyrus layers:** tightly crushed wraps touch in the CT scan, causing tracers to fuse neighboring sheets into tangled blobs or hairpin loops.
2. **Air-gap surface drift:** unwrapped `.tifxyz` surfaces often wander off the papyrus into empty air gaps, blurring fibers and erasing letters.

`vesuvius-surface-kit` tackles both with MIT-licensed C++17/Python tools (plus optional separately hosted `CC BY-NC 4.0` weights). Every benchmark below uses **public, non-embargoed scrolls** (`Scroll 1 / PHercParis4`, `PHerc0211`, `PHerc0846A`, `PHerc1447`, and `ATLAS-15k`), real unmodified surfaces (zero synthetic drift), and an independent frozen ink reader (**`Reader V4`**, `DomRusso2/reader-v4`).

![Two Complementary Surface Fixes: 3D Sheet Separation and Air-Gap Surface Snap](docs/images/hero_3_end_to_end_stacking.png)

---

## What's Included

| Tool | Problem It Solves | Key Result |
|---|---|---|
| **1. 3D Sheet Separation & Unrolling** (`layer_separator_3d`, `sheet_unroller`) | Crushed papyrus wraps touch and fuse into unreadable tangles | **10× fewer glued-sheet merges** than `AtlasMiniH` 3D CC at matched coverage (`~0.23 s`/cube CPU); **~30% lower error** than compute-matched learned embeddings; **8×–53× more ink area** unrolled on unseen `Scroll 1` |
| **2. Air-Gap Surface Snap** (`fix_airgaps`) | Existing `.tifxyz` meshes drift off the papyrus into dark voids | **3.3×–6.3× less off-sheet void** on real community pages (`~15–30 s`/GPU); reveals missing letters and strengthens `Reader V4` ink across all 3 test pages |
| **3. Ink Change Maps** (`ink_diff`) | Hard to tell if a surface or model tweak revealed real ink or noise | Pure-CPU Red/Green ink diff maps + physical-micron hotspot ranking (`<0.5 s`) |

> **License boundary:** All code in this repository is **MIT**. The optional `Atlas-Aff18` model weights (fine-tuned from `Qualzz20/atlas-mini-h` on `Qualzz20/ATLAS-15k`) inherit **CC BY-NC 4.0** and are hosted separately on Hugging Face at [`larlyssa/vesuvius-atlas-aff18`](https://huggingface.co/larlyssa/vesuvius-atlas-aff18). The C++17 solver, `vesuvius-fix-airgaps --check-only`, and `vesuvius-ink-diff` run pure-CPU with MIT code only.

---

## 1. Separating Glued Papyrus Layers (`layer_separator_3d` + `sheet_unroller`)

**Why it's hard:** Standard surface models only predict *where papyrus is*. When two crushed layers touch by even a single voxel, standard 3D connected components glues them into one sheet—swallowing wraps into skinny 5–7% ribbons or folding into blurred hairpins right over Greek text.

**How our tool fixes it:** `Atlas-Aff18` (`66M` params, same `~2–3 GB` VRAM footprint as `AtlasMiniH`) predicts **18 local pairwise links** for every voxel: 3 short-range links that connect points along the same sheet, plus 15 medium/long-range links (`2–8` voxels away) that actively push neighboring wraps apart. Our zero-dependency C++17 3D Mutex Watershed solver turns those predictions into clean individual sheets in **`~0.23 s` per `128³` cube on CPU**, and `sheet_unroller` flattens them into `.tifxyz` pages.

![Separating Crushed Papyrus Layers in 3D X-Ray Scans](docs/images/hero_1_layer_separation.png)

![Blind 3D Unrolling Through Crushed Papyrus to Readable Ancient Greek](docs/images/hero_1b_unrolled_greek_pages.png)

### Benchmark: Head-to-Head Model Comparison (`N=110` Held-Out Public Cubes)

Evaluated on `110` held-out public `ATLAS-15k` multi-sheet cubes (`79 PHerc1447`, `18 PHerc0846A`, `13 PHerc0211`, calibrated on a separate dev split) using `vesuvius-eval-cubes`. Sorted worst → best error (**Cov** = fraction of ground-truth sheet voxels kept; **ARI** = sheet accuracy, higher is better; **VOI** = merge + split error in nats, lower is better; **Dense-40** = 40 most tightly packed cubes):

| Method | Cov | `N=110` ARI ↑ | `N=110` VOI ↓ | Merge Error ↓ | Dense-40 VOI ↓ |
|---|---:|---:|---:|---:|---:|
| `scrollprize/surface_m7_nnunet` (`192³` + 8× TTA, `@0.15`) | `0.41` | `0.694` | `0.362` | `0.346` | `0.340` |
| `scrollprize/lasagna` (`model_current.pt`, `cos` CC) | `0.36` | `0.804` | `0.289` | `0.251` | `0.363` |
| `AtlasMiniH` 3D CC (`@0.35`) | `0.49` | `0.859` | `0.170` | `0.157` | `0.198` |
| ↳ `+ DINOvol /8` ViT features (zero-shot) + Mutex | `0.49` | `0.882` | `0.182` | `0.092` | `0.207` |
| ↳ `+ m7` decoder features (zero-shot) + Mutex | `0.49` | `0.874` | `0.174` | `0.132` | `0.190` |
| ↳ `+ lasagna` features (zero-shot) + Mutex | `0.49` | `0.859` | `0.170` | `0.157` | `0.198` |
| ↳ `+ DINOvol /1` skip features (zero-shot) + Mutex | `0.49` | `0.861` | `0.168` | `0.155` | `0.193` |
| `scrollprize/surface_m7_nnunet` (`192³` + 8× TTA, `@0.50`) | `0.30` | `0.910` | `0.125` | `0.088` | `0.109` |
| `scrollprize/surface_m7_nnunet` (`128³` + 8× TTA, `@0.50`) | `0.23` | `0.916` | `0.103` | `0.031` | `0.080` |
| `AtlasMiniH` 3D CC (`@0.50`) | `0.38` | `0.936` | `0.089` | `0.069` | `0.114` |
| `Atlas-Emb16` (40k views, learned 16-d embeddings) + Mutex | `0.49` | `0.960` | `0.081` | `0.023` | `0.102` |
| **`Atlas-Aff18` (40k views, single-pass) + Full-3D Mutex** | **`0.49`** | **`0.967`** | **`0.057`** | **`0.016`** | **`0.072`** |

**Key takeaways:**
- **Pairwise affinities beat learned embeddings at matched compute:** Training a controlled 16-d sheet-embedding model (`Atlas-Emb16`) on the exact same backbone, cubes, and `40k`-view budget still leaves **`~30%` higher error** (`VOI 0.081` vs `0.057`; paired 95% CI `[0.0064, 0.0429]`), winning on all 3 test scrolls. Fine-tuning the surface band alone takes plain 3D CC from `0.170 → 0.130`, and adding affinities + Mutex cuts it to **`0.057`** (`10×` fewer merges at `0.49` coverage).
- **No tile-seam coordinate drift:** Shifting a `96³` crop by `32` voxels dropped `Atlas-Emb16`'s raw embedding agreement on the exact same overlap voxels to **`0.37`** (worsening from `0.45 → 0.37` as training progressed), so embeddings cannot be smoothly blended across overlapping tiles. Even converting embeddings to affinities per tile first remained noisier on longer offsets (`0.094` vs `0.062` MAE; `0.049` vs `0.039` overall) than direct `Atlas-Aff18`.
- **vs. `m7` (`scrollprize/surface_m7_nnunet`, official preprocessing + 8-flip TTA):** Single-pass `Atlas-Aff18 + Mutex` gets **`~2×` lower VOI** than 8-flip `m7 @0.50` (`0.057` vs `0.103–0.125`) with much higher coverage (`0.49` vs `0.23–0.30`) and `8×` fewer forward passes. On `PHerc0139` (at matched `~0.25` cov), `m7` and Atlas tie (`0.050` vs `0.057`), then diverge on harder scrolls—especially `PHerc0846A` (`0.345` vs `0.035`), `PHerc0211` (`0.114` vs `0.077`), and `PHerc1447` (`0.077` vs `0.051`). *(Fair caveat: `m7` was trained on `Dataset100_VesuviusSurface` rather than `ATLAS-15k` recto bands.)*
- **vs. zero-shot `lasagna` & `DINOvol`:** `lasagna`'s periodic cosine + normal channels repeat on neighboring parallel sheets (built for winding fitting rather than splitting touching sheets); zero-shot `DINOvol` features did not improve VOI over plain 3D CC at matched coverage.

### Benchmark: Real 3D Scroll Unrolling → Readable Greek Pages (4 Public Scrolls)

Blindly unrolled from raw CT with zero manual seeds (compared against our `AtlasMiniH` 2D CC+GASP baseline; ink scored by frozen external **`Reader V4`**):

| Public Scroll ROI | Wraps / Clean Area ↑ | Hairpins ↓ | `Reader V4` Peak ↑ | Readable Ink Area (`V4 > 0.5`) ↑ | CPU Solve* |
|---|---|---:|---:|---:|---:|
| **`Scroll 1` Wide** (`3072×768×2560`, **strictly unseen** `78 keV`) | **`13/13` improved** (page cov `24% → 75%`) | `23 → 2` (`11.5×`) | `0.59 → 0.91` | `0.003 → 0.171 cm²` (`53×`; `25×` `ΟΥΤΕ`) | `310 s` (1-core) |
| **`Scroll 1` Core** (`128×512×512`, **strictly unseen** `78 keV`) | `1.52 → 1.86 cm²` (`+22%`; Tall `512³`: `+87%`) | `61% → 26%` | `0.77 → 0.91` | `6.5% → 33.5%` (`5.2×`) | `1.9 s` |
| **`PHerc0211`** (`1280×704×1152`, novel ROI `113 keV`) | **`13/14` improved** (page cov `49% → 97%`) | `1 → 0` | `0.40 → 0.78` | `0.034 → 0.082 cm²` (`2.4×`; `17×` #00) | `40 s` |
| **`PHerc0846A` S-Fold** (`128×512×640`, novel ROI) | `1.62 → 2.10 cm²` (`+29%`) | `74% → 61%` | `0.33 → 0.53` | `0.0% → 2.1%` | `2.2 s` |
| **`PHerc1447` Hard Crush** (`128×512×512`, novel ROI) | `0.32 → 0.48 cm²` (`+49%`; Tall: **`5.9×`**) | `80% → 78%` | `0.36 → 0.68` | `0.0% → 16.6%` | `1.2 s` |

*\*CPU Solve measures Mutex Watershed + Normal-Bundle GASP on CPU (excluding GPU inference). High ink-area ratios (`25×`/`53×`) reflect recovering intact pages vs thin `5–7%` baseline ribbons.*

---

## 2. Fixing Air-Gap Surface Drift (`fix_airgaps`)

**Why it's hard:** Existing `.tifxyz` surfaces regularly drift 4–12 voxels off the papyrus into dark air gaps, hiding ink. Simply snapping every pixel to the nearest bright sheet creates jagged depth cliffs that shear 17-slice 3D ink detectors and smudge the background—or accidentally jumps onto a neighboring wrap.

**How our tool fixes it:** `vesuvius-fix-airgaps` first runs a `<0.5 s` pure-CPU geometry & metadata scale check (matching `ScrollPrize/villa` PR #2686's `±10%` guard), then non-destructively snaps drifted pockets back onto the **same** sheet using three safeguards:
1. **Same-sheet corridor:** restricts snapping to a single sheet lobe without crossing inter-sheet valleys.
2. **Opposite-wrap cliff guard:** rejects narrow jumps onto neighboring wraps while leaving real physical holes untouched.
3. **Slope-limited smoothing:** gently smooths steep correction walls so 3D ink readers stay crisp and smudge-free while smooth papyrus stays completely untouched.

![Automatic Air-Gap Repair Across Unwrapped Public Scrolls](docs/images/hero_2_fix_airgaps.png)

### Benchmark: Real Unmodified Community `.tifxyz` Pages (Zero Synthetic Drift)

| Public Community Page | Off-Sheet Void (`band < 0.20`) ↓ | In-Gap `Reader V4` Ink ↑ | Background Noise (`p75`) | Visual / Ink Impact |
|---|---:|---:|---:|---|
| **`Scroll 1`** (`s5753`, unseen `78 keV`, `1.84×1.84 cm`) | `58.5% → 17.4%` (**3.4× less**) | `0.922 → 0.931` | **`0.344 → 0.338`** (cleaner) | **`5.4×`** more newly revealed ink than erased (`25,389` vs `4,678` px); strengthens `Π` & `...Κ Ν Τ` |
| **`PHerc0211-hx5`** (`W5`, `113 keV`, `1.55×1.55 cm`) | `25.2% → 4.0%` (**6.3× less**, `98.8%` same-sheet) | **`0.776 → 0.793`** | `0.344 → 0.351` | **`1,909` newly revealed vs `0` erased** (`33.5×` net gain/loss); completes `Μ` + reveals `Π` |
| **`Scroll 1`** (`s5753`, unseen `78 keV`, `1.98×1.98 cm`) | `58.6% → 17.9%` (**3.3× less**) | `0.920 → 0.929` | **`0.332 → 0.328`** (cleaner) | Sharpens upright `...Υ Ρ Ε Ι Ν` cleanly across `2.0 × 2.0 cm` |
| *Chained on `sheet_unroller` output (6 sheets)* | `0.40% → 0.00%` (**4×–50× less**) | — | — | `0.00%` sheet-jump; `Scroll 1 #00` ink `0.041 → 0.169 → 0.176 cm²` (`+4.2×` end-to-end) |

*(Pure geometric `--max-slope 0` mode cuts wide-page voids even further: `PHerc0211 W5` `34.6% → 0.3%` [`111×`], `PHerc0846A B2` `40.7% → 0.1%` [`407×`]; keep default `--max-slope 0.10` when feeding 3D ink readers.)*

---

## 3. Before/After Ink Change Maps (`vesuvius-ink-diff`)

A pure-CPU helper (`<0.5 s`, no GPU) to sanity-check any surface repair, unrolling method, or ink model change:
- **Red/Green ink change maps:** highlights where ink confidence rose (**green**) vs. dropped (**red**).
- **Physical-micron hotspot ranking:** groups localized gains in real physical units (works identically across `4–20 µm` scans) and optionally checks whether ink gains line up with where the surface actually moved (`--dz-map`).

---

## Install, Usage & Technical Reference

<details>
<summary><b>Quick Install & Optional Model Weights (270 MB)</b></summary>

```bash
git clone https://github.com/fayrose/vesuvius-surface-kit.git
cd vesuvius-surface-kit
pip install -e ".[hf]"

# Compile zero-dependency C++17 3D layer separator + run C++ tests
bash csrc/build_layer_separator_3d.sh --test
```

*Optional — for end-to-end raw CT inference with `Atlas-Aff18` / `AtlasMiniH`:*
```bash
# 1. Clone upstream AtlasMiniH model definition + ScrollPrize/villa dinovol backbone
git clone https://github.com/Qualzz/atlas-mini-h ./atlas-mini-h
git clone --filter=blob:none --sparse https://github.com/ScrollPrize/villa ./atlas-mini-h/villa
git -C ./atlas-mini-h/villa checkout f05d1c52784fff342df1ce7dd9d35b397fac2e0e
git -C ./atlas-mini-h/villa sparse-checkout set dinovol
pip install -r ./atlas-mini-h/requirements.txt
export ATLAS_MINI_H_DIR="$(pwd)/atlas-mini-h"

# 2. Download pretrained Atlas-Aff18 weights (270 MB, CC BY-NC 4.0)
#    load_atlas_aff18 automatically skips the 2.6 GB base DINOvol download.
hf download larlyssa/vesuvius-atlas-aff18 atlas_aff18_flagship.safetensors --local-dir ./weights
```

</details>

<details>
<summary><b>CLI Commands (Separation, Unrolling, Air-Gap Snap, Ink Diff, Training & Eval)</b></summary>

```bash
# 1. Separate a raw uint8 [0..255] CT volume (auto-tiles >128^3 with Hann blending) -> labels + .tifxyz pages
vesuvius-separate-layers --ct ct_cube_128.tif \
    --checkpoint ./weights/atlas_aff18_flagship.safetensors --atlas-dir ./atlas-mini-h \
    --export-tifxyz --voxel-um 9.032 --out-dir ./sep_out

# Public Zarr ROI -> blind multi-slice 3D unrolling + .tifxyz pages
vesuvius-bench-tifxyz --mode volume-unroll --preset Scroll1_core \
    --atlas-ckpt ./weights/atlas_aff18_flagship.safetensors --atlas-dir ./atlas-mini-h \
    --out-dir ./scroll1_unroll

# CPU-only solver from precomputed (band, aff18) arrays, or standalone .tifxyz export from labels
vesuvius-separate-layers --band band_prob.npy --aff aff18_prob.npy --export-tifxyz --out-dir ./sep_out
vesuvius-unroll-sheets --labels ./sep_out/labels_3d.tif --voxel-um 9.032 --out-dir ./tifxyz_sheets

# 2. Offline .tifxyz geometry & PR #2686 +-10% metadata scale check (CPU only, <0.5s, zero writes)
vesuvius-fix-airgaps path/to/surface.tifxyz --check-only

# Non-destructive air-gap surface snap (writes strictly to <out-dir>/repaired_tifxyz)
vesuvius-fix-airgaps path/to/surface.tifxyz --zarr path/or/s3/volume.zarr \
    --atlas-dir ./atlas-mini-h --fix --out-dir path/to/out --voxel-um 9.362 --max-slope 0.10

# 3. Signed Red/Green ink diff + hotspot ranking (pure CPU, <0.5s)
vesuvius-ink-diff before_ink.png after_ink.png \
    --black-on-white --voxel-um 9.362 --top-k 5 --out-dir ./ink_diff_out

# 4. Reproducible training (single GPU or DDP) and held-out cube evaluation
torchrun --nproc_per_node=8 -m vesuvius_surface_toolkit.train_aff18 \
    --cache-dir ./atlas15k_cubes --atlas-dir ./atlas-mini-h --out-dir ./runs/atlas_aff18
vesuvius-eval-cubes --cubes-dir ./atlas15k_cubes/validation --val-split 60 \
    --checkpoint ./weights/atlas_aff18_flagship.safetensors --atlas-dir ./atlas-mini-h
```

</details>

<details>
<summary><b>Python API Examples</b></summary>

```python
# 1. 3D Sheet Separation & .tifxyz Unrolling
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
<summary><b>Technical Specs, Scroll-Overlap Disclosures & Honest Limits</b></summary>

- **Scroll-overlap disclosure:** **`Scroll 1 / PHercParis4` (`78 keV`) is strictly unseen** (`0` patches in `ATLAS-15k`, `0` training cubes). `PHerc0211` (`57`), `PHerc0846A` (`430`), and `PHerc1447` (`868`) appear elsewhere in `ATLAS-15k`, while all benchmark ROIs above are spatially disjoint (`0` overlapping training cubes, `3,000–7,000+` vx away in Z). All `170` `dev60`/`N=110` cubes are excluded from training (`34/110` overlapped the `val[:250]` EMA split; outside `val[:250]` `n=76`, `Aff18` still beats `Emb16` `0.050` vs `0.069` VOI).
- **18-channel affinity layout (`0` = different sheets, `1` = same sheet):** `ch 0..2` attractive `(0,0,1),(0,1,0),(1,0,0)`; `ch 3..4, 6..9` core XY repulsive `(0,0,2),(0,2,0),(0,0,4),(0,4,0),(0,3,3),(0,3,-3)`; `ch 5, 10..17` extra 3D Z & long-range repulsive `(2,0,0),(4,0,0),(2,0,3),(0,0,8),(0,8,0),(0,6,6),(0,6,-6),(8,0,0),(0,4,-7)`. (Removing the 9 extra 3D/long-range edges drops `Atlas-Aff18` from `ARI 0.967` to `0.927`.)
- **Split vs. merge & runtime:** Higher `VOI_split` (`0.041` vs `0.012` at `@0.35`) in exchange for `10×` fewer merges (`0.016` vs `0.157`). `~0.23 s`/cube is typical for sparse papyrus CT cubes (dense random affinities take longer); `rep_boost=-2` is calibrated for `Atlas-Aff18` (tune on val data for other models).
- **Unroller geometry scope:** `sheet_unroller` is a local near-cylindrical open-arc ROI unroller (not closed `360°` rings or strong cones); pass `UnrollConfig(scroll_center_xy=(cx, cy))` for consistent recto/verso orientation across scroll quadrants. Wide cracks (`>5 vx`) intentionally split fragments; zero-gap pinches below `~9 µm` can still bridge locally.
- **`fix_airgaps` scope & parameters:** Opposite-wrap cliff guard uses a `σ = 350 µm` spatial preference with a `±1.5 vx` deadzone; multiscale (`4× → 2× → 1×`) excess-slope diffusion enforces `den_c > 0.99` hole masking so 1–3 px cracks never bridge. Keep `--max-off` at or below half the local wrap spacing (`4–5` in tight cores, `8` default, `12` in wide single-sided canyons). `band < 0.20` and `Reader V4` numbers are measured on the native `1.0 vx/px` surface stack; all ink metrics use frozen external `Reader V4`.

</details>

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
