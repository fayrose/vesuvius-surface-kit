# Clean-Aff18-Open v1.1 — Auditable Chain-of-Custody & Data Provenance

This document provides the complete, auditable chain of custody for **`Clean-Aff18-Open v1.1`** (`clean_aff18_open_v1_1.safetensors`), matching the machine-readable manifest [`provenance.json`](provenance.json). Every training source comes strictly from open Vesuvius Challenge buckets and MIT-licensed datasets, with **0% GP2027**, **0% `ATLAS-15k`**, **0% `AtlasMiniH`**, and **0% learned-tracer meshes**.

---

## 1. Checkpoint & Backbone Identity

| Field | Value |
|---|---|
| **Weights File** | `clean_aff18_open_v1_1.safetensors` (`fp32`, pure `safetensors`, zero pickle / optimizer state / local paths) |
| **Parameters / Tensors / Size** | `26,760,951` trainable params (`26,761,031` total state elements incl. buffers) · `240` tensors · `107,070,276` bytes (`102.11 MiB`) |
| **SHA-256** | `be3834f9200bc4fe3259ca9b90232449d9c26f2841e601f5fcbbc34b457553fe` |
| **Pretrained Backbone** | Official ScrollPrize DINOvol `scrollprize/dinovol_ps8_9.6um_101626` (`teacher_305k.pt`, revision `02164a5b60bc948fad038617cd7d5c5255fa4333`) — **zero `AtlasMiniH`** |
| **Internal Build Manifest MD5** | `294914fc74bc82a2a815527727a52b2b` (`2,659` total `128³` cubes; internal cache manifest hash — see Section 5) |
| **EMA Checkpoint Step** | Step `600` (seed `970528`) |
| **License** | Code: **MIT** · Fine-tuned weights: **MIT** *(Note: `scrollprize/dinovol_ps8_9.6um_101626` currently has no license tag or README on Hugging Face; MIT weight reuse is inferred from ScrollPrize `villa/dinovol/LICENSE` [MIT] and sibling `scrollprize/dinovol_v2_*` HF repositories, pending an explicit tag on `101626`. Raw CT data subject to Vesuvius Challenge open-data terms.)* |

---

## 2. Hard Exclusions Verified (`0` Cubes)

- **`0%` GP2027 reserved scrolls:** neither top-1/3 Z nor bottom-2/3 Z of any GP2027 reserved scroll appears in training or validation.
- **`0%` `Qualzz20/ATLAS-15k` / `Qualzz20/atlas-mini-h`:** neither weights nor cubes from `ATLAS-15k` or `AtlasMiniH` were used.
- **`0%` learned-tracer / auto-grown meshes:** zero cubes derived from `surface_m7`, `lasagna`, `s1_banner`, `auto_grown`, or `z_dbg_gen`.
- **`0` cubes from held-out / excluded scrolls:** `PHerc0172`, `PHerc0211`, `PHerc0306B`, `PHerc0343`, `PHerc0343P`, `PHerc0813`, `PHerc1218`, `PHercMAN5`.
- **Spatial disjointness:** `margin >= 64` voxel 3D AABB exclusion against held-out regions, plus `margin >= 64` voxel cross-branch train-vs-val disjointness (`2` cross-branch overlap cubes dropped during build).
- **Void / ignore hygiene:** `dark_lt50_in_code3_max = 0.000000` (every dark air voxel is strictly `code == 0`, never ignored).

---

## 3. Exact Auditable Training Lineage (`2,659` Cubes Total)

### Summary by Branch

| Branch | Supervision | Train Cubes | Val Cubes | Sampling / Loss Weight |
|---|---|---:|---:|---|
| **Branch A1** (`PHerc1667`) | Full 4-head (`band`, `gap`, `n_unit`, `aff18`) from MIT `pherc1667-two-faced` | `652` | `60` | `50%` of Branch A mass |
| **Branch A2** (`PHerc0009B`) | Full 4-head (`band`, `gap`, `n_unit`, `aff18`) from 3 pre-GP2027 `2025-05-10..11` segments | `690` | `60` | `50%` of Branch A mass |
| **Branch B** (`5` native `113/116 keV` scrolls) | **Classical 3D Structure Tensor** (`J_{σ=1.6, ρ=5.0}`) on raw CT — **ZERO `.tifxyz`** | `1,152` | `45` | `w_norm_st = 0.5`, `w_aff_same_st = 0.0` |
| **Total** | | **`2,494`** | **`165`** | **`2,659` cubes (`manifest_md5 = 294914fc74bc82a2a815527727a52b2b`)** |

### Exact Unique `(Scroll, Volume ID, Segment ID, Z Range)` Table

| Branch | Scroll | Volume ID | Voxel / Energy | Segment / Label Source | Train Cubes (Z Range) | Val Cubes (Z Range) |
|---|---|---|---|---|---:|---:|
| **A1** | `PHerc1667` | `20251217075048` (L2) | `9.596 µm` · `78 keV` | MIT `scrollprize/datasets/pherc1667-two-faced` (Dec 6 release, 18 turns `-7..+10`) | `652` (`1440..5792`) | `60` (`5984..7040`) |
| **A2** | `PHerc0009B` | `20250521125136` (L0) | `8.640 µm` · `116 keV` | Pre-GP2027 segments `20250510172639`, `20250510172804`, `20250511200236` (`2025-05-10..11`, standard `.obj` coordinate-warped transfer) | `690` (`4320..6560`) | `60` (`6624..8048`) |
| **B** | `PHerc0009B` | `20250521125136` (L0) | `8.640 µm` · `116 keV` | *None (raw CT only, classical 3D Structure Tensor)* | `156` (`256..7936`) | `2` (`8064..9344`) |
| **B** | `PHerc0139` | `20250728140407` (L0) | `9.362 µm` · `113 keV` | *None (raw CT only, classical 3D Structure Tensor)* | `311` (`384..20480`) | `0` |
| **B** | `PHerc0500P2` | `20250820143440` (L0) | `9.362 µm` · `113 keV` | *None (raw CT only, classical 3D Structure Tensor)* | `139` (`1664..6784`) | `0` |
| **B** | `PHerc0814` | `20250804134230` (L0) | `9.362 µm` · `113 keV` | *None (raw CT only, classical 3D Structure Tensor)* | `448` (`1152..18944`) | `0` |
| **B** | `PHerc0841` | `20250821151531` (L0) | `9.366 µm` · `113 keV` | *None (raw CT only, classical 3D Structure Tensor)* | `98` (`384..16256`) | `43` (`16512..18560`) |

---

## 4. Honest Supervision Scope Disclosure

- **3D Surface Normals (`n_unit`):** Supervised on **both** native `113/116 keV` scrolls (Branch B classical 3D Structure Tensor + Branch A2 `PHerc0009B`) and `PHerc1667` (Branch A1). Achieves `st_norm_cos = 0.9904` on Branch B val, `med|cos| = 0.9912` on held-out unseen `113 keV` scroll GT surfaces (legacy `ATLAS-15k` model: `0.995`), and `0.9908` on `PHerc1667` mid-sheet.
- **Sheet Band / Gap / 18-ch Affinities (`band_prob`, `gap_prob`, `aff18`):** Supervised strictly by **Branch A** (`PHerc1667` L2 `9.596 µm` + pre-GP2027 `PHerc0009B` `8.640 µm`, 50/50 scroll-balanced; `w_aff_same_st = 0.0` in Branch B). Achieves `aff_margin = 0.7395` (`same_aff = 0.9226`, `diff_aff = 0.1831`), `void_band = 0.0052`, and `median surface error = 0.765 vox` on held-out unseen `113 keV` scroll GT surfaces (`-14.0%` vs shuffled-offset null `0.890 vox`, matching legacy `ATLAS-15k` `0.773 vox`).

---

## 5. Open-Bucket Reproducibility Scripts

Standalone MIT dataset-builder and cleaned DDP training re-implementation scripts are included in `vesuvius-surface-kit`:
- `vesuvius_surface_toolkit/training/build_clean_aff18_open.py` — pulls strictly from public `s3://vesuvius-challenge-open-data/...` Zarrs + `scrollprize/datasets/pherc1667-two-faced` parquet + the 3 pre-GP2027 `PHerc0009B` segments, runs all quality/exclusion gates, and emits `manifest_clean_aff18_open.json` (with portable relative cube paths) + `clean_aff18_open_provenance.json`. *(Note: the recorded `manifest_md5 = 294914fc74bc82a2a815527727a52b2b` is the hash of the internal build cache manifest prior to path-relativization; the exact lineage sources and cube counts are enumerated in Section 3 above.)*
- `vesuvius_surface_toolkit/training/train_clean_aff18_open.py` — cleaned standalone MIT re-implementation of the two-branch DDP training loop from `scrollprize/dinovol_ps8_9.6um_101626` (`teacher_305k.pt`) with fail-closed `ATLAS-15k` / GP2027 blocking and direct `safetensors` export *(omits the internal validation/selection harness used to select the released EMA step-600 checkpoint)*.
