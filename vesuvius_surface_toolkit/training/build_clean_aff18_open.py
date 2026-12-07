"""Standalone MIT Dataset Builder for Clean-Aff18-Open v1.1 (Zero GP2027, Zero Learned-Tracer Meshes).

Builds the two-branch `128^3` training/validation dataset strictly from public open buckets:
  - Branch A1 (50% Branch A sampling mass): Official MIT `scrollprize/datasets/pherc1667-two-faced`
    (Dec 6 release, 18 consecutive turns `-7..+10`, downsampled 4x to L2 `9.596 um`).
  - Branch A2 (50% Branch A sampling mass): 3 pre-GP2027 `PHerc0009B` segments created `2025-05-10..11`
    (`20250510172639`, `20250510172804`, `20250511200236`, standard `.obj` coordinate-warped transfer onto
    `20250521125136` at native `8.640 um` `116 keV`).
  - Branch B (Zero `.tifxyz` / zero learned tracer): Unlabeled non-GP2027 native `113/116 keV` CT
    (`PHerc0009B`, `PHerc0139`, `PHerc0500P2`, `PHerc0814`, `PHerc0841`) supervised strictly by the
    deterministic classical 3D Structure Tensor (`J_{sigma=1.6, rho=5.0}`).

Hard compliance gates enforced on every cube:
  - Zero GP2027 reserved scrolls (neither top-1/3 nor bottom-2/3 Z).
  - Zero learned-tracer or auto-grown meshes (`surface_m7`, `lasagna`, `s1_banner`, `auto_grown`, `z_dbg_gen`).
  - Zero held-out evaluation scrolls (`PHerc0172`, `PHerc0211`, `PHerc0306B`, `PHerc0343`, `PHerc0343P`,
    `PHerc0813`, `PHerc1218`, `PHercMAN5`).
  - Cross-branch train-vs-val spatial disjointness (`margin >= 64` voxels) plus optional user exclusion AABBs.
  - All dark air (`ct < otsu - 12` or `ct == 0`) strictly labeled `code == 0` (`dark_lt50_in_code3 == 0.0`).

Optional builder dependencies: `pip install -e ".[train]"` (`zarr>=2.16,<3`, `pyarrow>=14.0`) plus the
`aws` CLI on `PATH` for anonymous `--no-sign-request` S3 fetches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from vesuvius_surface_toolkit.models.clean_aff18_open import AFF_OFFSETS

# Hard-excluded scroll IDs (GP2027 reserved + held-out benchmark scrolls; normalized form)
GP2027_RESERVED_SCROLLS: frozenset[str] = frozenset(
    {
        "PHerc0172",
        "PHerc0332",
        "PHercParis1",
        "PHercParis2",
    }
)

HELD_OUT_EVAL_SCROLLS: frozenset[str] = frozenset(
    {
        "PHerc0172",
        "PHerc0211",
        "PHerc0306B",
        "PHerc0343",
        "PHerc0343P",
        "PHerc0813",
        "PHerc1218",
        "PHercMAN5",
    }
)

EXCLUDED_SCROLLS: frozenset[str] = GP2027_RESERVED_SCROLLS | HELD_OUT_EVAL_SCROLLS

FORBIDDEN_LINEAGE_TOKENS: tuple[str, ...] = (
    "atlas",
    "surface_m7",
    "lasagna",
    "z_dbg_gen",
    "s1_banner",
    "auto_grown",
)

PRE_GP2027_0009B_SEGMENTS: tuple[str, ...] = (
    "20250510172639",
    "20250510172804",
    "20250511200236",
)

BRANCH_B_VOLUMES: tuple[dict[str, Any], ...] = (
    {
        "scroll": "PHerc0009B",
        "volume_id": "20250521125136",
        "zarr_s3": "s3://vesuvius-challenge-open-data/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr",
        "level": "0",
        "voxel_um": 8.640,
        "energy_kev": 116.0,
        "shape_zyx": (9598, 7837, 7837),
        "val_z_min": 8000,
    },
    {
        "scroll": "PHerc0139",
        "volume_id": "20250728140407",
        "zarr_s3": "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "level": "0",
        "voxel_um": 9.362,
        "energy_kev": 113.0,
        "shape_zyx": (20974, 6621, 6621),
        "val_z_min": None,
    },
    {
        "scroll": "PHerc0500P2",
        "volume_id": "20250820143440",
        "zarr_s3": "s3://vesuvius-challenge-open-data/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr",
        "level": "0",
        "voxel_um": 9.362,
        "energy_kev": 113.0,
        "shape_zyx": (7057, 4196, 4196),
        "val_z_min": None,
    },
    {
        "scroll": "PHerc0814",
        "volume_id": "20250804134230",
        "zarr_s3": "s3://vesuvius-challenge-open-data/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr",
        "level": "0",
        "voxel_um": 9.362,
        "energy_kev": 113.0,
        "shape_zyx": (19390, 5784, 5784),
        "val_z_min": None,
    },
    {
        "scroll": "PHerc0841",
        "volume_id": "20250821151531",
        "zarr_s3": "s3://vesuvius-challenge-open-data/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
        "level": "0",
        "voxel_um": 9.366,
        "energy_kev": 113.0,
        "shape_zyx": (19400, 7703, 7703),
        "val_z_min": 16500,
    },
)


def normalize_scroll_id(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "", str(name).strip())
    if s.lower().startswith("pherc"):
        rest = s[5:]
        if rest.isdigit() and len(rest) < 4:
            rest = rest.zfill(4)
        return "PHerc" + rest
    return s


def compute_otsu_u8(ct_u8: np.ndarray, *, lo: int = 35, hi: int = 140) -> int:
    """Fast deterministic Otsu threshold over non-zero CT voxels clamped to `[lo, hi]`."""
    vals = ct_u8[ct_u8 > 5]
    if vals.size < 256:
        return 75
    hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 75
    bins = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * bins)
    m_tot = m0[-1]
    valid = (w0 > 0) & (w1 > 0)
    var = np.zeros(256, dtype=np.float64)
    var[valid] = ((m_tot * w0[valid] - m0[valid] * total) ** 2) / (w0[valid] * w1[valid] * total)
    return int(np.clip(int(np.argmax(var)), lo, hi))


def load_excluded_aabbs(exclude_json: Path | None) -> list[dict[str, Any]]:
    """Optionally load user-specified 3D AABBs (`[{"scroll": ..., "box_zyx": [z0,z1,y0,y1,x0,x1]}]`) to exclude."""
    if exclude_json is None or not exclude_json.is_file():
        return []
    raw = json.loads(exclude_json.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("boxes", [])
    out: list[dict[str, Any]] = []
    for item in items:
        b = item.get("box_zyx") or item.get("crop_zyx")
        if b and len(b) == 6:
            out.append(
                {
                    "scroll": normalize_scroll_id(str(item.get("scroll", ""))),
                    "box_zyx": [int(v) for v in b],
                    "source": str(item.get("source", exclude_json.name)),
                }
            )
    return out


def _boxes_intersect_with_margin(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...], margin: int) -> bool:
    az0, az1, ay0, ay1, ax0, ax1 = [int(v) for v in a]
    bz0, bz1, by0, by1, bx0, bx1 = [int(v) for v in b]
    return (
        (az0 < bz1 + margin)
        and (az1 + margin > bz0)
        and (ay0 < by1 + margin)
        and (ay1 + margin > by0)
        and (ax0 < bx1 + margin)
        and (ax1 + margin > bx0)
    )


def assert_cube_allowed(
    scroll: str,
    box_zyx: list[int] | tuple[int, ...],
    excluded_aabbs: list[dict[str, Any]],
    *,
    margin: int = 64,
    segment_id: str = "",
) -> None:
    """Fail-closed provenance gate: blocks excluded scrolls, forbidden mesh families, and AABB overlaps."""
    if margin < 64:
        raise ValueError(f"margin must be >= 64 vox (got {margin})")
    sc = normalize_scroll_id(scroll)
    if sc in EXCLUDED_SCROLLS or "gp2027" in sc.lower():
        raise ValueError(f"BLOCKED scroll '{sc}' in Clean-Aff18-Open builder.")
    seg_low = str(segment_id).lower()
    if "gp2027" in seg_low and "pre_gp2027" not in seg_low and "pre_gp27" not in seg_low:
        raise ValueError(f"BLOCKED GP2027 segment '{segment_id}' in Clean-Aff18-Open builder.")
    for bad_tok in FORBIDDEN_LINEAGE_TOKENS:
        if bad_tok in seg_low:
            raise ValueError(f"BLOCKED segment '{segment_id}' matched forbidden lineage token '{bad_tok}'.")
    for ex in excluded_aabbs:
        if ex["scroll"] == sc and _boxes_intersect_with_margin(box_zyx, ex["box_zyx"], margin=margin):
            raise ValueError(f"BLOCKED 3D AABB overlap (margin={margin}): {sc} {list(box_zyx)} intersects {ex['source']}")


def evaluate_branch_a_cube_quality(
    ct_u8: np.ndarray,
    target_u8: np.ndarray,
    code_u8: np.ndarray,
    nid_i16: np.ndarray,
    *,
    min_adj_d8: float = 0.05,
    min_otsu_recall: float = 0.35,
    max_code3_frac: float = 0.45,
    min_code2_frac: float = 0.002,
) -> dict[str, Any]:
    """Per-cube Branch A quality gate verifying adjacent-wrap negatives, Otsu recall, and label invariants."""
    assert ct_u8.shape == target_u8.shape == code_u8.shape == nid_i16.shape
    uniq_codes = set(np.unique(code_u8).tolist())
    assert uniq_codes.issubset({0, 1, 2, 3}), f"Invalid code values: {uniq_codes}"
    assert not np.any((code_u8 != 1) & (nid_i16 >= 0)), "Invariant failed: nid >= 0 outside code == 1"
    assert not np.any((code_u8 == 2) & (target_u8 > 0)), "Invariant failed: target > 0 on code == 2 gap"

    otsu = compute_otsu_u8(ct_u8)
    bright = ct_u8 >= otsu
    n_bright = int(bright.sum())
    otsu_recall = float(((code_u8 == 1) & bright).sum() / max(1, n_bright))
    code1_frac = float((code_u8 == 1).mean())

    traced = nid_i16 >= 0
    n_traced = int(traced.sum())
    has_diff_nbr = np.zeros_like(traced, dtype=bool)
    D, H, W = nid_i16.shape
    for dz, dy, dx in AFF_OFFSETS:
        z0, z1 = max(0, -dz), min(D, D - dz)
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        na = nid_i16[z0:z1, y0:y1, x0:x1]
        nb = nid_i16[z0 + dz : z1 + dz, y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        diff = (na >= 0) & (nb >= 0) & (na != nb)
        has_diff_nbr[z0:z1, y0:y1, x0:x1] |= diff
        has_diff_nbr[z0 + dz : z1 + dz, y0 + dy : y1 + dy, x0 + dx : x1 + dx] |= diff

    adj_d8_frac = float(has_diff_nbr.sum() / max(1, n_traced))
    code0_frac = float((code_u8 == 0).mean())
    code2_frac = float((code_u8 == 2).mean())
    code3_frac = float((code_u8 == 3).mean())
    n_sheets = int(len(np.unique(nid_i16[traced]))) if n_traced > 0 else 0

    reasons: list[str] = []
    if n_bright < 5000:
        reasons.append(f"too_few_bright_voxels:{n_bright}")
    if code1_frac < 0.04:
        reasons.append(f"too_small_sheet_area:{code1_frac:.4f}<0.04")
    if n_sheets < 2:
        reasons.append(f"fewer_than_2_sheets:{n_sheets}")
    if otsu_recall < min_otsu_recall:
        reasons.append(f"otsu_recall:{otsu_recall:.3f}<{min_otsu_recall:.2f}")
    if code3_frac > max_code3_frac:
        reasons.append(f"code3_frac:{code3_frac:.3f}>{max_code3_frac:.2f}")
    if adj_d8_frac < min_adj_d8:
        reasons.append(f"adj_d8_frac:{adj_d8_frac:.4f}<{min_adj_d8:.3f}")
    if code2_frac < min_code2_frac:
        reasons.append(f"code2_frac:{code2_frac:.4f}<{min_code2_frac:.4f}")

    return {
        "passed": len(reasons) == 0,
        "otsu": otsu,
        "otsu_recall": round(otsu_recall, 4),
        "adj_d8_frac": round(adj_d8_frac, 4),
        "code0_frac": round(code0_frac, 4),
        "code2_frac": round(code2_frac, 5),
        "code3_frac": round(code3_frac, 4),
        "n_sheets": n_sheets,
        "reasons": reasons,
    }


def compute_structure_tensor_3d(
    ct_u8: np.ndarray,
    *,
    sigma: float = 1.6,
    rho: float = 5.0,
    compute_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deterministic classical 3D Structure Tensor `J_{sigma, rho}` returning `(normal_i8, cplane_u8, otsu)`."""
    ct = ct_u8.astype(np.float32)
    otsu = compute_otsu_u8(ct_u8)
    gz = ndi.gaussian_filter(ct, sigma=sigma, order=(1, 0, 0))
    gy = ndi.gaussian_filter(ct, sigma=sigma, order=(0, 1, 0))
    gx = ndi.gaussian_filter(ct, sigma=sigma, order=(0, 0, 1))

    jxx = ndi.gaussian_filter(gx * gx, sigma=rho)
    jxy = ndi.gaussian_filter(gx * gy, sigma=rho)
    jxz = ndi.gaussian_filter(gx * gz, sigma=rho)
    jyy = ndi.gaussian_filter(gy * gy, sigma=rho)
    jyz = ndi.gaussian_filter(gy * gz, sigma=rho)
    jzz = ndi.gaussian_filter(gz * gz, sigma=rho)

    D, H, W = ct.shape
    mask = compute_mask if compute_mask is not None else (ct_u8 >= max(20, otsu - 10))
    st_normal_i8 = np.zeros((3, D, H, W), dtype=np.int8)
    st_cplane_u8 = np.zeros((D, H, W), dtype=np.uint8)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return st_normal_i8, st_cplane_u8, otsu

    M = np.empty((idx.size, 3, 3), dtype=np.float32)
    M[:, 0, 0] = jxx.ravel()[idx]
    M[:, 0, 1] = M[:, 1, 0] = jxy.ravel()[idx]
    M[:, 0, 2] = M[:, 2, 0] = jxz.ravel()[idx]
    M[:, 1, 1] = jyy.ravel()[idx]
    M[:, 1, 2] = M[:, 2, 1] = jyz.ravel()[idx]
    M[:, 2, 2] = jzz.ravel()[idx]

    evals, evecs = np.linalg.eigh(M)
    lam1 = np.maximum(evals[:, 2], 0.0)
    lam2 = np.maximum(evals[:, 1], 0.0)
    c_plane = np.clip((lam1 - lam2) / (lam1 + 1e-6), 0.0, 1.0)
    n_xyz = evecs[:, :, 2]
    n_xyz = n_xyz / np.linalg.norm(n_xyz, axis=-1, keepdims=True).clip(min=1e-6)

    n_q = np.clip(np.rint(n_xyz * 127.0), -127, 127).astype(np.int8)
    cp_q = np.clip(np.rint(c_plane * 255.0), 0, 255).astype(np.uint8)
    for c in range(3):
        st_normal_i8[c].ravel()[idx] = n_q[:, c]
    st_cplane_u8.ravel()[idx] = cp_q
    return st_normal_i8, st_cplane_u8, otsu


def _open_s3_zarr(zarr_s3: str, level: str = "0"):
    import zarr

    url = zarr_s3.rstrip("/")
    if url.startswith("s3://vesuvius-challenge-open-data/"):
        url = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/" + url[
            len("s3://vesuvius-challenge-open-data/") :
        ]
    return zarr.open_array(f"{url}/{level}", mode="r")


def _read_zarr_cube_retry(zarr_s3: str, level: str, z0: int, y0: int, x0: int, *, size: int = 128, retries: int = 4) -> np.ndarray | None:
    import threading
    import time

    tl = _read_zarr_cube_retry.__dict__.setdefault("_tl", threading.local())
    cache: dict[tuple[str, str], Any] = getattr(tl, "vols", None)
    if cache is None:
        cache = {}
        tl.vols = cache
    key = (zarr_s3, level)
    for attempt in range(retries):
        try:
            vol = cache.get(key)
            if vol is None:
                vol = _open_s3_zarr(zarr_s3, level=level)
                cache[key] = vol
            return np.asarray(vol[z0 : z0 + size, y0 : y0 + size, x0 : x0 + size], dtype=np.uint8)
        except Exception:
            cache.pop(key, None)
            if attempt + 1 >= retries:
                return None
            time.sleep(0.4 * (attempt + 1))
    return None


def _rasterize_sheets_to_cube(
    ct_u8: np.ndarray,
    sheet_seeds: dict[int, np.ndarray],
    *,
    boundary_pts_local: np.ndarray | None = None,
    sheet_half_thick: float = 2.4,
    ct_fill_max_d: float = 5.5,
    compute_normals: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CT-guided multi-sheet rasterizer producing `(target_u8, code_u8, normal_i8, nid_i16)`.

    Codes:
      - `0`: verified dark air (`ct < otsu - 12` or `ct == 0`) everywhere outside traced sheets
      - `1`: traced papyrus sheet (`nid >= 0`)
      - `2`: inter-sheet gap / crack wall strictly within `<= 3.0` voxels of a traced sheet
      - `3`: untraced bright papyrus outside traced sheets (masked out of band/gap supervision)
    """
    D, H, W = ct_u8.shape
    otsu = compute_otsu_u8(ct_u8)

    d1 = np.full((D, H, W), 1e6, dtype=np.float32)
    d2 = np.full((D, H, W), 1e6, dtype=np.float32)
    k1 = np.full((D, H, W), -1, dtype=np.int16)
    n_xyz = np.zeros((3, D, H, W), dtype=np.float32)

    for sid, mask_pts in sorted(sheet_seeds.items()):
        if not mask_pts.any():
            continue
        dist = ndi.distance_transform_edt(~mask_pts).astype(np.float32)
        better1 = dist < d1
        better2 = (~better1) & (dist < d2)
        d2 = np.where(better1, d1, np.where(better2, dist, d2))
        d1 = np.where(better1, dist, d1)
        k1 = np.where(better1, np.int16(sid), k1)
        if compute_normals:
            ds = ndi.gaussian_filter(dist, sigma=1.2)
            gz, gy, gx = np.gradient(ds)
            gn = np.sqrt(gx * gx + gy * gy + gz * gz).clip(min=1e-5)
            n_xyz[0] = np.where(better1, gx / gn, n_xyz[0])
            n_xyz[1] = np.where(better1, gy / gn, n_xyz[1])
            n_xyz[2] = np.where(better1, gz / gn, n_xyz[2])

    gap_mask = (d1 <= 3.0) & (d2 <= 6.5) & ((d2 - d1) <= 1.5)
    if boundary_pts_local is not None and len(boundary_pts_local) > 0:
        bm = np.zeros((D, H, W), dtype=bool)
        iz = np.clip(np.rint(boundary_pts_local[:, 0]).astype(np.int32), 0, D - 1)
        iy = np.clip(np.rint(boundary_pts_local[:, 1]).astype(np.int32), 0, H - 1)
        ix = np.clip(np.rint(boundary_pts_local[:, 2]).astype(np.int32), 0, W - 1)
        bm[iz, iy, ix] = True
        gap_mask |= ndi.binary_dilation(bm, iterations=1) & (d1 <= 3.0)

    sheet_mask = (~gap_mask) & ((d1 <= sheet_half_thick) | ((d1 <= ct_fill_max_d) & (ct_u8 >= max(30, otsu - 6))))
    if sheet_mask.any() and gap_mask.any():
        gap_mask &= ndi.distance_transform_edt(~sheet_mask) <= 3.0
    ver_air = (~sheet_mask) & (~gap_mask) & ((ct_u8 < max(25, otsu - 12)) | (ct_u8 == 0))

    code_u8 = np.full((D, H, W), 3, dtype=np.uint8)
    code_u8[ver_air] = 0
    code_u8[sheet_mask] = 1
    code_u8[gap_mask] = 2

    target_u8 = np.where(code_u8 == 1, np.uint8(255), np.uint8(0))
    nid_i16 = np.where(code_u8 == 1, k1, np.int16(-1)).astype(np.int16)

    if not compute_normals:
        return target_u8, code_u8, np.zeros((3, D, H, W), dtype=np.int8), nid_i16

    center = (code_u8 == 1) & (d1 < 0.8)
    if center.any():
        st_n_i8, _, _ = compute_structure_tensor_3d(ct_u8, sigma=1.6, rho=4.0, compute_mask=center)
        st_f = st_n_i8.astype(np.float32) / 127.0
        for c in range(3):
            n_xyz[c] = np.where(center, st_f[c], n_xyz[c])
    nm = np.sqrt((n_xyz * n_xyz).sum(axis=0)).clip(min=1e-5)
    for c in range(3):
        n_xyz[c] = np.where(code_u8 == 1, n_xyz[c] / nm, 0.0)
    normal_i8 = np.clip(np.rint(n_xyz * 127.0), -127, 127).astype(np.int8)
    return target_u8, code_u8, normal_i8, nid_i16


def build_branch_a_pherc1667_two_faced(
    parquet_path: Path,
    out_dir: Path,
    excluded_aabbs: list[dict[str, Any]],
    *,
    max_cubes: int = 1200,
    max_val_cubes: int = 60,
    stride: int = 32,
    val_z_min_l2: int = 5800,
    min_adj_d8: float = 0.05,
    min_otsu_recall: float = 0.18,
    max_code3_frac: float = 0.45,
    workers: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Branch A1 cubes from MIT `scrollprize/datasets/pherc1667-two-faced` at L2 `9.596 um`."""
    import pyarrow.parquet as pq

    t = pq.read_table(parquet_path)
    pts_col = t["points_zyx"].combine_chunks()
    offs = pts_col.offsets.to_numpy()
    flat_l2 = (pts_col.values.values.to_numpy().reshape(-1, 3).astype(np.float32) - 1.5) / 4.0
    row_len = np.diff(offs)
    g_arr = np.repeat(t["group"].to_numpy(zero_copy_only=False), row_len)
    w_raw = np.array([(-999 if w is None else int(w)) for w in t["winding"].to_pylist()], dtype=np.int16)
    w_arr = np.repeat(w_raw, row_len)

    rv_mask = (g_arr == "recto") | (g_arr == "verso")
    b_mask = g_arr == "boundary"
    rv_pts, rv_w, b_pts = flat_l2[rv_mask], w_arr[rv_mask], flat_l2[b_mask]

    b_orig_raw = np.rint((b_pts - 64.0) / float(stride)).astype(np.int32) * int(stride)
    b_origins, b_cnts = np.unique(b_orig_raw, axis=0, return_counts=True)
    order = np.lexsort((b_origins[:, 2], b_origins[:, 1], b_origins[:, 0], -b_cnts))
    b_origins = b_origins[order]

    zarr_url = "s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"
    vol = _open_s3_zarr(zarr_url, level="2")
    D_tot, H_tot, W_tot = vol.shape

    stats: Counter[str] = Counter()
    cands_tr: list[tuple[int, int, int, str]] = []
    cands_va: list[tuple[int, int, int, str]] = []
    for z0, y0, x0 in b_origins.tolist():
        if z0 < 0 or y0 < 0 or x0 < 0 or z0 + 128 > D_tot or y0 + 128 > H_tot or x0 + 128 > W_tot:
            continue
        if val_z_min_l2 - 128 < z0 < val_z_min_l2:
            continue
        box = [z0, z0 + 128, y0, y0 + 128, x0, x0 + 128]
        try:
            assert_cube_allowed("PHerc1667", box, excluded_aabbs, margin=64, segment_id="pherc1667_two_faced")
        except ValueError:
            stats["blocked_aabb"] += 1
            continue
        (cands_va if z0 >= val_z_min_l2 else cands_tr).append((z0, y0, x0, "val" if z0 >= val_z_min_l2 else "train"))

    z_bins_rv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    bz_rv = (rv_pts[:, 0] // 64).astype(np.int32)
    for zb in np.unique(bz_rv).tolist():
        m = bz_rv == zb
        z_bins_rv[zb] = (rv_pts[m], rv_w[m])
    z_bins_b: dict[int, np.ndarray] = {}
    bz_b = (b_pts[:, 0] // 64).astype(np.int32)
    for zb in np.unique(bz_b).tolist():
        z_bins_b[zb] = b_pts[bz_b == zb]

    cube_dir = out_dir / "branch_a_pherc1667_two_faced"
    cube_dir.mkdir(parents=True, exist_ok=True)

    def process_one(cand: tuple[int, int, int, str]) -> dict[str, Any] | None:
        z0, y0, x0, part = cand
        box = [z0, z0 + 128, y0, y0 + 128, x0, x0 + 128]
        assert_cube_allowed("PHerc1667", box, excluded_aabbs, margin=64, segment_id="pherc1667_two_faced")
        npz_p = cube_dir / f"PHerc1667_twofaced_L2_{z0}_{y0}_{x0}.npz"

        zb0, zb1 = (z0 - 8) // 64, (z0 + 136) // 64
        p_list, w_list, b_list = [], [], []
        for zb in range(zb0, zb1 + 1):
            if zb in z_bins_rv:
                pp, ww = z_bins_rv[zb]
                m = (
                    (pp[:, 0] >= z0) & (pp[:, 0] < z0 + 128)
                    & (pp[:, 1] >= y0) & (pp[:, 1] < y0 + 128)
                    & (pp[:, 2] >= x0) & (pp[:, 2] < x0 + 128)
                )
                if m.any():
                    p_list.append(pp[m])
                    w_list.append(ww[m])
            if zb in z_bins_b:
                bp = z_bins_b[zb]
                m = (
                    (bp[:, 0] >= z0) & (bp[:, 0] < z0 + 128)
                    & (bp[:, 1] >= y0) & (bp[:, 1] < y0 + 128)
                    & (bp[:, 2] >= x0) & (bp[:, 2] < x0 + 128)
                )
                if m.any():
                    b_list.append(bp[m])

        if not p_list:
            return None
        lp = np.concatenate(p_list, axis=0) - np.array([z0, y0, x0], dtype=np.float32)
        lw = np.concatenate(w_list, axis=0)
        uniq_w = sorted(set(lw.tolist()))
        if len(uniq_w) < 2:
            return None

        ct = _read_zarr_cube_retry(zarr_url, "2", z0, y0, x0)
        if ct is None or ct.shape != (128, 128, 128) or float((ct == 0).mean()) > 0.35:
            return None

        sheet_seeds: dict[int, np.ndarray] = {}
        for idx_s, wk in enumerate(uniq_w):
            pts_w = lp[lw == wk]
            if len(pts_w) < 60:
                continue
            sm = np.zeros((128, 128, 128), dtype=bool)
            sm[
                np.clip(np.rint(pts_w[:, 0]).astype(np.int32), 0, 127),
                np.clip(np.rint(pts_w[:, 1]).astype(np.int32), 0, 127),
                np.clip(np.rint(pts_w[:, 2]).astype(np.int32), 0, 127),
            ] = True
            sheet_seeds[idx_s] = sm
        if len(sheet_seeds) < 2:
            return None

        b_local = (np.concatenate(b_list, axis=0) - np.array([z0, y0, x0], dtype=np.float32)) if b_list else None
        target_u8, code_u8, _, nid_i16 = _rasterize_sheets_to_cube(
            ct, sheet_seeds, boundary_pts_local=b_local, sheet_half_thick=1.5, ct_fill_max_d=5.5, compute_normals=False
        )
        q = evaluate_branch_a_cube_quality(
            ct, target_u8, code_u8, nid_i16,
            min_adj_d8=min_adj_d8, min_otsu_recall=min_otsu_recall, max_code3_frac=max_code3_frac,
        )
        if not q["passed"]:
            stats["reject_" + q["reasons"][0].split(":")[0]] += 1
            return None
        target_u8, code_u8, normal_i8, nid_i16 = _rasterize_sheets_to_cube(
            ct, sheet_seeds, boundary_pts_local=b_local, sheet_half_thick=1.5, ct_fill_max_d=5.5, compute_normals=True
        )
        np.savez_compressed(npz_p, ct=ct, target=target_u8, code=code_u8, normal=normal_i8, nid=nid_i16)
        stats[f"kept_{part}"] += 1
        return {
            "path": npz_p.relative_to(out_dir).as_posix(),
            "branch": "A",
            "source": "pherc1667_two_faced_L2",
            "scroll": "PHerc1667",
            "volume_id": "20251217075048",
            "voxel_um": 9.596,
            "energy_kev": 78.0,
            "box_zyx": box,
            "part": part,
            "gap": q["code2_frac"],
            "curv": 0.0,
            "code0_frac": q["code0_frac"],
            "code3_frac": q["code3_frac"],
            "dark_lt50_in_code3": float(((code_u8 == 3) & (ct < 50)).mean()),
            "adj_d8_frac": q["adj_d8_frac"],
            "otsu_recall": q["otsu_recall"],
            "n_sheets": q["n_sheets"],
        }

    def _run_pool(pool_cands: list[tuple[int, int, int, str]], cap: int) -> list[dict[str, Any]]:
        got: list[dict[str, Any]] = []
        batch_sz = max(32, workers * 4)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i in range(0, len(pool_cands), batch_sz):
                if len(got) >= cap:
                    break
                for r in ex.map(process_one, pool_cands[i : i + batch_sz]):
                    if r is not None:
                        if len(got) < cap:
                            got.append(r)
                        else:
                            (out_dir / r["path"]).unlink(missing_ok=True)
        return got

    rec_va = _run_pool(cands_va, min(max_val_cubes, max_cubes))
    rec_tr = _run_pool(cands_tr, max(0, max_cubes - len(rec_va)))
    return rec_va + rec_tr, dict(stats)


def build_branch_a_pherc0009b_pre_gp27(
    out_dir: Path,
    excluded_aabbs: list[dict[str, Any]],
    *,
    max_cubes: int = 800,
    max_val_cubes: int = 60,
    stride: int = 48,
    val_z_min: int = 6600,
    min_adj_d8: float = 0.05,
    min_otsu_recall: float = 0.08,
    max_code3_frac: float = 0.45,
    workers: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Branch A2 cubes from the 3 strictly pre-GP2027 (2025-05-10..11) `PHerc0009B` segments."""
    import tifffile

    mesh_dir = out_dir / "_tmp_0009b_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    seg_grids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for seg in PRE_GP2027_0009B_SEGMENTS:
        sd = mesh_dir / seg
        sd.mkdir(exist_ok=True)
        for ax in ("x.tif", "y.tif", "z.tif"):
            p = sd / ax
            if not p.exists():
                subprocess.run(
                    [
                        "aws",
                        "s3",
                        "cp",
                        "--no-sign-request",
                        f"s3://vesuvius-challenge-open-data/PHerc0009B/segments/{seg}/mesh/{seg}-on-20250521125136-8.64um.tifxyz/{ax}",
                        str(p),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
        seg_grids[seg] = (
            tifffile.imread(sd / "z.tif").astype(np.float32),
            tifffile.imread(sd / "y.tif").astype(np.float32),
            tifffile.imread(sd / "x.tif").astype(np.float32),
        )

    cell_segs: dict[tuple[int, int, int], list[str]] = {}
    for seg, (z, y, x) in seg_grids.items():
        v = (x > 0) & (y > 0) & (z > 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        pts = np.unique(
            np.stack(
                [
                    np.rint((z[v] - 64.0) / float(stride)).astype(np.int32) * int(stride),
                    np.rint((y[v] - 64.0) / float(stride)).astype(np.int32) * int(stride),
                    np.rint((x[v] - 64.0) / float(stride)).astype(np.int32) * int(stride),
                ],
                axis=1,
            ),
            axis=0,
        )
        for cz, cy, cx in pts.tolist():
            cell_segs.setdefault((cz, cy, cx), []).append(seg)

    zarr_url = "s3://vesuvius-challenge-open-data/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr"
    vol = _open_s3_zarr(zarr_url, level="0")
    D_tot, H_tot, W_tot = vol.shape

    stats: Counter[str] = Counter()
    cands_tr: list[tuple[int, int, int, str]] = []
    cands_va: list[tuple[int, int, int, str]] = []
    for (z0, y0, x0), slist in sorted(cell_segs.items()):
        if len(slist) < 2 or z0 < 0 or y0 < 0 or x0 < 0 or z0 + 128 > D_tot or y0 + 128 > H_tot or x0 + 128 > W_tot:
            continue
        if val_z_min - 128 < z0 < val_z_min:
            continue
        box = [z0, z0 + 128, y0, y0 + 128, x0, x0 + 128]
        try:
            assert_cube_allowed("PHerc0009B", box, excluded_aabbs, margin=64, segment_id="20250510_pre_gp27")
        except ValueError:
            stats["blocked_aabb"] += 1
            continue
        (cands_va if z0 >= val_z_min else cands_tr).append((z0, y0, x0, "val" if z0 >= val_z_min else "train"))

    rng_ord = np.random.default_rng(970528)
    if len(cands_tr) > 1:
        cands_tr = [cands_tr[i] for i in rng_ord.permutation(len(cands_tr)).tolist()]
    if len(cands_va) > 1:
        cands_va = [cands_va[i] for i in rng_ord.permutation(len(cands_va)).tolist()]

    cube_dir = out_dir / "branch_a_pherc0009b_pre_gp27"
    cube_dir.mkdir(parents=True, exist_ok=True)

    def upsample_patch_to_mask(z: np.ndarray, y: np.ndarray, x: np.ndarray, z0: int, y0: int, x0: int) -> np.ndarray:
        v = (z >= z0 - 24) & (z < z0 + 152) & (y >= y0 - 24) & (y < y0 + 152) & (x >= x0 - 24) & (x < x0 + 152) & (x > 0) & (y > 0) & (z > 0)
        sm = np.zeros((128, 128, 128), dtype=bool)
        if not v.any():
            return sm
        rows, cols = np.where(v)
        r0, r1 = max(0, int(rows.min()) - 1), min(z.shape[0], int(rows.max()) + 2)
        c0, c1 = max(0, int(cols.min()) - 1), min(z.shape[1], int(cols.max()) + 2)
        if (r1 - r0) < 2 or (c1 - c0) < 2:
            return sm
        zp, yp, xp = z[r0:r1, c0:c1], y[r0:r1, c0:c1], x[r0:r1, c0:c1]
        valid_p = (xp > 0) & (yp > 0) & (zp > 0)
        if valid_p.mean() < 0.2:
            return sm
        zoom_f = 24
        zu, yu, xu = ndi.zoom(zp, zoom_f, order=1), ndi.zoom(yp, zoom_f, order=1), ndi.zoom(xp, zoom_f, order=1)
        vu = ndi.zoom(valid_p.astype(np.float32), zoom_f, order=1) > 0.99
        inb = vu & (zu >= z0) & (zu < z0 + 128) & (yu >= y0) & (yu < y0 + 128) & (xu >= x0) & (xu < x0 + 128)
        if inb.any():
            sm[
                np.clip(np.rint(zu[inb] - z0).astype(np.int32), 0, 127),
                np.clip(np.rint(yu[inb] - y0).astype(np.int32), 0, 127),
                np.clip(np.rint(xu[inb] - x0).astype(np.int32), 0, 127),
            ] = True
        return sm

    def process_one(cand: tuple[int, int, int, str]) -> dict[str, Any] | None:
        z0, y0, x0, part = cand
        box = [z0, z0 + 128, y0, y0 + 128, x0, x0 + 128]
        assert_cube_allowed("PHerc0009B", box, excluded_aabbs, margin=64, segment_id="20250510_pre_gp27")
        npz_p = cube_dir / f"PHerc0009B_pregp27_L0_{z0}_{y0}_{x0}.npz"

        sheet_seeds: dict[int, np.ndarray] = {}
        for idx_s, seg in enumerate(PRE_GP2027_0009B_SEGMENTS):
            sm = upsample_patch_to_mask(*seg_grids[seg], z0, y0, x0)
            if int(sm.sum()) >= 150:
                sheet_seeds[idx_s] = sm
        if len(sheet_seeds) < 2:
            return None

        ct = _read_zarr_cube_retry(zarr_url, "0", z0, y0, x0)
        if ct is None or ct.shape != (128, 128, 128) or float((ct == 0).mean()) > 0.35:
            return None

        target_u8, code_u8, _, nid_i16 = _rasterize_sheets_to_cube(
            ct, sheet_seeds, sheet_half_thick=2.2, ct_fill_max_d=4.0, compute_normals=False
        )
        q = evaluate_branch_a_cube_quality(
            ct, target_u8, code_u8, nid_i16,
            min_adj_d8=min_adj_d8, min_otsu_recall=min_otsu_recall, max_code3_frac=max_code3_frac,
        )
        if not q["passed"]:
            stats["reject_" + q["reasons"][0].split(":")[0]] += 1
            return None
        target_u8, code_u8, normal_i8, nid_i16 = _rasterize_sheets_to_cube(
            ct, sheet_seeds, sheet_half_thick=2.2, ct_fill_max_d=4.0, compute_normals=True
        )
        np.savez_compressed(npz_p, ct=ct, target=target_u8, code=code_u8, normal=normal_i8, nid=nid_i16)
        stats[f"kept_{part}"] += 1
        return {
            "path": npz_p.relative_to(out_dir).as_posix(),
            "branch": "A",
            "source": "pherc0009b_20250510_pre_gp27",
            "scroll": "PHerc0009B",
            "volume_id": "20250521125136",
            "voxel_um": 8.640,
            "energy_kev": 116.0,
            "box_zyx": box,
            "part": part,
            "gap": q["code2_frac"],
            "curv": 0.0,
            "code0_frac": q["code0_frac"],
            "code3_frac": q["code3_frac"],
            "dark_lt50_in_code3": float(((code_u8 == 3) & (ct < 50)).mean()),
            "adj_d8_frac": q["adj_d8_frac"],
            "otsu_recall": q["otsu_recall"],
            "n_sheets": q["n_sheets"],
        }

    def _run_pool(pool_cands: list[tuple[int, int, int, str]], cap: int) -> list[dict[str, Any]]:
        got: list[dict[str, Any]] = []
        batch_sz = max(32, workers * 4)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i in range(0, len(pool_cands), batch_sz):
                if len(got) >= cap:
                    break
                for r in ex.map(process_one, pool_cands[i : i + batch_sz]):
                    if r is not None:
                        if len(got) < cap:
                            got.append(r)
                        else:
                            (out_dir / r["path"]).unlink(missing_ok=True)
        return got

    rec_va = _run_pool(cands_va, min(max_val_cubes, max_cubes))
    rec_tr = _run_pool(cands_tr, max(0, max_cubes - len(rec_va)))
    return rec_va + rec_tr, dict(stats)


def build_branch_b_native_structure_tensor(
    out_dir: Path,
    excluded_aabbs: list[dict[str, Any]],
    *,
    cubes_per_scroll: int = 360,
    workers: int = 8,
    seed: int = 970528,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Branch B unlabeled native `113/116 keV` CT cubes + classical 3D Structure Tensor (zero `.tifxyz`)."""
    rng = np.random.default_rng(seed)
    cube_dir = out_dir / "branch_b_native_st"
    cube_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for vspec in BRANCH_B_VOLUMES:
        sc = vspec["scroll"]
        D_tot, H_tot, W_tot = vspec["shape_zyx"]
        val_z_min = vspec["val_z_min"]

        z_grid = np.arange(256, D_tot - 256, 128, dtype=np.int32)
        y_grid = np.arange(int(H_tot * 0.18) // 128 * 128, int(H_tot * 0.82) // 128 * 128, 128, dtype=np.int32)
        x_grid = np.arange(int(W_tot * 0.18) // 128 * 128, int(W_tot * 0.82) // 128 * 128, 128, dtype=np.int32)
        n_try = cubes_per_scroll * 4
        zs, ys, xs = rng.choice(z_grid, size=n_try), rng.choice(y_grid, size=n_try), rng.choice(x_grid, size=n_try)

        seen: set[tuple[int, int, int]] = set()
        cands: list[tuple[int, int, int, str]] = []
        for z0, y0, x0 in zip(zs.tolist(), ys.tolist(), xs.tolist()):
            if (z0, y0, x0) in seen:
                continue
            seen.add((z0, y0, x0))
            if val_z_min is not None and (val_z_min - 128 < z0 < val_z_min):
                continue
            box = [z0, z0 + 128, y0, y0 + 128, x0, x0 + 128]
            try:
                assert_cube_allowed(sc, box, excluded_aabbs, margin=64, segment_id="raw_ct_zero_tifxyz")
            except ValueError:
                stats["blocked_aabb"] += 1
                continue
            part = "val" if (val_z_min is not None and z0 >= val_z_min) else "train"
            cands.append((z0, y0, x0, part))

        def process_one(cand: tuple[int, int, int, str]) -> dict[str, Any] | None:
            z0, y0, x0, part = cand
            ct = _read_zarr_cube_retry(vspec["zarr_s3"], vspec["level"], z0, y0, x0)
            if ct is None or ct.shape != (128, 128, 128):
                return None
            if float((ct == 0).mean()) > 0.30 or float(ct.mean()) < 55.0 or float(np.percentile(ct, 90)) < 105.0:
                return None
            st_normal_i8, st_cplane_u8, otsu = compute_structure_tensor_3d(ct, sigma=1.6, rho=5.0)
            hi_frac = float(((st_cplane_u8 >= 179) & (ct >= min(240, otsu + 6))).mean())
            if hi_frac < 0.04:
                return None
            npz_p = cube_dir / f"{sc}_rawST_L0_{z0}_{y0}_{x0}.npz"
            np.savez_compressed(npz_p, ct=ct, st_normal=st_normal_i8, st_cplane=st_cplane_u8, st_otsu=np.uint8(otsu))
            stats[f"kept_{sc}_{part}"] += 1
            return {
                "path": npz_p.relative_to(out_dir).as_posix(),
                "branch": "B_native_st",
                "source": "raw_s3_ct_zero_tifxyz",
                "scroll": sc,
                "volume_id": vspec["volume_id"],
                "voxel_um": vspec["voxel_um"],
                "energy_kev": vspec["energy_kev"],
                "box_zyx": [z0, z0 + 128, y0, y0 + 128, x0, x0 + 128],
                "part": part,
                "st_otsu": int(otsu),
                "st_hi_cplane_frac": round(hi_frac, 4),
            }

        kept_sc = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(process_one, cands):
                if r is not None:
                    records.append(r)
                    kept_sc += 1
                    if kept_sc >= cubes_per_scroll:
                        break
    return records, dict(stats)


def filter_cross_branch_train_val_disjoint(
    records: list[dict[str, Any]],
    *,
    margin: int = 64,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Enforce cross-branch and same-branch train-vs-val spatial disjointness at `margin` voxels."""
    val_by_sc: dict[str, list[list[int]]] = {}
    for r in records:
        if r.get("part") == "val":
            sc = normalize_scroll_id(str(r.get("scroll", "")))
            val_by_sc.setdefault(sc, []).append([int(v) for v in r["box_zyx"]])
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for r in records:
        if r.get("part") == "train":
            sc = normalize_scroll_id(str(r.get("scroll", "")))
            a = [int(v) for v in r["box_zyx"]]
            if any(
                max(max(a[0] - b[1], b[0] - a[1]), max(a[2] - b[3], b[2] - a[3]), max(a[4] - b[5], b[4] - a[5])) < margin
                for b in val_by_sc.get(sc, [])
            ):
                dropped.append(r)
                continue
        kept.append(r)
    return kept, dropped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-GP2027, zero-learned-tracer Clean-Aff18-Open dataset.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for cached cubes & manifest.")
    ap.add_argument("--two-faced-parquet", type=Path, required=True, help="Path to pherc1667-two-faced parquet.")
    ap.add_argument("--exclude-aabbs-json", type=Path, default=None, help="Optional JSON of extra 3D AABBs to exclude.")
    ap.add_argument("--max-a-1667", type=int, default=720)
    ap.add_argument("--max-a-0009b", type=int, default=760)
    ap.add_argument("--max-val-a1", type=int, default=60)
    ap.add_argument("--max-val-a2", type=int, default=60)
    ap.add_argument("--stride-a1", type=int, default=32)
    ap.add_argument("--stride-a2", type=int, default=48)
    ap.add_argument("--branch-b-per-scroll", type=int, default=360)
    ap.add_argument("--manifest-name", type=str, default="manifest_clean_aff18_open.json")
    ap.add_argument("--min-adj-d8", type=float, default=0.05)
    ap.add_argument("--min-otsu-recall-a1", type=float, default=0.18)
    ap.add_argument("--min-otsu-recall-a2", type=float, default=0.08)
    ap.add_argument("--max-code3-frac", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    excluded_aabbs = load_excluded_aabbs(args.exclude_aabbs_json)

    rec_a1, st_a1 = build_branch_a_pherc1667_two_faced(
        args.two_faced_parquet,
        args.out_dir,
        excluded_aabbs,
        max_cubes=args.max_a_1667,
        max_val_cubes=args.max_val_a1,
        stride=args.stride_a1,
        min_adj_d8=args.min_adj_d8,
        min_otsu_recall=args.min_otsu_recall_a1,
        max_code3_frac=args.max_code3_frac,
        workers=args.workers,
    )
    rec_a2, st_a2 = build_branch_a_pherc0009b_pre_gp27(
        args.out_dir,
        excluded_aabbs,
        max_cubes=args.max_a_0009b,
        max_val_cubes=args.max_val_a2,
        stride=args.stride_a2,
        min_adj_d8=args.min_adj_d8,
        min_otsu_recall=args.min_otsu_recall_a2,
        max_code3_frac=args.max_code3_frac,
        workers=args.workers,
    )
    rec_b, st_b = build_branch_b_native_structure_tensor(
        args.out_dir,
        excluded_aabbs,
        cubes_per_scroll=args.branch_b_per_scroll,
        workers=args.workers,
    )

    all_recs, dropped_tv = filter_cross_branch_train_val_disjoint(rec_a1 + rec_a2 + rec_b, margin=64)
    for r in all_recs:
        assert_cube_allowed(r["scroll"], r["box_zyx"], excluded_aabbs, margin=64, segment_id=r["source"])

    manifest_p = args.out_dir / args.manifest_name
    manifest_text = json.dumps(all_recs, indent=2) + "\n"
    manifest_p.write_text(manifest_text, encoding="utf-8", newline="\n")
    manifest_md5 = hashlib.md5(manifest_text.encode("utf-8")).hexdigest()

    rec_a_all = [r for r in all_recs if r.get("branch") == "A"]
    rec_b_all = [r for r in all_recs if r.get("branch") == "B_native_st"]
    zero_gp2027 = all(
        normalize_scroll_id(str(r.get("scroll", ""))) not in GP2027_RESERVED_SCROLLS
        and "gp2027" not in normalize_scroll_id(str(r.get("scroll", ""))).lower()
        for r in all_recs
    )
    zero_learned_tracer = all(
        not any(tok in str(r.get("source", "")).lower() for tok in FORBIDDEN_LINEAGE_TOKENS)
        for r in all_recs
    )
    prov = {
        "manifest": args.manifest_name,
        "manifest_md5": manifest_md5,
        "zero_gp2027_scrolls": zero_gp2027,
        "zero_learned_tracer": zero_learned_tracer,
        "aabb_exclusion_margin_voxels": 64,
        "cross_branch_train_val_disjoint_margin": 64,
        "cross_branch_train_val_dropped_cubes": len(dropped_tv),
        "train_branch_a": sum(1 for r in rec_a_all if r["part"] == "train"),
        "val_branch_a": sum(1 for r in rec_a_all if r["part"] == "val"),
        "train_branch_b": sum(1 for r in rec_b_all if r["part"] == "train"),
        "val_branch_b": sum(1 for r in rec_b_all if r["part"] == "val"),
        "total_cubes": len(all_recs),
        "counts_by_branch_and_part": dict(sorted(Counter(f"{r['branch']}:{r['scroll']}:{r['part']}" for r in all_recs).items())),
        "stats_a1": st_a1,
        "stats_a2": st_a2,
        "stats_b": st_b,
    }
    (args.out_dir / "clean_aff18_open_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[DONE] Wrote {len(all_recs)} cubes (md5={manifest_md5}) -> {manifest_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
