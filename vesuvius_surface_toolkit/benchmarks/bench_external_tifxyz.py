"""External Non-Circular Benchmark: Atlas-Aff18 + layer_separator_3d + Normal-Bundle GASP vs AtlasMiniH (MIT).

Benchmarks 3D unrolling & surface enhancement strictly on PUBLIC, NON-EMBARGOED Vesuvius scrolls:
  - PHerc0211 (9.362 um native — public human-verified mesh + HerculeX baseline)
  - PHerc0846A (9.362 um native — public double-180 deg S-fold at X=2862, Y=3665, Z=13166)
  - Scroll 1 / PHercParis4 (1.129 um pyramid L3 = 9.032 um — public core)
  - PHerc1447 (8.640 um native — public crushed core failure region)

Scientific Integrity & Fixes Incorporated:
  - Native 1.0 vx/px sampling for both `mesh-audit` and `volume-unroll`.
  - Non-circular downstream ink scoring via frozen external Reader V4 (`--reader-v4-ckpt`).
  - Per-voxel hemisphere sign-alignment when blending overlapping 128^3 unsigned normals
    (prevents +n/-n cancellation), using verified atlas-mini-h `(ch0=nx, ch1=ny, ch2=nz)` order.

Zero hardcoded machine paths: configure checkpoints, Zarr URLs, and library paths via CLI or env vars.
"""
from __future__ import annotations

import argparse
import ctypes
import heapq
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent

from vesuvius_surface_toolkit.auto_enhance import (
    FastScrollZarr,
    _load_atlas_module,
    build_atlas_plus,
    check_pr2686_scale_guard,
    compute_non_valley_corridor,
    compute_valley_crossing_pct,
    detect_fiber_tilt_deg,
    ensure_uint8_ct_scale,
    g3_hv_corridor_refine,
    sparse_surface_atlas_eval,
)

# Public, non-embargoed Vesuvius scroll presets ONLY.
PUBLIC_SCROLL_PRESETS: dict[str, dict] = {
    "PHerc0211": {
        "zarr": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr",
        "level": "0",
        "voxel_um": 9.362,
        "roi": (9000, 3200, 3200, 128, 512, 512),
        "in_atlas15k_scroll": True,
        "overlaps_atlas15k_train_cubes": False,
    },
    "PHerc0846A_sfold": {
        "zarr": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr",
        "level": "0",
        "voxel_um": 9.362,
        # Public double-180 deg S-fold centered at (X=2862, Y=3665, Z=13166)
        "roi": (13102, 3409, 2542, 128, 512, 640),
        "in_atlas15k_scroll": True,
        "overlaps_atlas15k_train_cubes": False,
    },
    "Scroll1_core": {
        "zarr": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260608103018-1.129um-0.2m-78keV-masked.zarr",
        "level": "3",
        "voxel_um": 9.032,
        "roi": (3536, 2560, 2944, 128, 512, 512),
        "in_atlas15k_scroll": False,
        "overlaps_atlas15k_train_cubes": False,
    },
    "PHerc1447_hard": {
        "zarr": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "level": "0",
        "voxel_um": 8.640,
        # Public hard region debated by core unwrapping devs: centered at (X=3432, Y=2112, Z=11101)
        "roi": (11037, 1856, 3176, 128, 512, 512),
        "in_atlas15k_scroll": True,
        "overlaps_atlas15k_train_cubes": False,
    },
}


# ---------------------------------------------------------------------------
# Downstream External Ink Scorer (Frozen Third-Party DomRusso2/reader-v4)
# ---------------------------------------------------------------------------

def _load_reader_v4_isolated(ckpt_path: Path, villa_src: Path | None, device: torch.device) -> torch.nn.Module:
    """Load frozen third-party DomRusso2/reader-v4 checkpoint cleanly via ScrollPrize/villa."""
    import copy as _copy
    if villa_src is not None and villa_src.is_dir() and str(villa_src) not in sys.path:
        sys.path.insert(0, str(villa_src))
    if not hasattr(torch, "compiler"):
        class _DummyCompiler:
            @staticmethod
            def disable(fn=None, *a, **kw):
                return fn if fn is not None else (lambda f: f)
        torch.compiler = _DummyCompiler()  # type: ignore[attr-defined]
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    d = _copy.deepcopy(ck["config"])
    d["loss"] = None
    cfg = InkConfig.from_mapping(d)
    m = make_model(cfg).to(device).eval()
    m.load_state_dict(ck["model"], strict=True)
    return m


def _robust_mad_normalize(vol: np.ndarray, lower: float = 1.0, upper: float = 99.0) -> np.ndarray:
    """Self-contained percentile-clipped z-score normalization matching Reader V4 inference."""
    arr = np.asarray(vol, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = np.percentile(arr, [lower, upper])
    clipped = np.clip(arr, float(lo), float(hi))
    med = float(np.median(clipped))
    mad = float(np.median(np.abs(clipped - med))) * 1.4826
    std = mad if mad > 1e-5 else float(np.std(clipped))
    return ((clipped - med) / max(std, 1e-5)).astype(np.float32)


def _predict_reader_v4_2d(
    model: torch.nn.Module,
    v17: np.ndarray,
    device: torch.device,
    *,
    tile: int = 384,
    overlap: float = 0.35,
    reverse_z: bool = False,
) -> np.ndarray:
    """Run frozen external Reader V4 with native [p1, p99] robust normalization."""
    vol = v17[::-1].copy() if reverse_z else v17
    _, H, W = vol.shape
    pad_h = max(0, tile - H)
    pad_w = max(0, tile - W)
    if pad_h > 0 or pad_w > 0:
        vol = np.pad(vol, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, Hp, Wp = vol.shape

    stride = max(64, int(round(tile * (1.0 - overlap))))
    ys = list(range(0, max(1, Hp - tile + 1), stride))
    if ys[-1] != Hp - tile:
        ys.append(Hp - tile)
    xs = list(range(0, max(1, Wp - tile + 1), stride))
    if xs[-1] != Wp - tile:
        xs.append(Wp - tile)

    w1 = np.hanning(tile).astype(np.float32)
    w2 = np.maximum(w1[:, None] * w1[None, :], 1e-3).astype(np.float32)
    acc = np.zeros((Hp, Wp), dtype=np.float32)
    wacc = np.zeros((Hp, Wp), dtype=np.float32)
    coords = [(y, x) for y in ys for x in xs]
    bs = 8
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        for i in range(0, len(coords), bs):
            bc = coords[i : i + bs]
            batch = np.stack(
                [_robust_mad_normalize(vol[:, y : y + tile, x : x + tile], lower=1.0, upper=99.0) for y, x in bc],
                axis=0,
            )
            t = torch.from_numpy(batch[:, None]).to(device)
            out = model(t)
            logits = out["ink"] if isinstance(out, dict) else out
            probs = torch.sigmoid(logits)[:, 0].float().cpu().numpy()
            for j, (y, x) in enumerate(bc):
                acc[y : y + tile, x : x + tile] += probs[j] * w2
                wacc[y : y + tile, x : x + tile] += w2
    return (acc / np.maximum(wacc, 1e-6))[:H, :W].astype(np.float32)


class ExternalInkScorer:
    """Impartial downstream ink legibility scorer using frozen third-party `DomRusso2/reader-v4`."""

    def __init__(
        self,
        *,
        device: torch.device,
        reader_v4_ckpt: Path | None = None,
        villa_src: Path | None = None,
    ) -> None:
        self.device = device
        self.reader_v4_model: torch.nn.Module | None = None
        self.last_v4_best: np.ndarray | None = None

        if reader_v4_ckpt is not None and reader_v4_ckpt.is_file():
            self.reader_v4_model = _load_reader_v4_isolated(reader_v4_ckpt, villa_src, device)

        self.model_names = ["reader_v4_external"] if self.reader_v4_model is not None else []
        print(f"[ExternalInkScorer] Loaded {self.model_names}", flush=True)

    def score_stack(self, vol_zyx: np.ndarray, valid_mask: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
        """Score a native 1.0 vx/px (17, H, W) uint8 CT stack on forward & reversed Z faces."""
        if self.reader_v4_model is None:
            return {"ink_scored": False}, np.zeros(vol_zyx.shape[1:], dtype=np.float32)

        m = valid_mask if (valid_mask is not None and valid_mask.any()) else np.ones(vol_zyx.shape[1:], dtype=bool)
        metrics: dict = {"ink_scored": True, "ink_models": self.model_names, "ink_mode": "reader_v4_external"}
        v4_f = _predict_reader_v4_2d(self.reader_v4_model, vol_zyx, self.device, reverse_z=False)
        v4_r = _predict_reader_v4_2d(self.reader_v4_model, vol_zyx, self.device, reverse_z=True)
        vf, vr = v4_f[m], v4_r[m]
        f995, r995 = float(np.percentile(vf, 99.5)), float(np.percentile(vr, 99.5))
        v_best = v4_f if f995 >= r995 else v4_r
        v_opp = v4_r if f995 >= r995 else v4_f
        self.last_v4_best = v_best
        diff_1s = float(np.percentile(np.clip((v_best - v_opp)[m], 0.0, 1.0), 99.7))
        thin = np.maximum(0.0, cv2.GaussianBlur(v_best, (0, 0), 1.0) - cv2.GaussianBlur(v_best, (0, 0), 4.0))
        metrics.update({
            "reader_v4_best_p995": round(max(f995, r995), 4),
            "reader_v4_opp_p995": round(min(f995, r995), 4),
            "reader_v4_diff_1s": round(diff_1s, 4),
            "reader_v4_thin_p995": round(float(np.percentile(thin[m], 99.5)), 4),
        })
        return metrics, v_best


# ---------------------------------------------------------------------------
# Normal-Bundle GASP + Unsigned Normal Blending + Isometric Mesh Metrics
# ---------------------------------------------------------------------------

def verify_formal_manifold_grid(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray | None = None,
    save_tifxyz_dir: Path | None = None,
    voxel_um: float = 9.362,
) -> dict:
    """Formal discrete manifold topology audit + optional VC3D .tifxyz round-trip write/reload check.

    Computes 4-connected quad-mesh vertex/edge/face counts, Euler characteristic chi = V - E + F,
    degenerate/zero-area triangle count, finite-coordinate check, and VC3D round-trip reload parity.
    """
    H, W = x.shape
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if valid is not None:
        ok &= valid.astype(bool)
    q_ok = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    n_quads = int(q_ok.sum())
    if n_quads == 0:
        return {"manifold_quads": 0, "manifold_n_cc": 0, "euler_chi": 0, "n_degen_tris": 0, "vc3d_roundtrip_ok": False}

    # Count connected components of valid quads (4-connected)
    n_cc_q, _ = cv2.connectedComponents(q_ok.astype(np.uint8), connectivity=4)
    n_cc = int(n_cc_q - 1)

    # Exact Euler characteristic chi = V - E + F on valid quad mesh (F = n_quads)
    v_used = np.zeros((H, W), dtype=bool)
    v_used[:-1, :-1] |= q_ok
    v_used[:-1, 1:] |= q_ok
    v_used[1:, :-1] |= q_ok
    v_used[1:, 1:] |= q_ok
    V = int(v_used.sum())
    eh = np.zeros((H, W - 1), dtype=bool)
    eh[:-1, :] |= q_ok
    eh[1:, :] |= q_ok
    ev = np.zeros((H - 1, W), dtype=bool)
    ev[:, :-1] |= q_ok
    ev[:, 1:] |= q_ok
    E = int(eh.sum()) + int(ev.sum())
    chi = V - E + n_quads

    # Check non-degenerate triangles on each valid quad
    P = np.stack([x, y, z], axis=-1).astype(np.float64)
    p00, p01, p10, p11 = P[:-1, :-1][q_ok], P[:-1, 1:][q_ok], P[1:, :-1][q_ok], P[1:, 1:][q_ok]
    a1 = 0.5 * np.linalg.norm(np.cross(p01 - p00, p11 - p00), axis=-1)
    a2 = 0.5 * np.linalg.norm(np.cross(p11 - p00, p10 - p00), axis=-1)
    n_degen = int((a1 <= 1e-6).sum() + (a2 <= 1e-6).sum())

    vc3d_ok = True
    if save_tifxyz_dir is not None:
        save_tifxyz_dir.mkdir(parents=True, exist_ok=True)
        xf = np.where(ok, x, -1.0).astype(np.float32)
        yf = np.where(ok, y, -1.0).astype(np.float32)
        zf = np.where(ok, z, -1.0).astype(np.float32)
        tifffile.imwrite(save_tifxyz_dir / "x.tif", xf)
        tifffile.imwrite(save_tifxyz_dir / "y.tif", yf)
        tifffile.imwrite(save_tifxyz_dir / "z.tif", zf)
        # Compute exact median 3D spacing so exported meta.json passes PR #2686 scale guard
        oku = ok[:, :-1] & ok[:, 1:]
        okv = ok[:-1, :] & ok[1:, :]
        xs_s = np.where(ok, x, 0.0)
        ys_s = np.where(ok, y, 0.0)
        zs_s = np.where(ok, z, 0.0)
        du = np.sqrt(np.diff(xs_s, axis=1) ** 2 + np.diff(ys_s, axis=1) ** 2 + np.diff(zs_s, axis=1) ** 2)
        dv = np.sqrt(np.diff(xs_s, axis=0) ** 2 + np.diff(ys_s, axis=0) ** 2 + np.diff(zs_s, axis=0) ** 2)
        med_u = float(np.median(du[oku])) if oku.any() else 1.0
        med_v = float(np.median(dv[okv])) if okv.any() else 1.0
        meta = {
            "type": "seg",
            "format": "tifxyz",
            "scale": [round(1.0 / max(med_u, 1e-3), 6), round(1.0 / max(med_v, 1e-3), 6)],
            "voxel_um": float(voxel_um),
        }
        (save_tifxyz_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Round-trip reload verification
        xr = tifffile.imread(save_tifxyz_dir / "x.tif")
        yr = tifffile.imread(save_tifxyz_dir / "y.tif")
        zr = tifffile.imread(save_tifxyz_dir / "z.tif")
        vc3d_ok = bool(
            xr.shape == xf.shape
            and np.allclose(xr[ok], xf[ok], atol=1e-4)
            and np.allclose(yr[ok], yf[ok], atol=1e-4)
            and np.allclose(zr[ok], zf[ok], atol=1e-4)
        )

    return {
        "manifold_quads": n_quads,
        "manifold_n_cc": n_cc,
        "euler_chi": int(chi),
        "n_degen_tris": n_degen,
        "vc3d_roundtrip_ok": vc3d_ok,
    }


def blend_unsigned_normals_tile(
    n_acc_tile: np.ndarray,
    w_acc_tile: np.ndarray,
    n_pred: np.ndarray,
    w3: np.ndarray,
) -> np.ndarray:
    """Sign-align unsigned 3D unit normals `(3, Z, Y, X)` before weighted blending across overlapping tiles.

    atlas-mini-h / AtlasMiniHPlus predict normals up to sign (`n` == `-n`) in `(ch0=nx, ch1=ny, ch2=nz)`
    order. Flipping `-n_pred` wherever `dot(n_acc, n_pred) < 0` prevents destructive cancellation in seams!
    """
    dot = (n_acc_tile * n_pred).sum(axis=0)
    flip = (w_acc_tile > 1e-6) & (dot < 0.0)
    n_aligned = np.where(flip[None], -n_pred, n_pred)
    return n_acc_tile + n_aligned * w3[None]


def solve_gasp_average_linkage(
    n_nodes: int,
    hard_mutex_pairs: list[tuple[int, int]],
    signed_edges: list[tuple[int, int, float, float, float]],
    merge_thr: float = 0.05,
    rep_mult: float = 1.6,
) -> tuple[list[int], int, int]:
    """Bailoni et al. (2022) GASP Signed Average-Linkage Agglomeration with Hard Normal-Bundle Mutex."""
    parent = list(range(n_nodes))
    alive = [True] * n_nodes
    mutex = [set() for _ in range(n_nodes)]
    adj: list[dict[int, list[float]]] = [{} for _ in range(n_nodes)]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in hard_mutex_pairs:
        if u != v and 0 <= u < n_nodes and 0 <= v < n_nodes:
            mutex[u].add(v)
            mutex[v].add(u)

    for u, v, sa, sr, cnt in signed_edges:
        if u == v or u < 0 or v < 0 or u >= n_nodes or v >= n_nodes:
            continue
        if not (math.isfinite(sa) and math.isfinite(sr) and math.isfinite(cnt) and cnt > 0.0):
            continue
        if v in adj[u]:
            adj[u][v][0] += sa
            adj[u][v][1] += sr
            adj[u][v][2] += cnt
            adj[v][u][0] += sa
            adj[v][u][1] += sr
            adj[v][u][2] += cnt
        else:
            adj[u][v] = [float(sa), float(sr), float(cnt)]
            adj[v][u] = [float(sa), float(sr), float(cnt)]

    heap: list[tuple[float, int, int, float]] = []
    for u in range(n_nodes):
        for v, (sa, sr, cnt) in adj[u].items():
            if u < v and v not in mutex[u]:
                w_avg = (sa - rep_mult * sr) / max(cnt, 1e-6)
                if w_avg > merge_thr:
                    heapq.heappush(heap, (-(w_avg + 0.015 * float(np.log1p(cnt))), u, v, cnt))

    n_merged = 0
    n_blocked = 0
    while heap:
        _, u, v, pushed_cnt = heapq.heappop(heap)
        ru, rv = find(u), find(v)
        if ru == rv or not alive[ru] or not alive[rv]:
            continue
        edge = adj[ru].get(rv)
        if edge is None:
            continue
        sa, sr, cnt = edge
        if abs(cnt - pushed_cnt) > 1e-6:
            continue
        if rv in mutex[ru]:
            n_blocked += 1
            continue
        w_avg = (sa - rep_mult * sr) / max(cnt, 1e-6)
        if w_avg <= merge_thr:
            continue

        if len(adj[ru]) + len(mutex[ru]) < len(adj[rv]) + len(mutex[rv]):
            ru, rv = rv, ru
        parent[rv] = ru
        alive[rv] = False
        adj[ru].pop(rv, None)
        adj[rv].pop(ru, None)

        for m in mutex[rv]:
            rm = find(m)
            if rm == ru or not alive[rm]:
                continue
            mutex[ru].add(rm)
            mutex[rm].discard(rv)
            mutex[rm].add(ru)
        mutex[rv].clear()

        for nb, (nsa, nsr, ncnt) in adj[rv].items():
            rnb = find(nb)
            if rnb == ru or not alive[rnb]:
                continue
            adj[rnb].pop(rv, None)
            if rnb in adj[ru]:
                e = adj[ru][rnb]
                e[0] += nsa
                e[1] += nsr
                e[2] += ncnt
                adj[rnb][ru] = e[:]
            else:
                adj[ru][rnb] = [nsa, nsr, ncnt]
                adj[rnb][ru] = [nsa, nsr, ncnt]
            if rnb not in mutex[ru]:
                e = adj[ru][rnb]
                w_new = (e[0] - rep_mult * e[1]) / max(e[2], 1e-6)
                if w_new > merge_thr:
                    heapq.heappush(heap, (-(w_new + 0.015 * np.log1p(e[2])), ru, rnb, e[2]))
        adj[rv].clear()
        n_merged += 1

    return [find(i) for i in range(n_nodes)], n_merged, n_blocked


def compute_tifxyz_geometry_metrics(tdir: Path, voxel_um: float = 9.362) -> dict:
    """Compute exact 3D area (cm^2), iso_u, iso_v, and PR #2686 compliance of any tifxyz mesh."""
    x = tifffile.imread(tdir / "x.tif").astype(np.float32)
    y = tifffile.imread(tdir / "y.tif").astype(np.float32)
    z = tifffile.imread(tdir / "z.tif").astype(np.float32)
    ok = valid_tifxyz_mask(x, y, z)
    xs_m = np.where(ok, x, 0.0)
    ys_m = np.where(ok, y, 0.0)
    zs_m = np.where(ok, z, 0.0)
    du = np.sqrt(np.diff(xs_m, axis=1) ** 2 + np.diff(ys_m, axis=1) ** 2 + np.diff(zs_m, axis=1) ** 2)
    dv = np.sqrt(np.diff(xs_m, axis=0) ** 2 + np.diff(ys_m, axis=0) ** 2 + np.diff(zs_m, axis=0) ** 2)
    oku = ok[:, :-1] & ok[:, 1:]
    okv = ok[:-1, :] & ok[1:, :]
    med_u = float(np.median(du[oku])) if oku.any() else 0.0
    med_v = float(np.median(dv[okv])) if okv.any() else 0.0
    iso_u = float((np.abs(du[oku] - med_u) <= 0.10 * max(med_u, 1e-6)).mean() * 100.0) if oku.any() else 0.0
    iso_v = float((np.abs(dv[okv] - med_v) <= 0.10 * max(med_v, 1e-6)).mean() * 100.0) if okv.any() else 0.0

    okq = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    if okq.any():
        ux = x[:-1, 1:] - x[:-1, :-1]
        uy = y[:-1, 1:] - y[:-1, :-1]
        uz = z[:-1, 1:] - z[:-1, :-1]
        vx = x[1:, :-1] - x[:-1, :-1]
        vy = y[1:, :-1] - y[:-1, :-1]
        vz = z[1:, :-1] - z[:-1, :-1]
        cx = uy * vz - uz * vy
        cy = uz * vx - ux * vz
        cz = ux * vy - uy * vx
        area_vx2 = float(np.sqrt(cx * cx + cy * cy + cz * cz)[okq].sum())
    else:
        area_vx2 = 0.0
    area_cm2 = area_vx2 * (voxel_um * 1e-4) ** 2
    return {
        "grid_shape": [int(x.shape[0]), int(x.shape[1])],
        "area_cm2": round(area_cm2, 3),
        "med_step_u_vx": round(med_u, 2),
        "med_step_v_vx": round(med_v, 2),
        "iso_u_pct": round(iso_u, 2),
        "iso_v_pct": round(iso_v, 2),
        "pr2686": check_pr2686_scale_guard(tdir) if (tdir / "meta.json").is_file() else None,
    }


def distance_to_reference_tifxyz(
    pts_xyz: np.ndarray,
    ref_tdir: Path,
    subsample: int = 2,
) -> dict:
    """Measure nearest-vertex 3D distance (in voxels) from candidate surface points to a human-verified mesh."""
    rx = tifffile.imread(ref_tdir / "x.tif").astype(np.float32)[::subsample, ::subsample]
    ry = tifffile.imread(ref_tdir / "y.tif").astype(np.float32)[::subsample, ::subsample]
    rz = tifffile.imread(ref_tdir / "z.tif").astype(np.float32)[::subsample, ::subsample]
    ok = valid_tifxyz_mask(rx, ry, rz)
    ref_pts = np.stack([rx[ok], ry[ok], rz[ok]], axis=1)
    if len(ref_pts) == 0 or len(pts_xyz) == 0:
        return {"ref_median_dist_vx": None, "ref_p95_dist_vx": None, "ref_pct_within_4_5vx": None}
    tree = cKDTree(ref_pts)
    dists, _ = tree.query(pts_xyz, k=1)
    return {
        "ref_median_dist_vx": round(float(np.median(dists)), 2),
        "ref_p95_dist_vx": round(float(np.percentile(dists, 95.0)), 2),
        "ref_pct_within_4_5vx": round(float((dists <= 4.5).mean() * 100.0), 2),
    }


# ---------------------------------------------------------------------------
# Mode 1: Mesh-Audit Benchmark (Native 1.0 vx/px, Unclipped 17-Slice Stack, Non-Circular H1)
# ---------------------------------------------------------------------------

def run_mesh_audit_benchmark(
    args: argparse.Namespace,
    zarr_url: str,
    zarr_level: str,
    voxel_um: float,
    scorer: ExternalInkScorer | None,
) -> list[dict]:
    """Compare raw community mesh vs stock AtlasMiniH vs Atlas-Aff18 surface verification & repair."""
    assert args.tifxyz is not None and args.tifxyz.is_dir(), "--tifxyz is required for mesh-audit mode"
    level_scale = float(2 ** int(zarr_level))
    voxel_um_l0 = float(voxel_um) / level_scale
    geom = compute_tifxyz_geometry_metrics(args.tifxyz, voxel_um=voxel_um_l0)
    results = []

    eval_specs: list[tuple[str, str]] = []
    for m in args.methods:
        if m == "atlas_mini_h":
            eval_specs.append(("atlas_mini_h", ""))
        elif m == "atlas_aff18":
            if not args.atlas_ckpt:
                print("[Bench] Skipping atlas_aff18 (pass --atlas-ckpt)", flush=True)
                continue
            eval_specs.append(("atlas_aff18", str(args.atlas_ckpt)))
        elif m == "herculex":
            continue

    raw_scored = False
    raw_ink_p995: float | None = None
    for name, ckpt in eval_specs:
        t0 = time.time()
        # Sample native 1.0 vx/px with ct_extra_pad=8 -> 33 slices so repaired 17-slice stack has ZERO clamping.
        ev = sparse_surface_atlas_eval(
            args.tifxyz,
            zarr_url,
            atlas_dir=args.atlas_dir,
            ckpt_path=ckpt,
            zarr_level=zarr_level,
            cache_dir=args.cache_dir,
            max_off=args.max_off,
            ct_extra_pad=8,
            uv_step=args.uv_step,
            max_native_side=args.max_native_side,
            device=args.device,
        )
        ct_stack = ev["ct_stack"]
        ct_full = ev["ct_stack_full"]
        ct_max_off = int(ev["ct_max_off"])
        b_stack = ev["b_stack"]
        valid = ev["valid"]
        vx_per_px = float(ev["effective_vx_per_px"])

        dz_atlas, dz_lo, dz_hi = compute_non_valley_corridor(
            b_stack, max_off=args.max_off, vx_per_px=vx_per_px, voxel_um=voxel_um_l0
        )
        dz_final, hv_span = g3_hv_corridor_refine(
            ct_stack, dz_atlas, dz_lo, dz_hi, max_off=args.max_off, vx_per_px=vx_per_px, voxel_um=voxel_um_l0
        )
        tilt_deg = detect_fiber_tilt_deg(ct_stack[args.max_off], voxel_um=voxel_um_l0 * vx_per_px)
        valley_cross_pct = compute_valley_crossing_pct(b_stack, dz_final, valid, max_off=args.max_off)
        dt = time.time() - t0

        abs_drift = np.abs(dz_atlas[valid])
        raw_drift_gt_45 = float((abs_drift > 4.5).mean() * 100.0) if valid.any() else 0.0

        # Build UNCLIPPED 17-slice stacks at native 1.0 vx/px for raw and repaired surfaces.
        H, W = dz_final.shape
        yy, xx = np.indices((H, W))
        raw_17 = ct_full[ct_max_off - 8 : ct_max_off + 9]
        k_center_full = np.rint(dz_final).astype(np.int32) + ct_max_off
        rep_17 = np.empty((17, H, W), dtype=np.uint8)
        for idx_d, off_d in enumerate(range(-8, 9)):
            kk = np.clip(k_center_full + off_d, 0, ct_full.shape[0] - 1)
            rep_17[idx_d] = ct_full[kk, yy, xx]

        k_b_rep = np.clip(np.rint(dz_final + args.max_off).astype(np.int32), 0, b_stack.shape[0] - 1)
        b_raw_mean = float(b_stack[args.max_off][valid].mean()) if valid.any() else 0.0
        b_rep_mean = float(b_stack[k_b_rep, yy, xx][valid].mean()) if valid.any() else 0.0
        aff_mean = float(ev["aff_local"][valid].mean()) if (ev["aff_local"] is not None and valid.any()) else None

        # Optional 3D geometric distance to published human-verified reference mesh (raw vs repaired.)
        ref_raw = {}
        ref_rep = {}
        if args.reference_tifxyz and args.reference_tifxyz.is_dir() and valid.any():
            step_sub = max(1, int(round(max(H, W) / 256.0)))
            vm = valid[::step_sub, ::step_sub]
            xn = ev["x_nat"][::step_sub, ::step_sub][vm]
            yn = ev["y_nat"][::step_sub, ::step_sub][vm]
            zn = ev["z_nat"][::step_sub, ::step_sub][vm]
            nxn = ev["nx_nat"][::step_sub, ::step_sub][vm]
            nyn = ev["ny_nat"][::step_sub, ::step_sub][vm]
            nzn = ev["nz_nat"][::step_sub, ::step_sub][vm]
            dzn = dz_final[::step_sub, ::step_sub][vm] * float(ev.get("level_scale", 1.0))
            ref_raw = distance_to_reference_tifxyz(np.stack([xn, yn, zn], axis=1), args.reference_tifxyz)
            ref_rep = distance_to_reference_tifxyz(
                np.stack([xn + dzn * nxn, yn + dzn * nyn, zn + dzn * nzn], axis=1),
                args.reference_tifxyz,
            )

        if "herculex" in args.methods and not raw_scored:
            raw_scored = True
            ink_raw = scorer.score_stack(raw_17, valid_mask=valid)[0] if scorer else {"ink_scored": False}
            raw_ink_p995 = ink_raw.get("reader_v4_best_p995")
            results.append({
                "method": "herculex_raw",
                "mode": "mesh-audit",
                "effective_vx_per_px": round(vx_per_px, 3),
                "raw_drift_gt_4_5vx_pct": round(raw_drift_gt_45, 2),
                "valley_crossing_pct": 0.0,
                "recovered_area_cm2": geom["area_cm2"],
                "iso_u_pct": geom["iso_u_pct"],
                "iso_v_pct": geom["iso_v_pct"],
                "mean_band_prob": round(b_raw_mean, 4),
                "band_prob_lift": 0.0,
                "mean_aff_local": round(aff_mean, 4) if aff_mean is not None else None,
                "g3_hv_span": round(hv_span, 2),
                "fiber_tilt_deg": round(tilt_deg, 1),
                "runtime_s": 0.0,
                **ref_raw,
                **ink_raw,
            })

        ink_rep = scorer.score_stack(rep_17, valid_mask=valid)[0] if scorer else {"ink_scored": False}
        ink_lift = (
            round(float(ink_rep["reader_v4_best_p995"]) - float(raw_ink_p995), 4)
            if (raw_ink_p995 is not None and ink_rep.get("reader_v4_best_p995") is not None)
            else None
        )
        results.append({
            "method": f"{name}_corridor_fix",
            "mode": "mesh-audit",
            "effective_vx_per_px": round(vx_per_px, 3),
            "raw_drift_gt_4_5vx_pct": round(raw_drift_gt_45, 2),
            "valley_crossing_pct": round(valley_cross_pct, 2),
            "recovered_area_cm2": geom["area_cm2"],
            "iso_u_pct": geom["iso_u_pct"],
            "iso_v_pct": geom["iso_v_pct"],
            "mean_band_prob": round(b_rep_mean, 4),
            "band_prob_lift": round(b_rep_mean - b_raw_mean, 4),
            "mean_aff_local": round(aff_mean, 4) if aff_mean is not None else None,
            "g3_hv_span": round(hv_span, 2),
            "fiber_tilt_deg": round(tilt_deg, 1),
            "runtime_s": round(dt, 2),
            "ink_p995_lift_vs_raw": ink_lift,
            **ref_rep,
            **ink_rep,
        })
    return results


# ---------------------------------------------------------------------------
# Mode 2: End-to-End 3D CT -> Normal-Bundle GASP -> Isometric tifxyz Benchmark
# ---------------------------------------------------------------------------

def _load_layer_separator_3d(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u8pp = ctypes.POINTER(u8p)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.mutex_watershed_3d.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p,
    ]
    lib.mutex_watershed_3d.restype = ctypes.c_int
    if hasattr(lib, "mutex_watershed_3d_full"):
        lib.mutex_watershed_3d_full.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p,
            u8pp, i32p, i32p, i32p, ctypes.c_int,
            f32p, f32p, f32p, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p,
        ]
        lib.mutex_watershed_3d_full.restype = ctypes.c_int
    return lib


def _extract_anti_hairpin_centerline(mask2d: np.ndarray, ds_nat: float = 2.0) -> tuple[np.ndarray | None, bool]:
    """Loop-free 8-connected BFS centerline returning (xy_curve, had_hairpin)."""
    ys, xs = np.where(mask2d)
    if len(ys) < 40:
        return None, False
    y0, y1 = max(0, int(ys.min()) - 2), min(mask2d.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(mask2d.shape[1], int(xs.max()) + 3)
    sub = cv2.morphologyEx(mask2d[y0:y1, x0:x1].astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n_cc, cc_l, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    if n_cc <= 1:
        return None, False
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = cc_l == best
    py, px = np.where(m)
    if len(py) < 40:
        return None, False
    Hs, Ws = m.shape
    id_map = np.full((Hs, Ws), -1, dtype=np.int32)
    id_map[py, px] = np.arange(len(py), dtype=np.int32)
    n = len(py)
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def bfs(src: int):
        d = np.full(n, -1, dtype=np.int32)
        par = np.full(n, -1, dtype=np.int32)
        d[src] = 0
        q = deque([src])
        far = src
        while q:
            u = q.popleft()
            far = u
            uy, ux = int(py[u]), int(px[u])
            for dy, dx in nbrs:
                vy, vx = uy + dy, ux + dx
                if 0 <= vy < Hs and 0 <= vx < Ws:
                    v = int(id_map[vy, vx])
                    if v >= 0 and d[v] < 0:
                        d[v] = d[u] + 1
                        par[v] = u
                        q.append(v)
        return far, d, par

    a, _, _ = bfs(0)
    b, d_ab, par = bfs(a)
    if int(d_ab[b]) < 25:
        return None, False
    path = []
    cur = b
    while cur != -1:
        path.append(cur)
        cur = int(par[cur])
    path.reverse()
    xy = np.stack([px[path] + x0, py[path] + y0], axis=1).astype(np.float32)
    xy[:, 0] = gaussian_filter1d(xy[:, 0], sigma=2.0, mode="nearest")
    xy[:, 1] = gaussian_filter1d(xy[:, 1], sigma=2.0, mode="nearest")
    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    s_cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = float(s_cum[-1])
    if tot < 40.0:
        return None, False
    n_pts = max(25, int(round(tot / ds_nat)))
    s_new = np.linspace(0.0, tot, n_pts, dtype=np.float32)
    out = np.stack([np.interp(s_new, s_cum, xy[:, 0]), np.interp(s_new, s_cum, xy[:, 1])], axis=1).astype(np.float32)

    tx = np.gradient(out[:, 0])
    ty = np.gradient(out[:, 1])
    tl = np.maximum(np.hypot(tx, ty), 1e-5)
    tx, ty = tx / tl, ty / tl
    tree = cKDTree(out)
    pairs = tree.query_pairs(r=32.0)
    had_hairpin = False
    cut_idx = len(out)
    for i, j in pairs:
        if j - i > 20 and (tx[i] * tx[j] + ty[i] * ty[j]) < -0.45:
            had_hairpin = True
            mid = (i + j) // 2
            if mid < cut_idx:
                cut_idx = mid
    if cut_idx < len(out):
        out = out[:cut_idx] if cut_idx >= len(out) - cut_idx else out[cut_idx:]
    return (out if len(out) >= 25 else None), had_hairpin


def _infer_roi_3d(
    vol: np.ndarray,
    model: torch.nn.Module,
    is_plus: bool,
    device: torch.device,
    side: int = 128,
    stride: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run Hann-blended 128^3 3D inference over a (Z, H, W) uint8 ROI with normal sign alignment."""
    Z0, H0, W0 = vol.shape
    pad_z = max(0, side - Z0)
    pad_y = max(0, side - H0)
    pad_x = max(0, side - W0)
    if pad_z > 0 or pad_y > 0 or pad_x > 0:
        vol_in = np.pad(vol, ((0, pad_z), (0, pad_y), (0, pad_x)), mode="edge")
    else:
        vol_in = vol
    Z, H, W = vol_in.shape

    def starts(n: int) -> list[int]:
        if n <= side:
            return [0]
        pts = list(range(0, n - side + 1, stride))
        if pts[-1] != n - side:
            pts.append(n - side)
        return pts

    w1 = np.hanning(side).astype(np.float32) * 0.9 + 0.1
    w3 = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32)
    b_acc = np.zeros((Z, H, W), dtype=np.float32)
    # Verified atlas-mini-h channel order: ch0=nx, ch1=ny, ch2=nz
    n_acc = np.zeros((3, Z, H, W), dtype=np.float32)
    a_acc = np.zeros((18, Z, H, W), dtype=np.float32) if is_plus else None
    w_acc = np.zeros((Z, H, W), dtype=np.float32)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
        tile_coords = [(zs, ys, xs) for zs in starts(Z) for ys in starts(H) for xs in starts(W)]
        eff_bs = 4 if device.type == "cuda" else 1
        for bi in range(0, len(tile_coords), eff_bs):
            batch_coords = tile_coords[bi : bi + eff_bs]
            blks = np.stack(
                [np.ascontiguousarray(vol_in[zs : zs + side, ys : ys + side, xs : xs + side]) for zs, ys, xs in batch_coords],
                axis=0,
            )
            t = ensure_uint8_ct_scale(torch.from_numpy(blks).to(device))
            if is_plus:
                b_log, n_pr, a_log, _ = model(t)
                assert a_acc is not None and a_log is not None
                a_np = torch.sigmoid(a_log).float().cpu().numpy()
            else:
                b_log, n_pr = model(t)
                a_np = None
            b_np = torch.sigmoid(b_log)[:, 0].float().cpu().numpy()
            n_np = n_pr.float().cpu().numpy()
            for idx_b, (zs, ys, xs) in enumerate(batch_coords):
                if a_np is not None:
                    assert a_acc is not None
                    a_acc[:, zs : zs + side, ys : ys + side, xs : xs + side] += a_np[idx_b] * w3[None]
                b_acc[zs : zs + side, ys : ys + side, xs : xs + side] += b_np[idx_b] * w3
                # Per-voxel sign alignment for unsigned normals before Hann blending
                n_acc[:, zs : zs + side, ys : ys + side, xs : xs + side] = blend_unsigned_normals_tile(
                    n_acc[:, zs : zs + side, ys : ys + side, xs : xs + side],
                    w_acc[zs : zs + side, ys : ys + side, xs : xs + side],
                    n_np[idx_b],
                    w3,
                )
                w_acc[zs : zs + side, ys : ys + side, xs : xs + side] += w3

    denom = np.maximum(w_acc, 1e-6)
    band = (b_acc / denom)[:Z0, :H0, :W0]
    norm = (n_acc / denom[None])[:, :Z0, :H0, :W0]
    nlen = np.maximum(np.sqrt((norm * norm).sum(axis=0, keepdims=True)), 1e-6)
    norm = norm / nlen
    aff = ((a_acc / denom[None])[:, :Z0, :H0, :W0]) if a_acc is not None else None
    return band, norm, aff


def run_volume_unroll_benchmark(
    args: argparse.Namespace,
    zarr_url: str,
    zarr_level: str,
    voxel_um: float,
    roi: tuple[int, int, int, int, int, int],
    scorer: ExternalInkScorer | None,
) -> list[dict]:
    """Compare raw AtlasMiniH vs Atlas-Aff18 + layer_separator_3d + Normal-Bundle GASP on a 3D CT ROI."""
    z0, y0, x0, Z, H, W = roi
    reader = FastScrollZarr(zarr_url, level=zarr_level, cache_root=args.cache_dir)
    print(f"[Bench volume-unroll] Reading ROI z=[{z0}:{z0+Z}], y=[{y0}:{y0+H}], x=[{x0}:{x0+W}]...", flush=True)
    vol_raw = reader.read(z0, z0 + Z, y0, y0 + H, x0, x0 + W)
    if vol_raw.dtype.kind == "u" and vol_raw.dtype.itemsize == 2:
        vol = np.rint(vol_raw.astype(np.float32) * (255.0 / 65535.0)).clip(0.0, 255.0).astype(np.uint8)
    elif vol_raw.dtype.kind == "i" and vol_raw.dtype.itemsize == 2:
        vf = vol_raw.astype(np.float32)
        if float(vf.min()) < 0.0:
            vf = (vf + 32768.0) * (255.0 / 65535.0)
        elif float(vf.max()) > 255.0:
            vf = vf * (255.0 / 32767.0)
        vol = np.ascontiguousarray(np.rint(vf).clip(0.0, 255.0), dtype=np.uint8)
    elif vol_raw.dtype != np.uint8:
        vol = np.ascontiguousarray(np.rint(vol_raw.astype(np.float32)).clip(0.0, 255.0), dtype=np.uint8)
    else:
        vol = np.ascontiguousarray(vol_raw, dtype=np.uint8)
    atlas_mod = _load_atlas_module(args.atlas_dir)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    lib = (
        _load_layer_separator_3d(args.layer_separator_lib)
        if (args.layer_separator_lib and args.layer_separator_lib.is_file())
        else None
    )
    if lib is None and any(m == "atlas_aff18" for m in args.methods):
        print(
            f"[WARN] layer_separator_3d library not found at {args.layer_separator_lib}; falling back to 2D connected components "
            "(18-ch affinities unused). Build via `bash csrc/build_layer_separator_3d.sh` and pass --layer-separator-lib.",
            flush=True,
        )

    results = []
    vis_panels: list[tuple[str, np.ndarray]] = []
    mid_ct = vol[Z // 2]
    lo_c, hi_c = np.percentile(mid_ct, [2.0, 99.0])
    ct_disp = np.clip((mid_ct.astype(np.float32) - lo_c) / max(hi_c - lo_c, 1.0) * 255.0, 0, 255).astype(np.uint8)
    vis_panels.append(("Raw CT (mid-Z)", cv2.cvtColor(ct_disp, cv2.COLOR_GRAY2BGR)))

    level_scale = float(2 ** int(zarr_level))
    voxel_um_l0 = float(voxel_um) / level_scale

    for method in args.methods:
        if method == "herculex":
            if args.tifxyz and args.tifxyz.is_dir():
                g = compute_tifxyz_geometry_metrics(args.tifxyz, voxel_um=voxel_um_l0)
                results.append({"method": "herculex_ref", "mode": "volume-unroll", **g})
            continue

        t0 = time.time()
        is_plus = method == "atlas_aff18"
        if method == "atlas_mini_h":
            model = atlas_mod.AtlasMiniH.from_pretrained().to(dev).eval()
        elif method == "atlas_aff18":
            if not args.atlas_ckpt:
                continue
            ckp = Path(args.atlas_ckpt).expanduser()
            with open(ckp, "rb") as _fh:
                _hdr = _fh.read(10)
            _is_st = ckp.suffix.lower() == ".safetensors" or (
                len(_hdr) >= 10 and 2 <= int.from_bytes(_hdr[:8], "little") <= 100_000_000 and _hdr[8:9] == b"{"
            )
            if _is_st:
                from safetensors.torch import load_file
                sd = load_file(str(ckp), device="cpu")
            else:
                ck = torch.load(str(ckp), map_location="cpu", weights_only=True)
                sd = ck.get("ema") or ck.get("model") or ck.get("state_dict") or ck if isinstance(ck, dict) else ck
            model = build_atlas_plus(atlas_mod, use_aff=True, use_off=any(k.startswith("off_head.") for k in sd)).to(dev)
            model.load_state_dict(sd, strict=True)
            model.eval()
        else:
            continue

        band, norm, aff = _infer_roi_3d(vol, model, is_plus=is_plus, device=dev)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        dz_step = 4
        z_idxs = list(range(0, Z, dz_step))
        labs_2d = []
        n_nodes_per_z = []
        offsets = []
        hard_mutex: list[tuple[int, int]] = []
        cur_off = 0
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i32p = ctypes.POINTER(ctypes.c_int32)

        def _segment_slice(zi: int) -> tuple[np.ndarray, int, list[tuple[int, int]]]:
            b_u8 = np.ascontiguousarray(np.clip(band[zi] * 255.0, 0, 255).astype(np.uint8))
            if is_plus and aff is not None and lib is not None:
                a_u8 = np.clip(aff[:, zi] * 255.0, 0, 255).astype(np.uint8)
                ax1 = np.ascontiguousarray(a_u8[0])
                ay1 = np.ascontiguousarray(a_u8[1])
                az0 = np.zeros_like(b_u8)
                ax2 = np.ascontiguousarray(a_u8[3])
                ay2 = np.ascontiguousarray(a_u8[4])
                ax4 = np.ascontiguousarray(a_u8[6])
                ay4 = np.ascontiguousarray(a_u8[7])
                ad1 = np.ascontiguousarray(a_u8[8])
                ad2 = np.ascontiguousarray(a_u8[9])
                lab = np.zeros((H, W), dtype=np.int32)
                if hasattr(lib, "mutex_watershed_3d_full") and a_u8.shape[0] >= 18:
                    u8pp = ctypes.POINTER(u8p)
                    f32p = ctypes.POINTER(ctypes.c_float)
                    ext_specs = ((12, 0, 0, 8), (13, 0, 8, 0), (14, 0, 6, 6), (15, 0, 6, -6), (17, 0, 4, -7))
                    ext_arrs = [np.ascontiguousarray(a_u8[c]) for c, _, _, _ in ext_specs]
                    ext_ptrs = (u8p * len(ext_specs))(*[arr.ctypes.data_as(u8p) for arr in ext_arrs])
                    ext_dz = np.ascontiguousarray([dz for _, dz, _, _ in ext_specs], dtype=np.int32)
                    ext_dy = np.ascontiguousarray([dy for _, _, dy, _ in ext_specs], dtype=np.int32)
                    ext_dx = np.ascontiguousarray([dx for _, _, _, dx in ext_specs], dtype=np.int32)
                    null_f = ctypes.cast(None, f32p)
                    nc = int(
                        lib.mutex_watershed_3d_full(
                            1, H, W,
                            b_u8.ctypes.data_as(u8p),
                            ax1.ctypes.data_as(u8p), ay1.ctypes.data_as(u8p), az0.ctypes.data_as(u8p),
                            ax2.ctypes.data_as(u8p), ay2.ctypes.data_as(u8p),
                            ax4.ctypes.data_as(u8p), ay4.ctypes.data_as(u8p),
                            ad1.ctypes.data_as(u8p), ad2.ctypes.data_as(u8p),
                            ctypes.cast(ext_ptrs, u8pp),
                            ext_dz.ctypes.data_as(i32p), ext_dy.ctypes.data_as(i32p), ext_dx.ctypes.data_as(i32p),
                            len(ext_specs),
                            null_f, null_f, null_f, 0.0,
                            95, 118, 132, 45, -2,
                            lab.ctypes.data_as(i32p),
                        )
                    )
                else:
                    nc = int(
                        lib.mutex_watershed_3d(
                            1, H, W,
                            b_u8.ctypes.data_as(u8p),
                            ax1.ctypes.data_as(u8p), ay1.ctypes.data_as(u8p), az0.ctypes.data_as(u8p),
                            ax2.ctypes.data_as(u8p), ay2.ctypes.data_as(u8p),
                            ax4.ctypes.data_as(u8p), ay4.ctypes.data_as(u8p),
                            ad1.ctypes.data_as(u8p), ad2.ctypes.data_as(u8p),
                            95, 118, 132, 45,
                            lab.ctypes.data_as(i32p),
                        )
                    )
            else:
                n_cc, lab_raw, st, _ = cv2.connectedComponentsWithStats((b_u8 >= 95).astype(np.uint8), connectivity=8)
                lab = np.zeros((H, W), dtype=np.int32)
                nc = 0
                for cid in range(1, n_cc):
                    if st[cid, cv2.CC_STAT_AREA] >= 45:
                        nc += 1
                        lab[lab_raw == cid] = nc

            # Normal-bundle hard mutex on same Z slice (ch0=nx, ch1=ny verified.)
            local_mutex: list[tuple[int, int]] = []
            nx, ny = norm[0, zi], norm[1, zi]
            nxy = np.hypot(nx, ny)
            ys, xs = np.where((lab > 0) & (nxy > 0.25))
            if len(ys) > 0:
                ys_s, xs_s = ys[::3], xs[::3]
                c_src = lab[ys_s, xs_s]
                ux, uy = nx[ys_s, xs_s] / nxy[ys_s, xs_s], ny[ys_s, xs_s] / nxy[ys_s, xs_s]
                pair_hits: dict[int, int] = defaultdict(int)
                for d in (4, 8, 12, 16):
                    for sgn in (+1.0, -1.0):
                        ty = np.rint(ys_s + sgn * d * uy).astype(np.int32)
                        tx = np.rint(xs_s + sgn * d * ux).astype(np.int32)
                        inb = (ty >= 0) & (ty < H) & (tx >= 0) & (tx < W)
                        cd = lab[ty[inb], tx[inb]]
                        cs = c_src[inb]
                        diff = (cd > 0) & (cd != cs)
                        if not diff.any():
                            continue
                        dot = np.abs(
                            ux[inb][diff] * (nx[ty[inb][diff], tx[inb][diff]] / np.maximum(nxy[ty[inb][diff], tx[inb][diff]], 1e-4))
                            + uy[inb][diff] * (ny[ty[inb][diff], tx[inb][diff]] / np.maximum(nxy[ty[inb][diff], tx[inb][diff]], 1e-4))
                        )
                        ok = dot > 0.78
                        a, b = cs[diff][ok], cd[diff][ok]
                        lo, hi = np.minimum(a, b), np.maximum(a, b)
                        for key, cnt in zip(*np.unique(lo.astype(np.int64) * 65536 + hi.astype(np.int64), return_counts=True)):
                            pair_hits[int(key)] += int(cnt)
                for key, cnt in pair_hits.items():
                    if cnt >= 10:
                        local_mutex.append((key // 65536 - 1, key % 65536 - 1))
            return lab, nc, local_mutex

        n_workers = min(len(z_idxs), max(1, os.cpu_count() or 1), 16)
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                slice_outputs = list(pool.map(_segment_slice, z_idxs))
        else:
            slice_outputs = [_segment_slice(zi) for zi in z_idxs]

        for lab, nc, local_mutex in slice_outputs:
            for u_loc, v_loc in local_mutex:
                hard_mutex.append((cur_off + u_loc, cur_off + v_loc))
            labs_2d.append(lab)
            n_nodes_per_z.append(nc)
            offsets.append(cur_off)
            cur_off += nc

        signed_edges = []
        for k in range(len(z_idxs) - 1):
            la, lb = labs_2d[k], labs_2d[k + 1]
            zi = z_idxs[k]
            both = (la > 0) & (lb > 0)
            if not both.any():
                continue
            az_val = aff[10, zi] if (aff is not None) else np.minimum(band[zi], band[z_idxs[k + 1]])
            ua, ub = la[both], lb[both]
            av = az_val[both]
            keys = ua.astype(np.int64) * 65536 + ub.astype(np.int64)
            uk, inv = np.unique(keys, return_inverse=True)
            cnts = np.bincount(inv).astype(np.float64)
            sa = np.bincount(inv, weights=np.clip(av - 0.45, 0.0, 1.0))
            sr = np.bincount(inv, weights=np.clip(0.45 - av, 0.0, 1.0))
            for idx_k, key in enumerate(uk):
                if cnts[idx_k] >= 12:
                    u_g = offsets[k] + int(key // 65536) - 1
                    v_g = offsets[k + 1] + int(key % 65536) - 1
                    signed_edges.append((u_g, v_g, float(sa[idx_k]), float(sr[idx_k]), float(cnts[idx_k])))

        roots, n_merged, n_blocked = solve_gasp_average_linkage(cur_off, hard_mutex, signed_edges)

        comp_slices: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for k, nc in enumerate(n_nodes_per_z):
            for c in range(1, nc + 1):
                r = roots[offsets[k] + c - 1]
                comp_slices[r][k].append(c)

        intact_area_vx2 = 0.0
        n_sheets = 0
        n_hairpins = 0
        iso_us, iso_vs = [], []
        best_stack_for_ink = None
        best_grid_for_manifold = None
        best_area = 0.0
        all_surface_pts = []

        for r, by_k in comp_slices.items():
            if len(by_k) < max(6, len(z_idxs) // 3):
                continue
            ks = sorted(by_k.keys())
            k_mid = ks[len(ks) // 2]
            m_mid = np.isin(labs_2d[k_mid], by_k[k_mid])
            curve, had_hp = _extract_anti_hairpin_centerline(m_mid, ds_nat=2.0)
            if had_hp:
                n_hairpins += 1
            if curve is None:
                continue
            n_sheets += 1
            S = len(curve)
            grid_xy = np.zeros((len(ks), S, 2), dtype=np.float32)
            grid_z = np.array([z_idxs[k] for k in ks], dtype=np.float32)
            grid_xy[len(ks) // 2] = curve
            for direction in (+1, -1):
                cur = curve.copy()
                seq = range(len(ks) // 2 + 1, len(ks)) if direction > 0 else range(len(ks) // 2 - 1, -1, -1)
                for idx_s in seq:
                    mk = np.isin(labs_2d[ks[idx_s]], by_k[ks[idx_s]])
                    py, px = np.where(mk)
                    if len(py) < 20:
                        grid_xy[idx_s] = cur
                        continue
                    pts = np.stack([px, py], axis=1).astype(np.float32)
                    d_nn, i_nn = cKDTree(pts).query(cur, k=1)
                    ok_p = d_nn <= 12.0
                    nxt = cur.copy()
                    if ok_p.mean() >= 0.25:
                        nxt[ok_p] = pts[i_nn[ok_p]]
                        nxt[:, 0] = gaussian_filter1d(nxt[:, 0], sigma=2.0, mode="nearest")
                        nxt[:, 1] = gaussian_filter1d(nxt[:, 1], sigma=2.0, mode="nearest")
                    grid_xy[idx_s] = nxt
                    cur = nxt

            dz_arr = np.diff(grid_z)[:, None].astype(np.float32)
            du = np.hypot(np.diff(grid_xy[:, :, 0], axis=1), np.diff(grid_xy[:, :, 1], axis=1))
            dv = np.sqrt(np.diff(grid_xy[:, :, 0], axis=0) ** 2 + np.diff(grid_xy[:, :, 1], axis=0) ** 2 + dz_arr ** 2)
            iso_us.append(float((np.abs(du - 2.0) <= 0.20).mean() * 100.0))
            iso_vs.append(float((np.abs(dv - dz_arr) <= 0.10 * np.maximum(dz_arr, 1.0)).mean() * 100.0))
            # Exact quad surface area via triangle cross products ||du x dv||
            g3x = grid_xy[:, :, 0]
            g3y = grid_xy[:, :, 1]
            g3z = np.broadcast_to(grid_z[:, None], g3x.shape)
            p00 = np.stack([g3x[:-1, :-1], g3y[:-1, :-1], g3z[:-1, :-1]], axis=-1)
            p10 = np.stack([g3x[:-1, 1:], g3y[:-1, 1:], g3z[:-1, 1:]], axis=-1)
            p01 = np.stack([g3x[1:, :-1], g3y[1:, :-1], g3z[1:, :-1]], axis=-1)
            p11 = np.stack([g3x[1:, 1:], g3y[1:, 1:], g3z[1:, 1:]], axis=-1)
            a_vx2 = float(
                0.5 * (
                    np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1).sum()
                    + np.linalg.norm(np.cross(p10 - p11, p01 - p11), axis=-1).sum()
                )
            )
            intact_area_vx2 += a_vx2
            if args.reference_tifxyz and sum(len(a) for a in all_surface_pts) < 50000:
                pts3 = np.stack([
                    ((grid_xy[:, :, 0] + x0) * level_scale).ravel(),
                    ((grid_xy[:, :, 1] + y0) * level_scale).ravel(),
                    ((grid_z[:, None].repeat(S, axis=1) + z0) * level_scale).ravel(),
                ], axis=1)
                all_surface_pts.append(pts3)

            if a_vx2 > best_area:
                best_area = a_vx2
                best_grid_for_manifold = (
                    (grid_xy[:, :, 0] + float(x0)) * level_scale,
                    (grid_xy[:, :, 1] + float(y0)) * level_scale,
                    (grid_z[:, None].repeat(S, axis=1) + float(z0)) * level_scale,
                )
                if scorer is not None:
                    # C3 Fix: Upsample U from ds_nat=2.0 (S cols) to exact 1.0 vx/px (W_nat = (S-1)*2 + 1)!
                    zf_full = np.arange(int(grid_z[0]), int(grid_z[-1]) + 1, dtype=np.float32)
                    xs_coarse = np.stack([np.interp(zf_full, grid_z, grid_xy[:, s_i, 0]) for s_i in range(S)], axis=1)
                    ys_coarse = np.stack([np.interp(zf_full, grid_z, grid_xy[:, s_i, 1]) for s_i in range(S)], axis=1)
                    W_nat = (S - 1) * 2 + 1
                    u_src = np.arange(S, dtype=np.float32)
                    u_dst = np.linspace(0.0, float(S - 1), W_nat, dtype=np.float32)
                    xs_i = np.stack([np.interp(u_dst, u_src, row) for row in xs_coarse], axis=0).astype(np.float32)
                    ys_i = np.stack([np.interp(u_dst, u_src, row) for row in ys_coarse], axis=0).astype(np.float32)

                    tx_g = np.gradient(xs_i, axis=1)
                    ty_g = np.gradient(ys_i, axis=1)
                    tl = np.maximum(np.hypot(tx_g, ty_g), 1e-5)
                    nx_g, ny_g = -ty_g / tl, tx_g / tl
                    stack = np.zeros((17, len(zf_full), W_nat), dtype=np.uint8)
                    vol_f = vol.astype(np.float32)
                    for k_d, off_d in enumerate(range(-8, 9)):
                        sz = np.clip(zf_full[:, None].repeat(W_nat, axis=1), 0, Z - 1)
                        sy = np.clip(ys_i + off_d * ny_g, 0, H - 1)
                        sx = np.clip(xs_i + off_d * nx_g, 0, W - 1)
                        stack[k_d] = np.clip(map_coordinates(vol_f, [sz, sy, sx], order=1, mode="nearest"), 0, 255).astype(np.uint8)
                    best_stack_for_ink = stack

        dt = time.time() - t0
        area_cm2 = intact_area_vx2 * (voxel_um * 1e-4) ** 2
        hairpin_rate = float(n_hairpins / max(n_sheets, 1) * 100.0)
        ref_metrics = (
            distance_to_reference_tifxyz(np.concatenate(all_surface_pts, axis=0), args.reference_tifxyz)
            if (args.reference_tifxyz and all_surface_pts)
            else {}
        )
        manifold_metrics = (
            verify_formal_manifold_grid(
                best_grid_for_manifold[0],
                best_grid_for_manifold[1],
                best_grid_for_manifold[2],
                save_tifxyz_dir=args.out_dir / f"top_sheet_{method}.tifxyz",
                voxel_um=voxel_um,
            )
            if best_grid_for_manifold is not None
            else {}
        )
        ink_metrics = (
            scorer.score_stack(best_stack_for_ink)[0]
            if (scorer is not None and best_stack_for_ink is not None)
            else {"ink_scored": False}
        )
        # Render colored sheet-ID overlay at mid-Z for visual proof comparison.
        k_vis = len(z_idxs) // 2
        lab_vis = labs_2d[k_vis]
        # Map slice components to global GASP sheet root IDs
        root_vis = np.zeros_like(lab_vis)
        for c_id in range(1, n_nodes_per_z[k_vis] + 1):
            root_vis[lab_vis == c_id] = roots[offsets[k_vis] + c_id - 1] + 1
        ov_bgr = cv2.cvtColor(ct_disp, cv2.COLOR_GRAY2BGR).astype(np.float32)
        u_roots = np.unique(root_vis)
        rng_c = np.random.default_rng(123)
        cmap = {int(ur): rng_c.integers(60, 255, size=3).astype(np.float32) for ur in u_roots if ur > 0}
        for ur, col in cmap.items():
            m_ur = root_vis == ur
            ov_bgr[m_ur] = 0.45 * ov_bgr[m_ur] + 0.55 * col
        vis_panels.append((f"{method} | {n_sheets} sh | {area_cm2:.3f} cm2", np.clip(ov_bgr, 0, 255).astype(np.uint8)))

        results.append({
            "method": method,
            "mode": "volume-unroll",
            "n_sheets": n_sheets,
            "hairpin_cut_rate_pct": round(hairpin_rate, 2),
            "recovered_area_cm2": round(area_cm2, 3),
            "iso_u_pct": round(float(np.mean(iso_us)) if iso_us else 0.0, 2),
            "iso_v_pct": round(float(np.mean(iso_vs)) if iso_vs else 0.0, 2),
            "gasp_merged": n_merged,
            "gasp_mutex_blocked": n_blocked,
            "runtime_s": round(dt, 2),
            **manifold_metrics,
            **ref_metrics,
            **ink_metrics,
        })

    if vis_panels:
        ph, pw = vis_panels[0][1].shape[:2]
        hdr_h = 34
        canvas = np.full((ph + hdr_h, pw * len(vis_panels), 3), 24, dtype=np.uint8)
        for pi, (lbl, im) in enumerate(vis_panels):
            x_off = pi * pw
            canvas[hdr_h:, x_off : x_off + pw] = im
            cv2.putText(canvas, lbl, (x_off + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 255, 220), 1, cv2.LINE_AA)
        cv2.imwrite(str(args.out_dir / "volume_unroll_comparison.png"), canvas)
    return results


def format_markdown_table(rows: list[dict]) -> str:
    cols = [
        ("method", "Method"),
        ("mean_band_prob", "Band Prob"),
        ("band_prob_lift", "Band Lift"),
        ("valley_crossing_pct", "Valley Cross (%)"),
        ("recovered_area_cm2", "Area (cm^2)"),
        ("iso_u_pct", "iso_u (%)"),
        ("iso_v_pct", "iso_v (%)"),
        ("runtime_s", "Time (s)"),
        ("reader_v4_best_p995", "V4 p995"),
        ("reader_v4_diff_1s", "V4 1s"),
        ("euler_chi", "Euler chi"),
        ("vc3d_roundtrip_ok", "VC3D OK"),
    ]
    header = "| " + " | ".join(lbl for _, lbl in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for r in rows:
        vals = [str(r.get(k, "-")) for k, _ in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def run_self_test() -> None:
    """Offline CPU unit test: GASP signed average-linkage, H2 unsigned normal blending, and H1 valley-crossing check."""
    # 1. GASP rejects noisy cross-sheet bridge even without hard mutex
    signed_edges = [
        (0, 1, 4.0, 0.0, 5.0),
        (1, 2, 4.0, 0.0, 5.0),
        (3, 4, 4.0, 0.0, 5.0),
        (4, 5, 4.0, 0.0, 5.0),
        (1, 4, 0.2, 0.5, 5.0),
    ]
    roots, n_m, _ = solve_gasp_average_linkage(6, [], signed_edges)
    assert roots[0] == roots[1] == roots[2] and roots[3] == roots[4] == roots[5] and roots[0] != roots[3]
    assert n_m == 4

    # 2. H2 check: unsigned normal tile blending preserves unit magnitude when overlapping tile flips sign.
    n1 = np.zeros((3, 8, 8, 8), dtype=np.float32)
    n1[0] = 0.6
    n1[1] = 0.8
    w3 = np.ones((8, 8, 8), dtype=np.float32)
    n_acc = n1 * w3[None]
    w_acc = w3.copy()
    n_acc = blend_unsigned_normals_tile(n_acc, w_acc, -n1, w3)
    w_acc += w3
    n_out = n_acc / w_acc[None]
    n_mag = float(np.sqrt((n_out * n_out).sum(axis=0)).mean())
    assert abs(n_mag - 1.0) < 1e-5, f"Unsigned normals cancelled during tile blend! mag={n_mag}"

    # 3. H1 check: non-circular valley-crossing detector flags a jump across a <0.20 gap.
    b_st = np.full((17, 16, 16), 0.8, dtype=np.float32)
    b_st[10, :, :] = 0.05  # inter-sheet gap at dz=+2
    dz_jump = np.full((16, 16), 4.0, dtype=np.float32)  # tries to jump across dz=+2 valley!
    vc_jump = compute_valley_crossing_pct(b_st, dz_jump, np.ones((16, 16), dtype=bool), max_off=8)
    assert vc_jump == 100.0, f"Expected 100% valley crossing, got {vc_jump}"
    dz_safe = np.full((16, 16), 1.0, dtype=np.float32)
    vc_safe = compute_valley_crossing_pct(b_st, dz_safe, np.ones((16, 16), dtype=bool), max_off=8)
    assert vc_safe == 0.0, f"Expected 0% valley crossing, got {vc_safe}"

    # 4. Formal manifold topology check on planar 10x12 quad grid -> chi == 1, 0 degen tris, 1 CC
    yy_m, xx_m = np.indices((10, 12), dtype=np.float32)
    mf = verify_formal_manifold_grid(xx_m * 2.0, yy_m * 2.0, np.full_like(xx_m, 50.0))
    assert mf["euler_chi"] == 1 and mf["manifold_n_cc"] == 1 and mf["n_degen_tris"] == 0, f"Manifold check failed: {mf}"

    md = format_markdown_table([{"method": "atlas_aff18", "mean_band_prob": 0.85, "valley_crossing_pct": 0.0}])
    assert "| atlas_aff18 |" in md
    print("[bench_external_tifxyz --self-test] ALL CHECKS PASSED (GASP + H2 unsigned normal blend + H1 valley-cross + formal manifold + table)!")


def main() -> None:
    ap = argparse.ArgumentParser(description="External Non-Circular tifxyz Benchmark (Public Scrolls Only — MIT)")
    ap.add_argument("--mode", choices=("mesh-audit", "volume-unroll"), default="mesh-audit")
    ap.add_argument("--preset", choices=tuple(PUBLIC_SCROLL_PRESETS.keys()), default="PHerc0211")
    ap.add_argument("--zarr", type=str, default="", help="Override Zarr URL or local path")
    ap.add_argument("--zarr-level", type=str, default="", help="Override Zarr pyramid level")
    ap.add_argument("--voxel-um", type=float, default=0.0, help="Override physical voxel spacing in microns")
    ap.add_argument("--roi", type=int, nargs=6, default=None, metavar=("Z0", "Y0", "X0", "Z", "H", "W"))
    ap.add_argument("--tifxyz", type=Path, default=None, help="Input community tifxyz directory")
    ap.add_argument("--reference-tifxyz", type=Path, default=None, help="Optional human-verified reference tifxyz")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["herculex", "atlas_mini_h", "atlas_aff18"],
        choices=("herculex", "atlas_mini_h", "atlas_aff18"),
    )
    ap.add_argument("--atlas-ckpt", "--ckpt", dest="atlas_ckpt", type=Path, default=None, help="Path to Atlas-Aff18 flagship checkpoint (.safetensors or .pt)")
    ap.add_argument("--atlas-dir", type=Path, default=Path(os.environ.get("ATLAS_MINI_H_DIR", "third_party/atlas-mini-h")))
    ap.add_argument(
        "--layer-separator-lib",
        dest="layer_separator_lib",
        type=Path,
        default=next(
            (
                p
                for p in (
                    SCRIPT_DIR / "liblayer_separator_3d.so",
                    SCRIPT_DIR / "liblayer_separator_3d.dylib",
                    SCRIPT_DIR / "liblayer_separator_3d.dll",
                    SCRIPT_DIR.parent.parent / "csrc" / "liblayer_separator_3d.so",
                    SCRIPT_DIR.parent.parent / "csrc" / "liblayer_separator_3d.dylib",
                    SCRIPT_DIR.parent.parent / "csrc" / "liblayer_separator_3d.dll",
                    Path("csrc/liblayer_separator_3d.so"),
                    Path("csrc/liblayer_separator_3d.dylib"),
                    Path("csrc/liblayer_separator_3d.dll"),
                )
                if p.is_file()
            ),
            Path("csrc/liblayer_separator_3d.so"),
        ),
        help="Path to compiled C++17 liblayer_separator_3d shared library (build via `bash csrc/build_layer_separator_3d.sh`)",
    )
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--hf-home", type=str, default="")
    ap.add_argument("--reader-v4-ckpt", type=Path, default=None, help="Optional frozen third-party DomRusso2/reader-v4 checkpoint")
    ap.add_argument("--villa-src", type=Path, default=None, help="Optional path to ScrollPrize/villa vesuvius/src for Reader V4")
    ap.add_argument("--skip-ink", action="store_true", help="Skip downstream ink scoring")
    ap.add_argument("--uv-step", type=int, default=1)
    ap.add_argument("--max-native-side", type=int, default=4096)
    ap.add_argument("--max-off", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=Path, default=Path("./bench_external_out"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home

    preset = PUBLIC_SCROLL_PRESETS[args.preset]
    zarr_url = args.zarr or preset["zarr"]
    zarr_level = args.zarr_level or preset["level"]
    voxel_um = args.voxel_um if args.voxel_um > 0 else preset["voxel_um"]
    roi = tuple(args.roi) if args.roi is not None else preset["roi"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")

    scorer = None
    if not args.skip_ink and args.reader_v4_ckpt is not None and args.reader_v4_ckpt.is_file():
        scorer = ExternalInkScorer(
            device=dev,
            reader_v4_ckpt=args.reader_v4_ckpt,
            villa_src=args.villa_src,
        )

    if args.mode == "mesh-audit":
        rows = run_mesh_audit_benchmark(args, zarr_url, zarr_level, voxel_um, scorer)
    else:
        rows = run_volume_unroll_benchmark(args, zarr_url, zarr_level, voxel_um, roi, scorer)

    report = {
        "preset": args.preset,
        "mode": args.mode,
        "zarr": zarr_url,
        "voxel_um": voxel_um,
        "results": rows,
    }
    (args.out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = f"# External Non-Circular Benchmark ({args.preset} / {args.mode})\n\n" + format_markdown_table(rows)
    (args.out_dir / "benchmark_summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
