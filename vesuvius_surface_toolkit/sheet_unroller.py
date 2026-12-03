"""Local arc-length cylindrical 3D sheet unroller and standard `.tifxyz` exporter (MIT License).

Converts separated 3D integer sheet labels (`labels_3d(Z, H, W)` from `layer_separator_3d`)
into local near-cylindrical open-arc papyrus sheets exported as standard `vc3d` / `ScrollPrize/villa`-compatible
`.tifxyz` folders (`x.tif`, `y.tif`, `z.tif`, `meta.json`).

Scope note: Designed for open-arc local scroll ROIs (closed 360-degree rings or steep cones/shear violate
the single-reference-slice assumption). Pass `UnrollConfig(scroll_center_xy=(cx, cy))` in ROI-local XY
coordinates when unrolling wraps on opposite sides of an umbilicus for consistent orientation.
"""
from __future__ import annotations

import argparse
from collections import deque
import heapq
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .config import UnrollConfig


def _extract_component_centerline(
    comp: np.ndarray,
    *,
    min_points: int = 8,
) -> tuple[np.ndarray | None, bool]:
    """Extract an ordered `(N, 2)` `(x, y)` medial-axis centerline from a single 8-connected component."""
    # Pad by 1px False so border-touching sheets compute true medial distance rather than slamming onto y=0 / x=0
    dist = distance_transform_edt(np.pad(comp, 1, mode="constant", constant_values=False))[1:-1, 1:-1].astype(np.float32)

    ys, xs = np.where(comp)
    n_pts = len(ys)
    if n_pts < int(min_points):
        return None, False

    H, W = comp.shape
    idx_map = np.full((H, W), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n_pts, dtype=np.int32)

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_pts)]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            step_len = math.hypot(float(dx), float(dy))
            ny = ys + dy
            nx = xs + dx
            inb = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
            src = np.where(inb)[0]
            dst = idx_map[ny[inb], nx[inb]]
            ok = dst >= 0
            for u, v in zip(src[ok].tolist(), dst[ok].tolist()):
                adj[u].append((v, step_len))

    def _bfs_farthest(start: int) -> int:
        seen = [False] * n_pts
        seen[start] = True
        q: deque[int] = deque([start])
        far = start
        while q:
            u = q.popleft()
            far = u
            for v, _ in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        return far

    end_a = _bfs_farthest(0)
    end_b = _bfs_farthest(end_a)

    d_vals = dist[ys, xs].astype(np.float64)
    node_pen = 1.0 / (d_vals * d_vals + 1e-3)
    best_cost = [math.inf] * n_pts
    parent = [-1] * n_pts
    best_cost[end_a] = 0.0
    pq: list[tuple[float, int]] = [(0.0, end_a)]
    while pq:
        c_u, u = heapq.heappop(pq)
        if u == end_b:
            break
        if c_u > best_cost[u]:
            continue
        for v, step_len in adj[u]:
            c_v = c_u + step_len * (0.5 * (node_pen[u] + node_pen[v]))
            if c_v < best_cost[v]:
                best_cost[v] = c_v
                parent[v] = u
                heapq.heappush(pq, (c_v, v))

    if parent[end_b] == -1 and end_b != end_a:
        return None, False

    path: list[int] = []
    cur = end_b
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    path.reverse()

    if len(path) < int(min_points):
        return None, False

    path_mask = np.zeros((H, W), dtype=bool)
    path_mask[ys[path], xs[path]] = True
    dist_to_path = distance_transform_edt(~path_mask)
    far_frac = float((dist_to_path[comp] > 4.0).mean())
    had_hairpin = far_frac > 0.15

    xy = np.stack([xs[path].astype(np.float32), ys[path].astype(np.float32)], axis=1)
    if len(xy) >= 7:
        k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
        for c in range(2):
            col = xy[:, c]
            pad_c = np.pad(col, 2, mode="edge")
            xy[:, c] = np.convolve(pad_c, k, mode="valid")

    return xy, bool(had_hairpin)


def extract_slice_centerlines(
    mask_2d: np.ndarray,
    *,
    min_pixels: int = 16,
    min_points: int = 8,
) -> tuple[list[np.ndarray], bool]:
    """Extract medial-axis centerlines for ALL significant 2D components of a 3D-reunited sheet slice."""
    m = np.asarray(mask_2d, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) mask_2d, got shape {m.shape}")
    if int(m.sum()) < int(min_pixels):
        return [], False

    n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return [], False
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas)
    frags: list[np.ndarray] = []
    any_hp = False
    for idx in order.tolist():
        if int(areas[idx]) < int(min_pixels):
            break
        xy, had_hp = _extract_component_centerline(cc_lab == (idx + 1), min_points=min_points)
        if xy is not None:
            frags.append(xy)
            any_hp = any_hp or had_hp
    return frags, bool(any_hp)


def extract_slice_centerline(
    mask_2d: np.ndarray,
    *,
    min_pixels: int = 16,
    min_points: int = 8,
) -> tuple[np.ndarray | None, bool]:
    """Extract an ordered `(N, 2)` `(x, y)` medial-axis centerline from the largest 2D component of `mask_2d`."""
    m = np.asarray(mask_2d, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) mask_2d, got shape {m.shape}")
    if int(m.sum()) < int(min_pixels):
        return None, False

    n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return None, False
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_cid = int(np.argmax(areas)) + 1
    if int(areas[best_cid - 1]) < int(min_pixels):
        return None, False
    return _extract_component_centerline(cc_lab == best_cid, min_points=min_points)


def unroll_sheet_isometric(
    curves: dict[int, np.ndarray],
    n_z: int,
    *,
    config: UnrollConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Project slicewise `(x, y)` centerlines onto a local 1:1 physical `(Z, s)` arc-length grid.

    Every slice is placed at its arc-length coordinate `s` (ds = 1.0 vx, dz = 1.0 vx) relative to the longest
    reference slice—avoiding rubber-band stretching on torn slices for open near-cylindrical ROIs.

    Returns:
        `(x_nat, y_nat, z_nat, valid_nat, meta)` where arrays have shape `((n_z - 1) * dz_step + 1, S_len)`.
    """
    cfg = config if config is not None else UnrollConfig()
    if int(n_z) < 2:
        raise ValueError(f"n_z must be >= 2, got {n_z}")

    # Pre-filter valid curves (in-range slice key, 2D (N, 2), finite vertices only, len >= 2)
    clean_curves: dict[int, np.ndarray] = {}
    # Pre-filter valid curves: each slice k holds a list of 1+ (N, 2) fragments (supports 3D-reunited torn slices)
    clean_curves: dict[int, list[np.ndarray]] = {}
    for k_raw, xy_raw in curves.items():
        k = int(k_raw)
        if not (0 <= k < int(n_z)):
            continue
        raw_list = xy_raw if isinstance(xy_raw, (list, tuple)) else [xy_raw]
        frags_k: list[np.ndarray] = []
        for item in raw_list:
            xy = np.asarray(item, dtype=np.float32)
            if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
                continue
            fin = np.isfinite(xy).all(axis=1)
            if int(fin.sum()) < 2:
                continue
            frags_k.append(xy[fin])
        if frags_k:
            clean_curves[k] = frags_k

    if len(clean_curves) < cfg.min_slices:
        raise ValueError(f"Need at least min_slices={cfg.min_slices} valid curves, got {len(clean_curves)}")

    max_lat_dist = max(float(cfg.max_gap_vx), 16.0)

    def _clean_longest_run(xy: np.ndarray) -> np.ndarray:
        """Keep the longest contiguous segment with step length <= max_lat_dist (immune to outlier tips)."""
        if len(xy) < 2:
            return xy
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        b0, b1 = 0, 1
        c0 = 0
        for idx_p, st in enumerate(steps.tolist(), start=1):
            if st > max_lat_dist:
                if idx_p - c0 > b1 - b0:
                    b0, b1 = c0, idx_p
                c0 = idx_p
        if len(xy) - c0 > b1 - b0:
            b0, b1 = c0, len(xy)
        return xy[b0:b1]

    def _arc_len(xy: np.ndarray) -> float:
        sub = _clean_longest_run(xy)
        if len(sub) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(sub, axis=0), axis=1).sum())

    best_k = max(clean_curves.keys(), key=lambda k: max(_arc_len(f) for f in clean_curves[k]))
    best_frag = max(clean_curves[best_k], key=_arc_len)
    ref_xy = _clean_longest_run(best_frag).copy()
    if cfg.scroll_center_xy is not None and len(ref_xy) >= 2:
        # Enforce consistent counterclockwise orientation around the scroll umbilicus across all 4 quadrants
        cx, cy = float(cfg.scroll_center_xy[0]), float(cfg.scroll_center_xy[1])
        mids = 0.5 * (ref_xy[:-1] + ref_xy[1:])
        tangents = np.diff(ref_xy, axis=0)
        signed_area2 = float(((mids[:, 0] - cx) * tangents[:, 1] - (mids[:, 1] - cy) * tangents[:, 0]).sum())
        if signed_area2 < 0.0:
            ref_xy = ref_xy[::-1].copy()
    else:
        span_x = float(ref_xy[-1, 0] - ref_xy[0, 0])
        span_y = float(ref_xy[-1, 1] - ref_xy[0, 1])
        if (abs(span_x) >= abs(span_y) and span_x < 0.0) or (abs(span_y) > abs(span_x) and span_y < 0.0):
            ref_xy = ref_xy[::-1].copy()

    s_ref = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ref_xy, axis=0), axis=1))])
    total_arc = float(s_ref[-1])
    if not math.isfinite(total_arc) or total_arc < cfg.min_arc_vx:
        raise ValueError(f"Reference arc length {total_arc:.1f} vx < min_arc_vx={cfg.min_arc_vx:.1f}")

    # Exact 1.0 vx spacing: S_len = round(total_arc) + 1 so s_grid[j+1] - s_grid[j] == 1.0 vx
    S_len = max(2, int(round(total_arc)) + 1)
    s_grid = np.linspace(0.0, total_arc, S_len, dtype=np.float32)
    x_ref_init = np.interp(s_grid, s_ref, ref_xy[:, 0]).astype(np.float32)
    y_ref_init = np.interp(s_grid, s_ref, ref_xy[:, 1]).astype(np.float32)

    xg = np.full((n_z, S_len), np.nan, dtype=np.float32)
    yg = np.full((n_z, S_len), np.nan, dtype=np.float32)
    vg = np.zeros((n_z, S_len), dtype=np.float32)

    def _project_slice(k: int, cur_xr: np.ndarray, cur_yr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ref_tree = cKDTree(np.column_stack([cur_xr, cur_yr]))
        nxt_xr, nxt_yr = cur_xr.copy(), cur_yr.copy()
        for xy in clean_curves[k]:
            dists, j_min = ref_tree.query(xy, k=1)
            near = np.isfinite(dists) & (dists <= max_lat_dist)
            # Drop points extending past reference endpoints (prevents boundary clamping & cascading stretch wave)
            if S_len >= 2 and near.any():
                t0x, t0y = float(cur_xr[1] - cur_xr[0]), float(cur_yr[1] - cur_yr[0])
                t0n = math.hypot(t0x, t0y)
                if t0n > 1e-5:
                    proj0 = ((xy[:, 0] - cur_xr[0]) * t0x + (xy[:, 1] - cur_yr[0]) * t0y) / t0n
                    near &= ~((j_min == 0) & (proj0 < -0.5))
                t1x, t1y = float(cur_xr[-1] - cur_xr[-2]), float(cur_yr[-1] - cur_yr[-2])
                t1n = math.hypot(t1x, t1y)
                if t1n > 1e-5:
                    proj1 = ((xy[:, 0] - cur_xr[-1]) * t1x + (xy[:, 1] - cur_yr[-1]) * t1y) / t1n
                    near &= ~((j_min == S_len - 1) & (proj1 > 0.5))
            if int(near.sum()) < 4:
                continue
            xy_n = xy[near]
            s_pts = j_min[near].astype(np.float32)

            # Determine curve direction from majority step sign (robust to single misprojected tips)
            diffs = np.diff(s_pts)
            if int((diffs < 0.0).sum()) > int((diffs > 0.0).sum()):
                s_pts = s_pts[::-1]
                xy_n = xy_n[::-1]
                diffs = np.diff(s_pts)

            # Partition into contiguous locally-monotonic runs (-2.0 <= ds <= max_lat_dist) and keep the longest run
            best_start, best_end = 0, 1
            cur_start = 0
            for idx_p, ds in enumerate(diffs.tolist(), start=1):
                if ds < -2.0 or ds > max_lat_dist:
                    if idx_p - cur_start > best_end - best_start:
                        best_start, best_end = cur_start, idx_p
                    cur_start = idx_p
            if len(s_pts) - cur_start > best_end - best_start:
                best_start, best_end = cur_start, len(s_pts)

            run_s = s_pts[best_start:best_end]
            run_xy = xy_n[best_start:best_end]
            keep = [0]
            for idx_p in range(1, len(run_s)):
                if run_s[idx_p] >= run_s[keep[-1]]:
                    keep.append(idx_p)
            if len(keep) < 4:
                continue
            s_mono = run_s[keep]
            xy_mono = run_xy[keep]

            # Average coordinates per unique integer arc bin (eliminates arbitrary tie-breaking jitter)
            s_int = np.rint(s_mono).astype(np.int32)
            s_uniq, inv = np.unique(s_int, return_inverse=True)
            if len(s_uniq) < 4:
                continue
            counts = np.bincount(inv).astype(np.float32)
            x_u = (np.bincount(inv, weights=xy_mono[:, 0]) / counts).astype(np.float32)
            y_u = (np.bincount(inv, weights=xy_mono[:, 1]) / counts).astype(np.float32)

            s0 = max(0, int(s_uniq[0]))
            s1 = min(S_len - 1, int(s_uniq[-1]))
            if s1 <= s0 + 2:
                continue
            s_eval = np.arange(s0, s1 + 1, dtype=np.float32)
            s_uf = s_uniq.astype(np.float32)
            pos = np.searchsorted(s_uf, s_eval)
            pos_l = np.clip(pos - 1, 0, len(s_uf) - 1)
            pos_r = np.clip(pos, 0, len(s_uf) - 1)
            on_sample = s_eval == s_uf[pos_r]
            gap_span = np.where(on_sample, 0.0, s_uf[pos_r] - s_uf[pos_l])
            ok_s = gap_span <= float(cfg.max_gap_vx)
            xi = np.interp(s_eval, s_uf, x_u).astype(np.float32)
            yi = np.interp(s_eval, s_uf, y_u).astype(np.float32)
            # Write without clobbering already-projected fragments on this slice
            write_m = ok_s & (vg[k, s0 : s1 + 1] < 0.5)
            xg[k, s0 : s1 + 1] = np.where(write_m, xi, xg[k, s0 : s1 + 1])
            yg[k, s0 : s1 + 1] = np.where(write_m, yi, yg[k, s0 : s1 + 1])
            vg[k, s0 : s1 + 1] = np.where(write_m, 1.0, vg[k, s0 : s1 + 1])
            nxt_xr[s0 : s1 + 1] = np.where(write_m, xi, nxt_xr[s0 : s1 + 1])
            nxt_yr[s0 : s1 + 1] = np.where(write_m, yi, nxt_yr[s0 : s1 + 1])
        return nxt_xr, nxt_yr

    # Walk outward from best_k in both Z directions
    xr_anchor, yr_anchor = _project_slice(best_k, x_ref_init, y_ref_init)
    xr_fwd, yr_fwd = xr_anchor, yr_anchor
    for k in sorted(kk for kk in clean_curves if kk > best_k):
        xr_fwd, yr_fwd = _project_slice(k, xr_fwd, yr_fwd)
    xr_bwd, yr_bwd = xr_anchor, yr_anchor
    for k in sorted((kk for kk in clean_curves if kk < best_k), reverse=True):
        xr_bwd, yr_bwd = _project_slice(k, xr_bwd, yr_bwd)

    v_bool = vg > 0.5
    dz_step = int(cfg.dz_step)
    V_n = (int(n_z) - 1) * dz_step + 1
    z0, y0, x0 = (float(v) for v in cfg.origin_zyx)
    if not v_bool.any():
        return (
            np.zeros((V_n, S_len), dtype=np.float32),
            np.zeros((V_n, S_len), dtype=np.float32),
            np.zeros((V_n, S_len), dtype=np.float32),
            np.zeros((V_n, S_len), dtype=bool),
            {
                "shape_hw": [V_n, S_len],
                "coverage_pct": 0.0,
                "area_cm2": 0.0,
                "height_cm": round(V_n * cfg.voxel_um * 1e-4, 4),
                "width_cm": round(S_len * cfg.voxel_um * 1e-4, 4),
            },
        )

    if cfg.close_z_slices > 0:
        k_h = 2 * int(cfg.close_z_slices) + 1
        vg_clean = cv2.morphologyEx(v_bool.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k_h, 1), dtype=np.uint8)).astype(
            np.float32
        )
    else:
        vg_clean = vg

    _, idx_nn = distance_transform_edt(~v_bool, return_indices=True)
    xf = np.where(v_bool, xg, xg[idx_nn[0], idx_nn[1]]).astype(np.float32)
    yf = np.where(v_bool, yg, yg[idx_nn[0], idx_nn[1]]).astype(np.float32)

    # For interior Z-dropouts closed by MORPH_CLOSE, use 1D linear Z-interpolation along each column
    # instead of 2D nearest-neighbor copy (prevents vertical cliffs and duplicate-vertex quads)
    closed_gaps = (vg_clean > 0.5) & (~v_bool)
    if closed_gaps.any():
        k_all = np.arange(int(n_z), dtype=np.float32)
        for s_col in np.where(closed_gaps.any(axis=0))[0].tolist():
            vk = v_bool[:, s_col]
            if int(vk.sum()) >= 2:
                gap_k = closed_gaps[:, s_col]
                xf[gap_k, s_col] = np.interp(k_all[gap_k], k_all[vk], xg[vk, s_col]).astype(np.float32)
                yf[gap_k, s_col] = np.interp(k_all[gap_k], k_all[vk], yg[vk, s_col]).astype(np.float32)

    # Exact 1D Z-interpolation: x_nat[k * dz_step] == xf[k] + x0 (zero half-pixel phase shift!)
    if dz_step > 1:
        r = np.arange(V_n, dtype=np.float32) / float(dz_step)
        k0 = np.floor(r).astype(np.int32)
        k1 = np.minimum(k0 + 1, int(n_z) - 1)
        t = (r - k0.astype(np.float32))[:, None]
        x_nat = ((1.0 - t) * xf[k0] + t * xf[k1] + x0).astype(np.float32)
        y_nat = ((1.0 - t) * yf[k0] + t * yf[k1] + y0).astype(np.float32)
        valid_nat = ((1.0 - t) * vg_clean[k0] + t * vg_clean[k1]) >= 0.5
    else:
        x_nat = (xf + x0).astype(np.float32)
        y_nat = (yf + y0).astype(np.float32)
        valid_nat = vg_clean >= 0.5

    z_nat = np.broadcast_to((np.arange(V_n, dtype=np.float32) + z0)[:, None], (V_n, S_len)).copy()
    valid_px = int(valid_nat.sum())
    px_cm = float(cfg.voxel_um) * 1e-4
    meta = {
        "shape_hw": [V_n, S_len],
        "coverage_pct": round(float(valid_px / max(V_n * S_len, 1) * 100.0), 2),
        "area_cm2": round(float(valid_px * px_cm * px_cm), 4),
        "height_cm": round(float(V_n * px_cm), 4),
        "width_cm": round(float(S_len * px_cm), 4),
    }
    return x_nat, y_nat, z_nat, valid_nat, meta


def write_tifxyz(
    out_dir: str | Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    *,
    grid_step: int = 4,
    uuid: str | None = None,
) -> Path:
    """Write a standard `vc3d` / `ScrollPrize/villa`-compatible `.tifxyz` surface directory.

    Subsamples native `(x, y, z, valid)` arrays by `grid_step` and records the true measured
    median 3D edge spacing `scale = [1.0 / med_u, 1.0 / med_v]` in `meta.json` (guaranteed
    `check_pr2686_scale_guard` compliance even on slanted sheets).
    """
    import tifffile

    step = int(grid_step)
    if step < 1:
        raise ValueError(f"grid_step must be >= 1, got {grid_step}")
    x_arr = np.asarray(x, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    z_arr = np.asarray(z, dtype=np.float32)
    v_arr = np.asarray(valid, dtype=bool)
    if not (x_arr.ndim == 2 and x_arr.shape == y_arr.shape == z_arr.shape == v_arr.shape):
        raise ValueError("x, y, z, and valid must all be 2D arrays with identical shapes")

    xg = x_arr[::step, ::step]
    yg = y_arr[::step, ::step]
    zg = z_arr[::step, ::step]
    if xg.shape[0] < 2 or xg.shape[1] < 2:
        raise ValueError(
            f"Subsampled .tifxyz grid shape {xg.shape} (grid_step={step}) is too small; need at least (2, 2)."
        )
    # VC3D/PR#2686 convention treats negative or (0,0,0) coordinates as invalid holes
    vg = (
        v_arr[::step, ::step]
        & np.isfinite(xg)
        & np.isfinite(yg)
        & np.isfinite(zg)
        & (xg >= 0.0)
        & (yg >= 0.0)
        & (zg >= 0.0)
        & ~((xg == 0.0) & (yg == 0.0) & (zg == 0.0))
    )
    ok_u = vg[:, :-1] & vg[:, 1:]
    ok_v = vg[:-1, :] & vg[1:, :]
    if not (ok_u.any() and ok_v.any()):
        raise ValueError("Cannot write .tifxyz: no valid 2D surface quads remain after subsampling")

    # Zero-mask invalid/Inf cells before differencing so invalid inf-inf never emits RuntimeWarning
    xg_m = np.where(vg, xg, 0.0)
    yg_m = np.where(vg, yg, 0.0)
    zg_m = np.where(vg, zg, 0.0)
    du = np.sqrt(np.diff(xg_m, axis=1) ** 2 + np.diff(yg_m, axis=1) ** 2 + np.diff(zg_m, axis=1) ** 2)
    dv = np.sqrt(np.diff(xg_m, axis=0) ** 2 + np.diff(yg_m, axis=0) ** 2 + np.diff(zg_m, axis=0) ** 2)
    med_u = float(np.median(du[ok_u]))
    med_v = float(np.median(dv[ok_v]))
    if not (math.isfinite(med_u) and math.isfinite(med_v) and med_u > 1e-4 and med_v > 1e-4):
        raise ValueError(f"Degenerate 3D edge spacing (med_u={med_u}, med_v={med_v}) in .tifxyz grid")

    out_p = Path(out_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    xf = np.where(vg, xg, -1.0).astype(np.float32)
    yf = np.where(vg, yg, -1.0).astype(np.float32)
    zf = np.where(vg, zg, -1.0).astype(np.float32)
    tifffile.imwrite(str(out_p / "x.tif"), xf)
    tifffile.imwrite(str(out_p / "y.tif"), yf)
    tifffile.imwrite(str(out_p / "z.tif"), zf)

    meta = {
        "uuid": uuid if uuid else out_p.name,
        "type": "seg",
        "format": "tifxyz",
        "scale": [round(1.0 / med_u, 6), round(1.0 / med_v, 6)],
        "bbox": [
            [float(xg[vg].min()), float(yg[vg].min()), float(zg[vg].min())],
            [float(xg[vg].max()), float(yg[vg].max()), float(zg[vg].max())],
        ],
    }
    (out_p / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_p


def export_labels_to_tifxyz(
    labels_3d: np.ndarray,
    out_dir: str | Path,
    *,
    config: UnrollConfig | None = None,
) -> list[dict]:
    """Unroll the top `config.top_k` separated 3D sheets in `labels_3d` into standard `.tifxyz` directories.

    Args:
        labels_3d: 3D `(Z, H, W)` integer instance-label volume (`0` = background).
        out_dir: Destination directory receiving `<sheet_name>.tifxyz/` subfolders and `sheets_manifest.json`.
        config: Optional `UnrollConfig` controlling voxel pitch, Z-stride, `.tifxyz` grid step, and global origin.

    Returns:
        List of per-sheet metadata dicts sorted by recovered clean physical area (largest first).
    """
    cfg = config if config is not None else UnrollConfig()
    lab = np.asarray(labels_3d)
    if lab.ndim != 3:
        raise ValueError(f"Expected 3D (Z, H, W) labels_3d array, got shape {lab.shape}")
    if not np.issubdtype(lab.dtype, np.integer):
        raise ValueError(f"labels_3d must have an integer dtype (e.g. int32, uint16), got {lab.dtype}")
    Z, H, W = lab.shape
    if Z < 2 or H < 2 or W < 2:
        raise ValueError(f"labels_3d shape {(Z, H, W)} must be at least 2x2x2")

    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    fg = lab > 0
    if not fg.any():
        (out_root / "sheets_manifest.json").write_text("[]\n", encoding="utf-8")
        return []

    ids, cnts = np.unique(lab[fg], return_counts=True)
    cand_ids = ids[np.argsort(-cnts)[: max(int(cfg.top_k) * 3, 20)]]

    candidates: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]] = []
    for sid in cand_ids.tolist():
        curves: dict[int, list[np.ndarray]] = {}
        hp_slices = 0
        for k in range(Z):
            m2 = lab[k] == sid
            if int(m2.sum()) < 16:
                continue
            frags, had_hp = extract_slice_centerlines(m2)
            if frags:
                curves[k] = frags
                hp_slices += int(had_hp)
        if len(curves) < cfg.min_slices:
            continue
        try:
            xn, yn, zn, vn, meta = unroll_sheet_isometric(curves, Z, config=cfg)
        except ValueError:
            continue
        if meta["area_cm2"] <= 0.0:
            continue
        meta["sheet_id"] = int(sid)
        meta["n_slices"] = len(curves)
        meta["hairpin_slices"] = int(hp_slices)
        candidates.append((float(meta["area_cm2"]), int(sid), xn, yn, zn, vn, meta))

    candidates.sort(key=lambda t: t[0], reverse=True)
    exported: list[dict] = []
    for _, sid, xn, yn, zn, vn, meta in candidates:
        if len(exported) >= int(cfg.top_k):
            break
        rank = len(exported)
        name = f"sheet_{rank:03d}_id{sid}.tifxyz"
        try:
            tdir = write_tifxyz(out_root / name, xn, yn, zn, vn, grid_step=cfg.grid_step, uuid=f"sheet_{rank:03d}_id{sid}")
        except ValueError:
            continue
        meta["rank"] = rank
        meta["tifxyz_dir"] = str(tdir)
        exported.append(meta)

    (out_root / "sheets_manifest.json").write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
    return exported


def _run_self_test() -> int:
    """Pure-CPU self-test verifying medial-axis centerline, zero-warp unrolling, and PR #2686 .tifxyz compatibility."""
    from .auto_enhance import check_pr2686_scale_guard

    # Synthetic 3D volume with 2 parallel curved thick (5 px) papyrus sheets (one intact, one torn)
    Z, H, W = 24, 52, 80
    lab = np.zeros((Z, H, W), dtype=np.int32)
    xs = np.arange(8, 72)
    y1 = np.rint(14.0 + 3.0 * np.sin(xs / 15.0)).astype(np.int32)
    y2 = np.rint(33.0 + 3.0 * np.sin(xs / 15.0)).astype(np.int32)
    for z in range(Z):
        for x, yy1, yy2 in zip(xs, y1, y2):
            lab[z, yy1 - 2 : yy1 + 3, x] = 1
            if z < 18 or x < 44:  # torn lower-right corner on sheet 2 (must NOT rubber-band stretch!)
                lab[z, yy2 - 2 : yy2 + 3, x] = 2

    xy1, hp1 = extract_slice_centerline(lab[10] == 1)
    assert xy1 is not None and not hp1
    # Verify EDT-weighted centerline stays centered on the true medial axis (not outer edge +-2 px!)
    mid_mask = (xy1[:, 0] >= 20.0) & (xy1[:, 0] <= 60.0)
    y_true = 14.0 + 3.0 * np.sin(xy1[mid_mask, 0] / 15.0)
    assert float(np.abs(xy1[mid_mask, 1] - y_true).mean()) < 0.75, "Centerline drifted off true sheet medial axis!"

    cfg = UnrollConfig(voxel_um=9.032, dz_step=1, grid_step=4, min_slices=8, min_arc_um=180.0, top_k=5)
    with tempfile.TemporaryDirectory() as td:
        exported = export_labels_to_tifxyz(lab, td, config=cfg)
        assert len(exported) == 2, f"Expected 2 exported sheets, got {len(exported)}"
        by_id = {e["sheet_id"]: e for e in exported}
        assert by_id[1]["coverage_pct"] >= 90.0, f"Sheet 1 coverage too low: {by_id[1]}"
        assert by_id[2]["coverage_pct"] < by_id[1]["coverage_pct"], "Torn sheet 2 was stretched instead of masked!"
        for e in exported:
            res = check_pr2686_scale_guard(Path(e["tifxyz_dir"]))
            assert res["pr2686_pass"], f"PR #2686 scale guard failed on exported .tifxyz: {res}"
    print(
        "[vesuvius-unroll-sheets --self-test] PASS "
        "(medial-axis centerline + 2 curved sheets unrolled 1:1 isometric, torn sheet unstretched, PR #2686 OK)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `vesuvius-unroll-sheets` (3D sheet labels -> standard `.tifxyz` meshes)."""
    ap = argparse.ArgumentParser(
        prog="vesuvius-unroll-sheets",
        description="Unroll 3D separated sheet labels (.tif/.npy) into zero-warp 1:1 standard .tifxyz meshes.",
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in pure-CPU self-test and exit.")
    ap.add_argument("--labels", type=Path, default=None, help="Input 3D integer sheet labels (.tif/.tiff/.npy).")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for exported .tifxyz folders.")
    ap.add_argument("--voxel-um", type=float, default=9.362, help="Physical voxel size in microns (default: 9.362).")
    ap.add_argument("--dz-step", type=int, default=1, help="Z-stride of labels in original scroll voxels (default: 1).")
    ap.add_argument("--grid-step", type=int, default=4, help=".tifxyz coarse grid step in voxels (default: 4).")
    ap.add_argument("--min-slices", type=int, default=8, help="Minimum Z-slices per exported sheet (default: 8).")
    ap.add_argument("--min-arc-um", type=float, default=150.0, help="Minimum physical arc length in microns (default: 150.0).")
    ap.add_argument("--max-gap-um", type=float, default=220.0, help="Maximum physical gap along arc in microns before masking tears (default: 220.0).")
    ap.add_argument("--top-k", type=int, default=10, help="Maximum number of largest sheets to export (default: 10).")
    ap.add_argument("--origin-zyx", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("Z0", "Y0", "X0"),
                    help="Global scroll voxel origin (z0 y0 x0) added to exported .tifxyz coordinates.")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()
    if args.labels is None or args.out_dir is None:
        ap.error("--labels and --out-dir are required unless --self-test is passed.")

    lbl_p = args.labels.expanduser()
    if not lbl_p.is_file():
        ap.error(f"Labels file not found: {lbl_p}")

    try:
        cfg = UnrollConfig(
            voxel_um=args.voxel_um,
            dz_step=args.dz_step,
            grid_step=args.grid_step,
            min_slices=args.min_slices,
            min_arc_um=args.min_arc_um,
            max_gap_um=args.max_gap_um,
            top_k=args.top_k,
            origin_zyx=(float(args.origin_zyx[0]), float(args.origin_zyx[1]), float(args.origin_zyx[2])),
        )
    except ValueError as exc:
        ap.error(str(exc))

    suf = lbl_p.suffix.lower()
    if suf == ".npy":
        labels = np.load(str(lbl_p))
    elif suf in (".tif", ".tiff"):
        import tifffile

        labels = tifffile.imread(str(lbl_p))
    else:
        ap.error(f"Unsupported labels format '{lbl_p.suffix}' (expected .npy, .tif, or .tiff)")

    exported = export_labels_to_tifxyz(labels, args.out_dir, config=cfg)
    print(f"[vesuvius-unroll-sheets] Exported {len(exported)} .tifxyz sheets -> {args.out_dir.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
