"""Frozen verbatim copy of the v1.2 (`7dce5f3`) damping path, used only as the parity/speed reference.

The functions below are byte-for-byte the v1.2 sources of `vesuvius_surface_toolkit/auto_enhance.py`.
Do not edit them: `tests/test_damping_v1_2_1_parity.py` asserts the live implementation reproduces their
outputs bit-for-bit.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from vesuvius_surface_toolkit.auto_enhance import _TileProbCache

def _finite_diff_valid(arr: np.ndarray, ok: np.ndarray, axis: int) -> np.ndarray:
    """Centered finite differences inside, one-sided at borders/holes, matching `vcr::grid::Derivatives`."""
    out = np.zeros_like(arr, dtype=np.float32)
    n = arr.shape[axis]
    if n < 2:
        return out
    if axis == 1:
        has_l = np.zeros_like(ok)
        has_r = np.zeros_like(ok)
        has_l[:, 1:] = ok[:, :-1] & ok[:, 1:]
        has_r[:, :-1] = ok[:, :-1] & ok[:, 1:]
        both = has_l & has_r
        out[:, 1:-1] = np.where(both[:, 1:-1], 0.5 * (arr[:, 2:] - arr[:, :-2]), out[:, 1:-1])
        only_r = has_r & (~both)
        out[:, :-1] = np.where(only_r[:, :-1], arr[:, 1:] - arr[:, :-1], out[:, :-1])
        only_l = has_l & (~both) & (~only_r)
        out[:, 1:] = np.where(only_l[:, 1:], arr[:, 1:] - arr[:, :-1], out[:, 1:])
    else:
        has_u = np.zeros_like(ok)
        has_d = np.zeros_like(ok)
        has_u[1:, :] = ok[:-1, :] & ok[1:, :]
        has_d[:-1, :] = ok[:-1, :] & ok[1:, :]
        both = has_u & has_d
        out[1:-1, :] = np.where(both[1:-1, :], 0.5 * (arr[2:, :] - arr[:-2, :]), out[1:-1, :])
        only_d = has_d & (~both)
        out[:-1, :] = np.where(only_d[:-1, :], arr[1:, :] - arr[:-1, :], out[:-1, :])
        only_u = has_u & (~both) & (~only_d)
        out[1:, :] = np.where(only_u[1:, :], arr[1:, :] - arr[:-1, :], out[1:, :])
    return out


def _hermite_derivs(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    z_orig: np.ndarray,
    ok_orig: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]:
    """Precompute `(arr, du, dv, duv)` for exact Hermite bicubic evaluation matching VC3D / `vc_reader`."""
    out = []
    for arr in (x_orig, y_orig, z_orig):
        a = arr.astype(np.float32, copy=False)
        du = _finite_diff_valid(a, ok_orig, axis=1)
        dv = _finite_diff_valid(a, ok_orig, axis=0)
        duv = _finite_diff_valid(du, ok_orig, axis=0)
        out.append((a, du, dv, duv))
    return tuple(out)


def _hermite_eval_from_derivs(
    derivs: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...],
    ok_orig: np.ndarray,
    rows_q: np.ndarray,
    cols_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact bicubic Hermite coordinates at `(rows_q, cols_q)` using precomputed derivatives."""
    H_orig, W_orig = ok_orig.shape
    if H_orig < 2 or W_orig < 2:
        z0 = np.zeros_like(rows_q, dtype=np.float32)
        return z0, z0.copy(), z0.copy(), np.zeros_like(rows_q, dtype=bool)
    in_b = (
        np.isfinite(rows_q) & np.isfinite(cols_q)
        & (rows_q >= 0.0) & (rows_q <= float(H_orig - 1))
        & (cols_q >= 0.0) & (cols_q <= float(W_orig - 1))
    )
    r0 = np.clip(np.floor(np.where(in_b, rows_q, 0.0)).astype(np.int32), 0, H_orig - 2)
    c0 = np.clip(np.floor(np.where(in_b, cols_q, 0.0)).astype(np.int32), 0, W_orig - 2)
    w = np.clip(np.where(in_b, rows_q, 0.0) - r0.astype(np.float32), 0.0, 1.0).astype(np.float32)
    u = np.clip(np.where(in_b, cols_q, 0.0) - c0.astype(np.float32), 0.0, 1.0).astype(np.float32)
    r1 = r0 + 1
    c1 = c0 + 1
    ok_out = in_b & ok_orig[r0, c0] & ok_orig[r0, c1] & ok_orig[r1, c0] & ok_orig[r1, c1]

    u2, u3 = u * u, u * u * u
    w2, w3 = w * w, w * w * w
    bx_p0 = 2.0 * u3 - 3.0 * u2 + 1.0
    bx_m0 = u3 - 2.0 * u2 + u
    bx_p1 = -2.0 * u3 + 3.0 * u2
    bx_m1 = u3 - u2
    by_p0 = 2.0 * w3 - 3.0 * w2 + 1.0
    by_m0 = w3 - 2.0 * w2 + w
    by_p1 = -2.0 * w3 + 3.0 * w2
    by_m1 = w3 - w2

    outs = []
    for a, du, dv, duv in derivs:
        q0 = a[r0, c0] * bx_p0 + du[r0, c0] * bx_m0 + a[r0, c1] * bx_p1 + du[r0, c1] * bx_m1
        q1 = a[r1, c0] * bx_p0 + du[r1, c0] * bx_m0 + a[r1, c1] * bx_p1 + du[r1, c1] * bx_m1
        rr0 = dv[r0, c0] * bx_p0 + duv[r0, c0] * bx_m0 + dv[r0, c1] * bx_p1 + duv[r0, c1] * bx_m1
        rr1 = dv[r1, c0] * bx_p0 + duv[r1, c0] * bx_m0 + dv[r1, c1] * bx_p1 + duv[r1, c1] * bx_m1
        pos = q0 * by_p0 + rr0 * by_m0 + q1 * by_p1 + rr1 * by_m1
        outs.append(np.where(ok_out, pos, -1.0).astype(np.float32))
    return outs[0], outs[1], outs[2], ok_out


def _trilinear_u8(cube_u8: np.ndarray, sz: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """Fast 8-corner trilinear interpolation directly on a `uint8` 3D tile (no full-tile float32 copy)."""
    s_max = cube_u8.shape[0] - 1
    sz_c = np.clip(sz, 0.0, float(s_max))
    sy_c = np.clip(sy, 0.0, float(s_max))
    sx_c = np.clip(sx, 0.0, float(s_max))
    z0 = np.floor(sz_c).astype(np.int32)
    y0 = np.floor(sy_c).astype(np.int32)
    x0 = np.floor(sx_c).astype(np.int32)
    z1 = np.minimum(z0 + 1, s_max)
    y1 = np.minimum(y0 + 1, s_max)
    x1 = np.minimum(x0 + 1, s_max)
    wz = (sz_c - z0).astype(np.float32)
    wy = (sy_c - y0).astype(np.float32)
    wx = (sx_c - x0).astype(np.float32)
    iz, iy, ix = 1.0 - wz, 1.0 - wy, 1.0 - wx
    v = (
        cube_u8[z0, y0, x0] * (iz * iy * ix)
        + cube_u8[z0, y0, x1] * (iz * iy * wx)
        + cube_u8[z0, y1, x0] * (iz * wy * ix)
        + cube_u8[z0, y1, x1] * (iz * wy * wx)
        + cube_u8[z1, y0, x0] * (wz * iy * ix)
        + cube_u8[z1, y0, x1] * (wz * iy * wx)
        + cube_u8[z1, y1, x0] * (wz * wy * ix)
        + cube_u8[z1, y1, x1] * (wz * wy * wx)
    )
    return (v * (1.0 / 255.0)).astype(np.float32)


def _sample_b_from_tile_cache(
    x_l0: np.ndarray,
    y_l0: np.ndarray,
    z_l0: np.ndarray,
    mask_eval: np.ndarray,
    level_scale: float,
    vol_shape: tuple[int, int, int],
    tile_cache: _TileProbCache,
    *,
    side: int = 128,
    ray_m: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 3D Atlas `b_prob` tiles directly via O(touched bins) spatial lookup (core-first, zero ray fallback)."""
    H, W = mask_eval.shape
    Z_vol, Y_vol, X_vol = vol_shape
    inv_sc = 1.0 / max(float(level_scale), 1e-6)
    x_q = x_l0.astype(np.float64) * inv_sc
    y_q = y_l0.astype(np.float64) * inv_sc
    z_q = z_l0.astype(np.float64) * inv_sc
    in_vol = (
        mask_eval
        & np.isfinite(x_q) & np.isfinite(y_q) & np.isfinite(z_q)
        & (x_q >= 0.0) & (x_q <= float(X_vol - 1))
        & (y_q >= 0.0) & (y_q <= float(Y_vol - 1))
        & (z_q >= 0.0) & (z_q <= float(Z_vol - 1))
    )
    if not in_vol.any() or not tile_cache:
        return np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=bool)
    qv, qu = np.where(in_vol)
    zq, yq, xq = z_q[qv, qu], y_q[qv, qu], x_q[qv, qu]
    n_q = qv.size
    b_core = np.zeros(n_q, dtype=np.float32)
    w_core = np.zeros(n_q, dtype=np.float32)
    b_marg = np.zeros(n_q, dtype=np.float32)
    w_marg = np.zeros(n_q, dtype=np.float32)
    s_lim = float(side - 1)
    half = float(side) / 2.0

    # Spatial bin grouping: each tile inspects ONLY query points in its overlapping 128^3 bins
    bin_sz = int(tile_cache.side)
    bz = (zq // bin_sz).astype(np.int64)
    by = (yq // bin_sz).astype(np.int64)
    bx = (xq // bin_sz).astype(np.int64)
    keys = (bz << 40) | (by << 20) | bx
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    ukeys, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)

    tile_slices: dict[int, list[np.ndarray]] = {}
    bins = tile_cache._bins
    for uk, st, ct in zip(ukeys.tolist(), starts.tolist(), counts.tolist()):
        tids = bins.get(uk)
        if not tids:
            continue
        sl = order[st : st + ct]
        for tid in tids:
            tile_slices.setdefault(tid, []).append(sl)

    for tid, slices in tile_slices.items():
        cand_idx = slices[0] if len(slices) == 1 else np.concatenate(slices)
        z0, y0, x0, cube_u8 = tile_cache.get_tile(tid)
        zc, yc, xc = zq[cand_idx], yq[cand_idx], xq[cand_idx]
        m_full = (
            (zc >= float(z0)) & (zc <= float(z0) + s_lim)
            & (yc >= float(y0)) & (yc <= float(y0) + s_lim)
            & (xc >= float(x0)) & (xc <= float(x0) + s_lim)
        )
        if not m_full.any():
            continue
        idx = cand_idx[m_full]
        zi, yi, xi = zc[m_full], yc[m_full], xc[m_full]
        sz = (zi - float(z0)).astype(np.float32)
        sy = (yi - float(y0)).astype(np.float32)
        sx = (xi - float(x0)).astype(np.float32)
        wt = np.clip(
            (1.0 - np.abs(sz / half - 1.0)) * (1.0 - np.abs(sy / half - 1.0)) * (1.0 - np.abs(sx / half - 1.0)),
            0.05, 1.0,
        ).astype(np.float32)
        bv = _trilinear_u8(cube_u8, sz, sy, sx)
        z_hi_ok = (zi <= float(Z_vol - 1)) if (z0 + side >= Z_vol) else (zi < float(z0 + side - ray_m))
        y_hi_ok = (yi <= float(Y_vol - 1)) if (y0 + side >= Y_vol) else (yi < float(y0 + side - ray_m))
        x_hi_ok = (xi <= float(X_vol - 1)) if (x0 + side >= X_vol) else (xi < float(x0 + side - ray_m))
        in_core = (
            (zi >= float(z0 + (0 if z0 == 0 else ray_m))) & z_hi_ok
            & (yi >= float(y0 + (0 if y0 == 0 else ray_m))) & y_hi_ok
            & (xi >= float(x0 + (0 if x0 == 0 else ray_m))) & x_hi_ok
        )
        if in_core.any():
            ic = idx[in_core]
            b_core[ic] += bv[in_core] * wt[in_core]
            w_core[ic] += wt[in_core]
        if (~in_core).any():
            im = idx[~in_core]
            b_marg[im] += bv[~in_core] * wt[~in_core]
            w_marg[im] += wt[~in_core]
    has_core = w_core > 0.0
    has_marg = (~has_core) & (w_marg > 0.0)
    out = np.zeros((H, W), dtype=np.float32)
    cov = np.zeros((H, W), dtype=bool)
    out[qv, qu] = np.where(has_core, b_core / np.maximum(w_core, 1e-6), np.where(has_marg, b_marg / np.maximum(w_marg, 1e-6), 0.0))
    cov[qv, qu] = has_core | has_marg
    return out, cov


def _check_chord_valley_3d(
    xo: np.ndarray,
    yo: np.ndarray,
    zo: np.ndarray,
    xr: np.ndarray,
    yr: np.ndarray,
    zr: np.ndarray,
    abs_dz: np.ndarray,
    cand_mask: np.ndarray,
    *,
    valley_thr: float,
    max_off: int,
    level_scale: float,
    vol_shape: tuple[int, int, int],
    tile_cache: _TileProbCache,
    ray_m: int = 8,
) -> np.ndarray:
    """Check interior 0.5-voxel steps along chord `p_orig -> p_rep` for air-valley crossings (`b < valley_thr`)."""
    cand = cand_mask & (abs_dz >= 1.25)
    vcross = np.zeros(cand.shape, dtype=bool)
    if not cand.any():
        return vcross
    max_half = min(2 * int(max_off) - 1, int(math.floor(float(abs_dz[cand].max()) * 2.0 - 0.5)))
    safe_dz = np.maximum(abs_dz, 1e-6)
    dx, dy, dz = xr - xo, yr - yo, zr - zo
    for h in range(1, max_half + 1):
        dist = 0.5 * float(h)
        act = cand & (~vcross) & (abs_dz > dist + 0.25)
        if not act.any():
            break
        frac = np.where(act, dist / safe_dz, 0.0).astype(np.float32)
        xs = xo + frac * dx
        ys = yo + frac * dy
        zs = zo + frac * dz
        bs, cs = _sample_b_from_tile_cache(
            xs, ys, zs, act, level_scale, vol_shape, tile_cache, side=tile_cache.side, ray_m=ray_m
        )
        vcross |= act & cs & (bs < valley_thr)
    return vcross


def _dilate_4x4_cells(changed_v: np.ndarray, n_cells_r: int, n_cells_c: int) -> np.ndarray:
    """Return boolean mask of cells `(r, c)` whose 4x4 Hermite stencil `[r-1..r+2, c-1..c+2]` overlaps `changed_v`."""
    H_o, W_o = changed_v.shape
    out = np.zeros((n_cells_r, n_cells_c), dtype=bool)
    if not changed_v.any():
        return out
    rr_base = np.arange(n_cells_r, dtype=np.int32)
    cc_base = np.arange(n_cells_c, dtype=np.int32)
    for dr in (-1, 0, 1, 2):
        vr = np.clip(rr_base + dr, 0, H_o - 1)
        for dc in (-1, 0, 1, 2):
            vc = np.clip(cc_base + dc, 0, W_o - 1)
            out |= changed_v[np.ix_(vr, vc)]
    return out


def _mark_phase1_vertices(
    bad_v: np.ndarray,
    bm: np.ndarray,
    bstr: np.ndarray,
    rq: np.ndarray,
    cq: np.ndarray,
    dz_s: np.ndarray,
    it: int,
) -> None:
    """Mark nearest vertices (and single dominant corner / 4x4 Hermite tangent vertex for stuck strong violations)."""
    if not bm.any():
        return
    H_orig, W_orig = dz_s.shape
    bi, bj = np.where(bm)
    rf, cf = rq[bi, bj], cq[bi, bj]
    rn = np.clip(np.rint(rf).astype(np.int32), 0, H_orig - 1)
    cn = np.clip(np.rint(cf).astype(np.int32), 0, W_orig - 1)
    bad_v[rn, cn] = True
    if it >= 8:
        stuck = bstr[bi, bj] & (np.abs(dz_s[rn, cn]) < 0.5)
        if stuck.any():
            rfs, cfs = rf[stuck], cf[stuck]
            r0s = np.clip(np.floor(rfs).astype(np.int32), 0, max(H_orig - 2, 0))
            c0s = np.clip(np.floor(cfs).astype(np.int32), 0, max(W_orig - 2, 0))
            r1s = np.minimum(r0s + 1, H_orig - 1)
            c1s = np.minimum(c0s + 1, W_orig - 1)
            cr = np.stack([r0s, r0s, r1s, r1s], axis=0)
            cc = np.stack([c0s, c1s, c0s, c1s], axis=0)
            cmag = np.abs(dz_s[cr, cc])
            best_k = np.argmax(cmag, axis=0)
            idx_s = np.arange(rfs.size)
            max_c = cmag[best_k, idx_s]
            use_c = max_c >= 0.25
            if use_c.any():
                bad_v[cr[best_k[use_c], idx_s[use_c]], cc[best_k[use_c], idx_s[use_c]]] = True
            if it >= 12 and (~use_c).any():
                r0t, c0t = r0s[~use_c], c0s[~use_c]
                sr = np.stack([np.clip(r0t + dr, 0, H_orig - 1) for dr in (-1, 0, 1, 2) for _ in range(4)], axis=0)
                sc = np.stack([np.clip(c0t + dc, 0, W_orig - 1) for _ in range(4) for dc in (-1, 0, 1, 2)], axis=0)
                smag = np.abs(dz_s[sr, sc])
                bk_t = np.argmax(smag, axis=0)
                idx_t = np.arange(r0t.size)
                bad_v[sr[bk_t, idx_t], sc[bk_t, idx_t]] = True


def _mark_4x4_vertices(bad_v: np.ndarray, hm: np.ndarray, rq: np.ndarray, cq: np.ndarray) -> None:
    """Mark the full 4x4 Hermite stencil of every hard-violating sample."""
    if not hm.any():
        return
    H_orig, W_orig = bad_v.shape
    bi, bj = np.where(hm)
    r0 = np.clip(np.floor(rq[bi, bj]).astype(np.int32), 0, H_orig - 1)
    c0 = np.clip(np.floor(cq[bi, bj]).astype(np.int32), 0, W_orig - 1)
    for dr in (-1, 0, 1, 2):
        rr = np.clip(r0 + dr, 0, H_orig - 1)
        for dc in (-1, 0, 1, 2):
            cc = np.clip(c0 + dc, 0, W_orig - 1)
            bad_v[rr, cc] = True


def _damp_stored_offsets(
    dz_stored_lvl: np.ndarray,
    *,
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    z_orig: np.ndarray,
    nx_orig: np.ndarray,
    ny_orig: np.ndarray,
    nz_orig: np.ndarray,
    ok_orig: np.ndarray,
    in_scan_v: np.ndarray,
    nx_nat: np.ndarray,
    ny_nat: np.ndarray,
    nz_nat: np.ndarray,
    b_stack: np.ndarray,
    lobe_lo: np.ndarray,
    lobe_hi: np.ndarray,
    valid: np.ndarray,
    max_off: int,
    valley_thr: float,
    level_scale: float,
    vol_max_l0: tuple[float, float, float],
    tile_cache: _TileProbCache | None = None,
    vol_shape: tuple[int, int, int] | None = None,
    ray_m: int = 8,
    max_quality_iters: int = 20,
    max_hard_iters: int = 16,
    lobe_tol_vx: float = 0.5,
    strip_max_samples: int = 524_288,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Damp stored-vertex offsets against reopened bicubic Hermite coordinates (matching VC3D / vc_reader).

    Checks the true non-valley same-sheet lobe `[lobe_lo, lobe_hi]`, per-sample on-sheet band
    preservation (`b_raw >= valley_thr -> b_rep >= valley_thr`), 0.5-vx 3D chord valley crossings,
    and hard CT scan bounds + tile coverage. When eval resolution is coarser than 8 sub-steps/cell,
    ALWAYS checks the full 8x/cell Hermite sub-cell grid in bounded-RAM 2D cell strips with exact
    dirty-cell tracking (no coarse 4x/2x fallback on large capped ribbons). Phase 1 uses localized
    nearest-vertex damping with single-vertex stuck-corner/tangent escalation; Phase 2 halves and
    then zeroes offending 4x4 blocks until hard scan-bounds/coverage violations reach zero.
    """
    H_orig, W_orig = x_orig.shape
    H, W = valid.shape
    z_max_l0, y_max_l0, x_max_l0 = (float(vol_max_l0[0]), float(vol_max_l0[1]), float(vol_max_l0[2]))
    dz_s = dz_stored_lvl.astype(np.float32, copy=True)
    use_3d = tile_cache is not None and bool(tile_cache) and vol_shape is not None

    rows_q = np.linspace(0.0, float(max(H_orig - 1, 0)), H, dtype=np.float32)[:, None].repeat(W, axis=1)
    cols_q = np.linspace(0.0, float(max(W_orig - 1, 0)), W, dtype=np.float32)[None, :].repeat(H, axis=0)
    orig_derivs = _hermite_derivs(x_orig, y_orig, z_orig, ok_orig) if (H_orig >= 2 and W_orig >= 2) else None
    if orig_derivs is not None:
        xo_bic, yo_bic, zo_bic, ok_bic = _hermite_eval_from_derivs(orig_derivs, ok_orig, rows_q, cols_q)
    else:
        xo_bic = np.zeros((H, W), dtype=np.float32)
        yo_bic = np.zeros((H, W), dtype=np.float32)
        zo_bic = np.zeros((H, W), dtype=np.float32)
        ok_bic = np.zeros((H, W), dtype=bool)
    use_p = valid & ok_bic
    safe_lobe_lo = np.minimum(lobe_lo, 0.0).astype(np.float32)
    safe_lobe_hi = np.maximum(lobe_hi, 0.0).astype(np.float32)
    D_bd = b_stack.shape[0]
    yy_p, xx_p = np.indices((H, W))
    if use_3d:
        b_raw_p, cov_raw_p = _sample_b_from_tile_cache(
            xo_bic, yo_bic, zo_bic, use_p, level_scale, vol_shape, tile_cache, side=tile_cache.side, ray_m=ray_m
        )
        b_raw_p = np.where(cov_raw_p, b_raw_p, b_stack[max_off]).astype(np.float32)
    else:
        b_raw_p = b_stack[max_off]
    n_checked_p = int(use_p.sum())
    n_on20_p = int((use_p & (b_raw_p >= valley_thr)).sum())

    # Full 8x/cell sub-cell verification in bounded-RAM 2D cell strips whenever native grid is coarser than 8/cell
    need_mid_r = H_orig >= 2 and H < 8 * (H_orig - 1) + 1
    need_mid_c = W_orig >= 2 and W < 8 * (W_orig - 1) + 1
    has_mid = (H_orig >= 2 and W_orig >= 2) and (need_mid_r or need_mid_c)
    sub_steps_reported = 8 if has_mid else 0
    if has_mid:
        sub_r = 8 if need_mid_r else 1
        sub_c = 8 if need_mid_c else 1
        n_cells_r = H_orig - 1
        n_cells_c = W_orig - 1
        rm_all = np.linspace(0.0, float(H_orig - 1), sub_r * n_cells_r + 1, dtype=np.float32) if need_mid_r else np.arange(H_orig, dtype=np.float32)
        cm_all = np.linspace(0.0, float(W_orig - 1), sub_c * n_cells_c + 1, dtype=np.float32) if need_mid_c else np.arange(W_orig, dtype=np.float32)
        cr_all = np.minimum(np.floor(rm_all).astype(np.int32), n_cells_r - 1)
        cc_all = np.minimum(np.floor(cm_all).astype(np.int32), n_cells_c - 1)
        r_starts = np.searchsorted(cr_all, np.arange(n_cells_r, dtype=np.int32), side="left")
        r_ends = np.searchsorted(cr_all, np.arange(n_cells_r, dtype=np.int32), side="right")
        c_starts = np.searchsorted(cc_all, np.arange(n_cells_c, dtype=np.int32), side="left")
        c_ends = np.searchsorted(cc_all, np.arange(n_cells_c, dtype=np.int32), side="right")
        s_cap = max(int(strip_max_samples), (sub_r + 1) * (sub_c + 1))
        if cm_all.size * (sub_r + 1) <= s_cap:
            step_c = n_cells_c
            step_r = max(1, min(n_cells_r, int((s_cap // max(cm_all.size, 1)) // max(sub_r, 1))))
        else:
            step_r = 1
            step_c = max(1, min(n_cells_c, int((s_cap // max(sub_r + 1, 1)) // max(sub_c, 1))))
        strips: list[tuple[int, int, int, int]] = [
            (r_s, min(r_s + step_r, n_cells_r), c_s, min(c_s + step_c, n_cells_c))
            for r_s in range(0, n_cells_r, step_r)
            for c_s in range(0, n_cells_c, step_c)
        ]
        cell_checked = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_on20 = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_lobe = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_band = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_vcross = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_oob = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_uncov = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_has_bad = np.ones((n_cells_r, n_cells_c), dtype=bool)
        cell_has_hard = np.zeros((n_cells_r, n_cells_c), dtype=bool)
        sub_prev_dz: list[np.ndarray | None] = [None]

    # Incremental primary-grid 3D tile cache
    prev_p: list[np.ndarray | None] = [None, None, None]
    b_rep_p_cache = np.zeros((H, W), dtype=np.float32)
    cov_p_cache = np.zeros((H, W), dtype=bool)
    vcross_p_cache = np.zeros((H, W), dtype=bool)

    def _eval_all(cur_dz: np.ndarray, *, it_phase1: int | None = None, hard_only: bool = False) -> dict:
        dz_l0 = cur_dz * level_scale
        xr_o = np.where(ok_orig, np.where(in_scan_v, np.clip(x_orig + dz_l0 * nx_orig, 0.0, x_max_l0), x_orig), -1.0).astype(np.float32)
        yr_o = np.where(ok_orig, np.where(in_scan_v, np.clip(y_orig + dz_l0 * ny_orig, 0.0, y_max_l0), y_orig), -1.0).astype(np.float32)
        zr_o = np.where(ok_orig, np.where(in_scan_v, np.clip(z_orig + dz_l0 * nz_orig, 0.0, z_max_l0), z_orig), -1.0).astype(np.float32)
        rep_derivs = _hermite_derivs(xr_o, yr_o, zr_o, ok_orig) if (H_orig >= 2 and W_orig >= 2) else None
        if rep_derivs is not None:
            xp, yp, zp, _ = _hermite_eval_from_derivs(rep_derivs, ok_orig, rows_q, cols_q)
        else:
            xp = np.zeros((H, W), dtype=np.float32)
            yp = np.zeros((H, W), dtype=np.float32)
            zp = np.zeros((H, W), dtype=np.float32)
        dz_eff_p = np.where(
            use_p, ((xp - xo_bic) * nx_nat + (yp - yo_bic) * ny_nat + (zp - zo_bic) * nz_nat) / level_scale, 0.0
        ).astype(np.float32)
        moved_p = use_p & (((xp - xo_bic) ** 2 + (yp - yo_bic) ** 2 + (zp - zo_bic) ** 2) > 1e-10)
        if use_3d:
            if prev_p[0] is None:
                chg_p = use_p
            else:
                chg_p = use_p & ((xp != prev_p[0]) | (yp != prev_p[1]) | (zp != prev_p[2]))
            if chg_p.any():
                bp_d, cp_d = _sample_b_from_tile_cache(
                    xp, yp, zp, chg_p, level_scale, vol_shape, tile_cache, side=tile_cache.side, ray_m=ray_m
                )
                b_rep_p_cache[chg_p] = bp_d[chg_p]
                cov_p_cache[chg_p] = cp_d[chg_p]
                vc_p = _check_chord_valley_3d(
                    xo_bic, yo_bic, zo_bic, xp, yp, zp, np.abs(dz_eff_p),
                    chg_p & (b_raw_p >= valley_thr),
                    valley_thr=valley_thr, max_off=max_off, level_scale=level_scale,
                    vol_shape=vol_shape, tile_cache=tile_cache, ray_m=ray_m,
                )
                vcross_p_cache[chg_p] = vc_p[chg_p]
            prev_p[0], prev_p[1], prev_p[2] = xp.copy(), yp.copy(), zp.copy()
            b_rep_p = np.where(cov_p_cache, b_rep_p_cache, np.where(~moved_p, b_raw_p, 0.0)).astype(np.float32)
            bad_uncov_p = moved_p & (~cov_p_cache)
            bad_vcross_p = use_p & vcross_p_cache
        else:
            kf_p = np.clip(dz_eff_p + float(max_off), 0.0, float(D_bd - 1))
            k0_p = np.floor(kf_p).astype(np.int32)
            k1_p = np.minimum(k0_p + 1, D_bd - 1)
            w1_p = (kf_p - k0_p).astype(np.float32)
            b_rep_p = (1.0 - w1_p) * b_stack[k0_p, yy_p, xx_p] + w1_p * b_stack[k1_p, yy_p, xx_p]
            bad_uncov_p = np.zeros((H, W), dtype=bool)
            bad_vcross_p = np.zeros((H, W), dtype=bool)
        bad_lobe_p = use_p & ((dz_eff_p < safe_lobe_lo - lobe_tol_vx) | (dz_eff_p > safe_lobe_hi + lobe_tol_vx))
        bad_band_p = use_p & (b_raw_p >= valley_thr) & (b_rep_p < valley_thr) & (b_rep_p < b_raw_p - 1e-4)
        bad_oob_p = use_p & (
            ((xp < 0.0) & (xp < xo_bic))
            | ((xp > x_max_l0) & (xp > xo_bic))
            | ((yp < 0.0) & (yp < yo_bic))
            | ((yp > y_max_l0) & (yp > yo_bic))
            | ((zp < 0.0) & (zp < zo_bic))
            | ((zp > z_max_l0) & (zp > zo_bic))
        )
        bad_p = bad_lobe_p | bad_band_p | bad_vcross_p | bad_oob_p | bad_uncov_p
        hard_p = bad_oob_p | bad_uncov_p
        bad_v = np.zeros((H_orig, W_orig), dtype=bool)
        if it_phase1 is not None:
            bad_strong_p = (
                bad_lobe_p | bad_vcross_p | bad_oob_p | bad_uncov_p
                | (bad_band_p & ((b_raw_p >= valley_thr + 0.05) | (b_rep_p < b_raw_p - 0.03) | (np.abs(dz_eff_p) >= 1.0)))
            )
            _mark_phase1_vertices(bad_v, bad_p, bad_strong_p, rows_q, cols_q, cur_dz, it_phase1)
        elif hard_only:
            _mark_4x4_vertices(bad_v, hard_p, rows_q, cols_q)

        if has_mid and rep_derivs is not None and orig_derivs is not None:
            is_first_sub = sub_prev_dz[0] is None
            if is_first_sub:
                dirty_cell = np.ones((n_cells_r, n_cells_c), dtype=bool)
            else:
                stencil_chg = _dilate_4x4_cells(cur_dz != sub_prev_dz[0], n_cells_r, n_cells_c)
                if it_phase1 is not None:
                    dirty_cell = stencil_chg | cell_has_bad
                elif hard_only:
                    dirty_cell = stencil_chg | cell_has_hard
                else:
                    dirty_cell = stencil_chg
            if dirty_cell.any():
                for r_s, r_e, c_s, c_e in strips:
                    d_sub = dirty_cell[r_s:r_e, c_s:c_e]
                    if not d_sub.any():
                        continue
                    i0, i1 = int(r_starts[r_s]), int(r_ends[r_e - 1])
                    j0, j1 = int(c_starts[c_s]), int(c_ends[c_e - 1])
                    rm_s, cm_s = rm_all[i0:i1], cm_all[j0:j1]
                    rows_s, cols_s = np.meshgrid(rm_s, cm_s, indexing="ij")
                    lcr = (cr_all[i0:i1] - r_s)[:, None]
                    lcc = (cc_all[j0:j1] - c_s)[None, :]
                    n_rs, n_cs = r_e - r_s, c_e - c_s
                    dirty_px = d_sub[lcr, lcc]

                    xo_s, yo_s, zo_s, ok_s_bic = _hermite_eval_from_derivs(orig_derivs, ok_orig, rows_s, cols_s)
                    mx_s = cols_s * (float(max(W - 1, 0)) / float(max(W_orig - 1, 1)))
                    my_s = rows_s * (float(max(H - 1, 0)) / float(max(H_orig - 1, 1)))
                    val_s = cv2.remap(valid.astype(np.float32), mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0.99
                    in_scan_s = (
                        ok_s_bic
                        & (xo_s >= 0.0) & (xo_s <= x_max_l0)
                        & (yo_s >= 0.0) & (yo_s <= y_max_l0)
                        & (zo_s >= 0.0) & (zo_s <= z_max_l0)
                    )
                    use_s = (in_scan_s if use_3d else (ok_s_bic & val_s)) & dirty_px
                    nx_s = cv2.remap(nx_nat.astype(np.float32), mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    ny_s = cv2.remap(ny_nat.astype(np.float32), mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    nz_s = cv2.remap(nz_nat.astype(np.float32), mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    nl_s = np.maximum(np.sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s), 1e-6)
                    nx_s, ny_s, nz_s = nx_s / nl_s, ny_s / nl_s, nz_s / nl_s
                    slo_s = np.where(val_s, cv2.remap(safe_lobe_lo, mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0.0).astype(np.float32)
                    shi_s = np.where(val_s, cv2.remap(safe_lobe_hi, mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0.0).astype(np.float32)

                    xm_s, ym_s, zm_s, _ = _hermite_eval_from_derivs(rep_derivs, ok_orig, rows_s, cols_s)
                    dz_eff_s = np.where(
                        use_s, ((xm_s - xo_s) * nx_s + (ym_s - yo_s) * ny_s + (zm_s - zo_s) * nz_s) / level_scale, 0.0
                    ).astype(np.float32)
                    moved_s = use_s & (((xm_s - xo_s) ** 2 + (ym_s - yo_s) ** 2 + (zm_s - zo_s) ** 2) > 1e-10)

                    if use_3d:
                        b_raw_s, cov_raw_s = _sample_b_from_tile_cache(
                            xo_s, yo_s, zo_s, use_s, level_scale, vol_shape, tile_cache, side=tile_cache.side, ray_m=ray_m
                        )
                        slo_s = np.where(cov_raw_s, slo_s, 0.0).astype(np.float32)
                        shi_s = np.where(cov_raw_s, shi_s, 0.0).astype(np.float32)
                        b_rep_d, cov_rep_d = _sample_b_from_tile_cache(
                            xm_s, ym_s, zm_s, use_s, level_scale, vol_shape, tile_cache, side=tile_cache.side, ray_m=ray_m
                        )
                        b_rep_s = np.where(cov_rep_d, b_rep_d, np.where(~moved_s, b_raw_s, 0.0)).astype(np.float32)
                        bad_uncov_s = moved_s & (~cov_rep_d)
                        bad_vcross_s = _check_chord_valley_3d(
                            xo_s, yo_s, zo_s, xm_s, ym_s, zm_s, np.abs(dz_eff_s),
                            use_s & (b_raw_s >= valley_thr),
                            valley_thr=valley_thr, max_off=max_off, level_scale=level_scale,
                            vol_shape=vol_shape, tile_cache=tile_cache, ray_m=ray_m,
                        )
                    else:
                        bs_s = np.stack(
                            [cv2.remap(b_stack[k].astype(np.float32), mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in range(D_bd)],
                            axis=0,
                        )
                        b_raw_s = bs_s[max_off]
                        yy_s, xx_s = np.indices(rows_s.shape)
                        kf_s = np.clip(dz_eff_s + float(max_off), 0.0, float(D_bd - 1))
                        k0_s = np.floor(kf_s).astype(np.int32)
                        k1_s = np.minimum(k0_s + 1, D_bd - 1)
                        w1_s = (kf_s - k0_s).astype(np.float32)
                        b_rep_s = (1.0 - w1_s) * bs_s[k0_s, yy_s, xx_s] + w1_s * bs_s[k1_s, yy_s, xx_s]
                        bad_uncov_s = np.zeros(rows_s.shape, dtype=bool)
                        bad_vcross_s = np.zeros(rows_s.shape, dtype=bool)

                    bad_lobe_s = use_s & ((dz_eff_s < slo_s - lobe_tol_vx) | (dz_eff_s > shi_s + lobe_tol_vx))
                    bad_band_s = use_s & (b_raw_s >= valley_thr) & (b_rep_s < valley_thr) & (b_rep_s < b_raw_s - 1e-4)
                    bad_oob_s = use_s & (
                        ((xm_s < 0.0) & (xm_s < xo_s))
                        | ((xm_s > x_max_l0) & (xm_s > xo_s))
                        | ((ym_s < 0.0) & (ym_s < yo_s))
                        | ((ym_s > y_max_l0) & (ym_s > yo_s))
                        | ((zm_s < 0.0) & (zm_s < zo_s))
                        | ((zm_s > z_max_l0) & (zm_s > zo_s))
                    )
                    bad_s = bad_lobe_s | bad_band_s | bad_vcross_s | bad_oob_s | bad_uncov_s
                    hard_s = bad_oob_s | bad_uncov_s

                    n_c_strip = n_rs * n_cs
                    lcid = np.broadcast_to(lcr * n_cs + lcc, rows_s.shape)
                    if is_first_sub:
                        cell_checked[r_s:r_e, c_s:c_e] = np.bincount(lcid[use_s], minlength=n_c_strip).reshape(n_rs, n_cs)
                        cell_on20[r_s:r_e, c_s:c_e] = np.bincount(lcid[use_s & (b_raw_s >= valley_thr)], minlength=n_c_strip).reshape(n_rs, n_cs)
                    for target_arr, flag_arr in (
                        (cell_lobe, bad_lobe_s),
                        (cell_band, bad_band_s),
                        (cell_vcross, bad_vcross_s),
                        (cell_oob, bad_oob_s),
                        (cell_uncov, bad_uncov_s),
                    ):
                        cnt = np.bincount(lcid[flag_arr], minlength=n_c_strip).reshape(n_rs, n_cs)
                        target_arr[r_s:r_e, c_s:c_e][d_sub] = cnt[d_sub]
                    sub_sl = (slice(r_s, r_e), slice(c_s, c_e))
                    cell_has_bad[sub_sl][d_sub] = (
                        (cell_lobe[sub_sl] + cell_band[sub_sl] + cell_vcross[sub_sl] + cell_oob[sub_sl] + cell_uncov[sub_sl]) > 0
                    )[d_sub]
                    cell_has_hard[sub_sl][d_sub] = ((cell_oob[sub_sl] + cell_uncov[sub_sl]) > 0)[d_sub]

                    if it_phase1 is not None:
                        bad_strong_s = (
                            bad_lobe_s | bad_vcross_s | bad_oob_s | bad_uncov_s
                            | (bad_band_s & ((b_raw_s >= valley_thr + 0.05) | (b_rep_s < b_raw_s - 0.03) | (np.abs(dz_eff_s) >= 1.0)))
                        )
                        _mark_phase1_vertices(bad_v, bad_s, bad_strong_s, rows_s, cols_s, cur_dz, it_phase1)
                    elif hard_only:
                        _mark_4x4_vertices(bad_v, hard_s, rows_s, cols_s)
            sub_prev_dz[0] = cur_dz.copy()

        res_lobe_p = int(bad_lobe_p.sum())
        res_band_p = int(bad_band_p.sum())
        res_vcross_p = int(bad_vcross_p.sum())
        res_oob_p = int(bad_oob_p.sum())
        res_uncov_p = int(bad_uncov_p.sum())
        if has_mid and rep_derivs is not None and orig_derivs is not None:
            res_lobe_m = int(cell_lobe.sum())
            res_band_m = int(cell_band.sum())
            res_vcross_m = int(cell_vcross.sum())
            res_oob_m = int(cell_oob.sum())
            res_uncov_m = int(cell_uncov.sum())
            n_checked_m = int(cell_checked.sum())
            n_on20_m = int(cell_on20.sum())
        else:
            res_lobe_m = res_band_m = res_vcross_m = res_oob_m = res_uncov_m = n_checked_m = n_on20_m = 0

        return {
            "dz_eff_p": dz_eff_p,
            "bad_v": bad_v,
            "any_bad": (res_lobe_p + res_band_p + res_vcross_p + res_oob_p + res_uncov_p + res_lobe_m + res_band_m + res_vcross_m + res_oob_m + res_uncov_m) > 0,
            "any_hard": (res_oob_p + res_uncov_p + res_oob_m + res_uncov_m) > 0,
            "res_lobe": res_lobe_p + res_lobe_m,
            "res_band": res_band_p + res_band_m,
            "res_vcross": res_vcross_p + res_vcross_m,
            "res_oob": res_oob_p + res_oob_m,
            "res_uncov": res_uncov_p + res_uncov_m,
            "n_checked_m": n_checked_m,
            "n_on20_total": max(n_on20_p + n_on20_m, 1),
        }

    # Phase 1: Quality + true non-valley lobe + 3D chord valley damping (no 16-vertex cascade, no fill(0.0))
    q_iters = 0
    for it in range(int(max_quality_iters)):
        ev = _eval_all(dz_s, it_phase1=it)
        if not ev["any_bad"] or not np.any(dz_s != 0.0):
            break
        q_iters = it + 1
        scale = 0.65 if it < 14 else 0.5
        dz_s = np.where(ev["bad_v"], dz_s * scale, dz_s).astype(np.float32)

    # Phase 2: Dedicated hard-only scan-bounds & uncovered-site pass over full 4x4 Hermite stencil.
    # Halves for the first min(8, max_hard_iters) steps, then zeroes offending 4x4 blocks until clean
    # (every zeroing pass clears at least one non-zero vertex, guaranteeing termination with 0 hard violations).
    h_iters = 0
    n_halve = min(8, max(0, int(max_hard_iters)))
    max_total_hard = n_halve + int(H_orig * W_orig) + 1
    while h_iters < max_total_hard:
        ev = _eval_all(dz_s, hard_only=True)
        if not ev["any_hard"] or not np.any(dz_s != 0.0):
            break
        h_iters += 1
        bad_v = ev["bad_v"]
        if h_iters <= n_halve:
            dz_s = np.where(bad_v, dz_s * 0.5, dz_s).astype(np.float32)
        else:
            if not np.any(bad_v & (dz_s != 0.0)):
                break
            dz_s = np.where(bad_v, 0.0, dz_s).astype(np.float32)

    # Mandatory final verification AFTER both phases so reported residuals strictly match exported dz_s
    final_ev = _eval_all(dz_s)
    res_lobe = final_ev["res_lobe"]
    res_band = final_ev["res_band"]
    res_vcross = final_ev["res_vcross"]
    res_oob = final_ev["res_oob"]
    res_uncov = final_ev["res_uncov"]
    n_checked_m = final_ev["n_checked_m"]
    n_on20_total = final_ev["n_on20_total"]
    checked_on20_pct = round(float(res_band) / float(n_on20_total) * 100.0, 3)
    checked_vcross_pct = round(float(res_vcross) / float(n_on20_total) * 100.0, 3)
    hard_bounds_clean = (res_oob == 0 and res_uncov == 0)
    stats = {
        "quality_iters": q_iters,
        "hard_oob_iters": h_iters,
        "hard_bounds_clean": hard_bounds_clean,
        "within_checked_limits": (hard_bounds_clean and checked_on20_pct <= 0.5 and checked_vcross_pct <= 0.05),
        "subcell_checked": bool(has_mid),
        "subcell_steps_per_cell": sub_steps_reported,
        "direct_3d_checked": bool(use_3d),
        "primary_checked_samples": n_checked_p,
        "subcell_checked_samples": n_checked_m,
        "checked_samples": n_checked_p + n_checked_m,
        "residual_lobe_violations": res_lobe,
        "residual_band_violations": res_band,
        "residual_vcross_violations": res_vcross,
        "residual_oob_violations": res_oob,
        "residual_uncovered_violations": res_uncov,
        "checked_sample_on20_drop_pct": checked_on20_pct,
        "checked_sample_vcross_pct": checked_vcross_pct,
    }
    return dz_s, final_ev["dz_eff_p"], stats


def _assign_pixels_to_tiles(tiles, z_lvl64, y_lvl64, x_lvl64, in_vol, vol_shape, *, side, ray_m):
    """The v1.2 per-tile full-image mask loop of `sparse_surface_atlas_eval`, verbatim."""
    Z_vol, Y_vol, X_vol = vol_shape
    z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)
    active_tiles: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for z0, y0, x0 in tiles:
        z1, y1, x1 = z0 + side, y0 + side, x0 + side
        mz_lo = 0 if z0 == 0 else ray_m
        my_lo = 0 if y0 == 0 else ray_m
        mx_lo = 0 if x0 == 0 else ray_m
        z_hi_ok = (z_lvl64 <= z_max_lvl) if z1 >= Z_vol else (z_lvl64 < float(z1 - ray_m))
        y_hi_ok = (y_lvl64 <= y_max_lvl) if y1 >= Y_vol else (y_lvl64 < float(y1 - ray_m))
        x_hi_ok = (x_lvl64 <= x_max_lvl) if x1 >= X_vol else (x_lvl64 < float(x1 - ray_m))
        in_tile = (
            in_vol
            & (z_lvl64 >= float(z0 + mz_lo)) & z_hi_ok
            & (y_lvl64 >= float(y0 + my_lo)) & y_hi_ok
            & (x_lvl64 >= float(x0 + mx_lo)) & x_hi_ok
        )
        if not in_tile.any():
            continue
        vi, ui = np.where(in_tile)
        active_tiles.append((z0, y0, x0, vi, ui))
    return active_tiles
