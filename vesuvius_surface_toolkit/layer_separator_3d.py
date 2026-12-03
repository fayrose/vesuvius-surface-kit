"""3D papyrus layer separator: C++17 3D Mutex Watershed loader + Normal-Bundle GASP (MIT License)."""
from __future__ import annotations

import argparse
import ctypes
import heapq
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np


def solve_gasp_average_linkage(
    n_nodes: int,
    hard_mutex_pairs: list[tuple[int, int]],
    signed_edges: list[tuple[int, int, float, float, float]],
    *,
    rep_mult: float = 1.6,
    merge_thr: float = 0.05,
) -> tuple[list[int], int, int]:
    """Bailoni et al. (2022) GASP signed average-linkage clustering with hard normal-bundle mutex.

    Args:
        n_nodes: Number of graph nodes (e.g. 2D connected sheet strands across Z slices).
        hard_mutex_pairs: Pairs (u, v) that MUST NEVER merge (e.g. same-slice or normal-ray mutex).
        signed_edges: List of (u, v, sum_attr, sum_rep, count) unsigned weighted edges.
        rep_mult: Repulsive weight multiplier in signed average linkage `(sa - rep_mult * sr) / cnt`.
        merge_thr: Minimum signed average-linkage score required to merge two clusters.

    Returns:
        (roots, n_merged, n_blocked) where `roots[i]` is the canonical cluster root for node `i`.
    """
    parent = list(range(n_nodes))
    alive = [True] * n_nodes

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    mutex: list[set[int]] = [set() for _ in range(n_nodes)]
    for u, v in hard_mutex_pairs:
        if u != v and 0 <= u < n_nodes and 0 <= v < n_nodes:
            mutex[u].add(v)
            mutex[v].add(u)

    adj: list[dict[int, list[float]]] = [{} for _ in range(n_nodes)]
    for u, v, sa, sr, cnt in signed_edges:
        if u == v or u < 0 or v < 0 or u >= n_nodes or v >= n_nodes:
            continue
        if not (math.isfinite(sa) and math.isfinite(sr) and math.isfinite(cnt) and cnt > 0.0):
            continue
        if v in adj[u]:
            e = adj[u][v]
            e[0] += sa
            e[1] += sr
            e[2] += cnt
            adj[v][u] = e[:]
        else:
            adj[u][v] = [float(sa), float(sr), float(cnt)]
            adj[v][u] = [float(sa), float(sr), float(cnt)]

    heap: list[tuple[float, int, int, float]] = []
    for u in range(n_nodes):
        for v, e in adj[u].items():
            if u < v and v not in mutex[u]:
                w = (e[0] - rep_mult * e[1]) / max(e[2], 1e-6)
                if w > merge_thr:
                    heapq.heappush(heap, (-(w + 0.015 * float(np.log1p(e[2]))), u, v, e[2]))

    n_merged, n_blocked = 0, 0
    while heap:
        _, u, v, cnt_snap = heapq.heappop(heap)
        ru, rv = find(u), find(v)
        if ru == rv or not alive[ru] or not alive[rv]:
            continue
        if rv not in adj[ru]:
            continue
        cur = adj[ru][rv]
        if abs(cur[2] - cnt_snap) > 1e-6:
            continue
        if rv in mutex[ru]:
            n_blocked += 1
            continue
        w = (cur[0] - rep_mult * cur[1]) / max(cur[2], 1e-6)
        if w <= merge_thr:
            continue

        if len(adj[ru]) + len(mutex[ru]) < len(adj[rv]) + len(mutex[rv]):
            ru, rv = rv, ru
        parent[rv] = ru
        alive[rv] = False
        adj[ru].pop(rv, None)
        adj[rv].pop(ru, None)

        for m in list(mutex[rv]):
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
                    heapq.heappush(heap, (-(w_new + 0.015 * float(np.log1p(e[2]))), ru, rnb, e[2]))
        adj[rv].clear()
        n_merged += 1

    return [find(i) for i in range(n_nodes)], n_merged, n_blocked


def load_layer_separator_3d(lib_path: str | Path) -> ctypes.CDLL:
    """Load compiled C++17 `liblayer_separator_3d` shared library (.so / .dylib / .dll) with exact ctypes signature."""
    lib_p = Path(lib_path)
    if not lib_p.is_file():
        raise FileNotFoundError(
            f"Compiled layer_separator_3d library not found at {lib_p}. "
            "Build it via `bash csrc/build_layer_separator_3d.sh`."
        )
    lib = ctypes.CDLL(str(lib_p))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.mutex_watershed_3d.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        u8p,
        u8p,
        u8p,
        u8p,
        u8p,
        u8p,
        u8p,
        u8p,
        u8p,
        u8p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        i32p,
    ]
    lib.mutex_watershed_3d.restype = ctypes.c_int
    if hasattr(lib, "mutex_watershed_3d_ex"):
        lib.mutex_watershed_3d_ex.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            i32p,
        ]
        lib.mutex_watershed_3d_ex.restype = ctypes.c_int
    if hasattr(lib, "mutex_watershed_3d_full"):
        u8pp = ctypes.POINTER(u8p)
        f32p = ctypes.POINTER(ctypes.c_float)
        lib.mutex_watershed_3d_full.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8p,
            u8pp,
            i32p,
            i32p,
            i32p,
            ctypes.c_int,
            f32p,
            f32p,
            f32p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            i32p,
        ]
        lib.mutex_watershed_3d_full.restype = ctypes.c_int
    return lib


# All 9 extra 3D Z-axis & long-range repulsive channels predicted by Atlas-Aff18:
# (channel_idx, dz, dy, dx)
ATLAS_AFF18_EXTRA_REP_SPECS: tuple[tuple[int, int, int, int], ...] = (
    (5, 2, 0, 0),
    (10, 4, 0, 0),
    (11, 2, 0, 3),
    (12, 0, 0, 8),
    (13, 0, 8, 0),
    (14, 0, 6, 6),
    (15, 0, 6, -6),
    (16, 8, 0, 0),
    (17, 0, 4, -7),
)


def separate_layers_3d(
    lib: ctypes.CDLL,
    band: np.ndarray,
    aff18: np.ndarray,
    *,
    config=None,
    off: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Separate glued 3D papyrus layers using Full-3D Long-Range Mutex Watershed on `(band, aff18)`.

    Args:
        lib: Loaded `liblayer_separator_3d` library from `load_layer_separator_3d(...)`.
        band: `(Z, H, W)` float32 `[0, 1]` or uint8 `[0, 255]` sheet-band probability volume.
        aff18: `(18, Z, H, W)` (or `(10, Z, H, W)` when `use_full_3d_long_range=False`) affinity volume.
        config: Optional `LayerSeparatorConfig` dataclass (uses validation-locked defaults if omitted).
        off: Optional `(3, Z, H, W)` float32 3D sheet-center offset volume `(ox, oy, oz)`.

    Returns:
        `(labels_i32, n_components)` where `labels_i32` has shape `(Z, H, W)` and `0` is background.
    """
    band_arr = np.asarray(band)
    aff_arr = np.asarray(aff18)
    if band_arr.ndim != 3:
        raise ValueError(f"Expected 3D (Z, H, W) band array, got shape {band_arr.shape}")
    Z, H, W = band_arr.shape
    if Z <= 0 or H <= 0 or W <= 0:
        raise ValueError(f"Expected non-empty 3D (Z, H, W) band array, got shape {band_arr.shape}")
    if aff_arr.ndim != 4 or aff_arr.shape[1:] != (Z, H, W):
        raise ValueError(f"Expected 4D (C, Z, H, W) aff array matching {(Z, H, W)}, got {aff_arr.shape}")

    band_thr = int(config.band_thr) if config is not None else 90
    attr_thr = int(config.attr_thr) if config is not None else 118
    rep_thr = int(config.rep_thr) if config is not None else 132
    rep_boost = int(config.rep_boost) if config is not None else -2
    min_voxels = int(config.min_voxels) if config is not None else 45
    use_full = bool(getattr(config, "use_full_3d_long_range", True)) if config is not None else True
    off_div_thr = float(getattr(config, "off_div_thr", 0.0)) if config is not None else 0.0

    def _to_u8(arr: np.ndarray, name: str) -> np.ndarray:
        if arr.dtype == np.uint8:
            return np.ascontiguousarray(arr)
        clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if clean.size > 0 and float(clean.max()) > 1.001:
            raise ValueError(
                f"Expected `{name}` probabilities in [0, 1] or uint8 [0, 255], got dtype={arr.dtype} max={float(clean.max()):.3f}"
            )
        return np.ascontiguousarray(np.clip(np.rint(clean * 255.0), 0.0, 255.0).astype(np.uint8))

    b_u8 = _to_u8(band_arr, "band")
    if band_arr.dtype == np.uint8 and b_u8.size > 0 and int(b_u8.max()) == 1 and band_thr > 1:
        warnings.warn(
            f"Received uint8 `band` with max==1 while band_thr={band_thr}; "
            "all voxels will be treated as background. Pass float [0, 1] probabilities or uint8 [0, 255] values.",
            UserWarning,
            stacklevel=2,
        )
    a_u8 = _to_u8(aff_arr, "aff18")
    n_ch = a_u8.shape[0]
    if n_ch < 10:
        raise ValueError(f"Need at least 10 affinity channels, got {n_ch}")
    ch = [np.ascontiguousarray(a_u8[i]) for i in range(n_ch)]

    u8p = ctypes.POINTER(ctypes.c_uint8)
    u8pp = ctypes.POINTER(u8p)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    out = np.zeros((Z, H, W), dtype=np.int32)

    if hasattr(lib, "mutex_watershed_3d_full"):
        specs = [s for s in ATLAS_AFF18_EXTRA_REP_SPECS if s[0] < n_ch] if use_full else []
        n_ext = len(specs)
        if n_ext > 0:
            ext_ptrs = (u8p * n_ext)(*[ch[c].ctypes.data_as(u8p) for c, _, _, _ in specs])
            ext_dz = np.ascontiguousarray([dz for _, dz, _, _ in specs], dtype=np.int32)
            ext_dy = np.ascontiguousarray([dy for _, _, dy, _ in specs], dtype=np.int32)
            ext_dx = np.ascontiguousarray([dx for _, _, _, dx in specs], dtype=np.int32)
            p_ext = ctypes.cast(ext_ptrs, u8pp)
            p_dz, p_dy, p_dx = ext_dz.ctypes.data_as(i32p), ext_dy.ctypes.data_as(i32p), ext_dx.ctypes.data_as(i32p)
        else:
            ext_ptrs = ext_dz = ext_dy = ext_dx = None
            p_ext = ctypes.cast(None, u8pp)
            p_dz = p_dy = p_dx = ctypes.cast(None, i32p)

        if off is not None and off_div_thr > 0.0:
            if off.shape != (3, Z, H, W):
                raise ValueError(f"Expected off shape {(3, Z, H, W)}, got {off.shape}")
            ox = np.ascontiguousarray(off[0], dtype=np.float32)
            oy = np.ascontiguousarray(off[1], dtype=np.float32)
            oz = np.ascontiguousarray(off[2], dtype=np.float32)
            p_oz, p_oy, p_ox = oz.ctypes.data_as(f32p), oy.ctypes.data_as(f32p), ox.ctypes.data_as(f32p)
        else:
            ox = oy = oz = None
            p_oz = p_oy = p_ox = ctypes.cast(None, f32p)

        n_comp = int(
            lib.mutex_watershed_3d_full(
                Z,
                H,
                W,
                b_u8.ctypes.data_as(u8p),
                ch[0].ctypes.data_as(u8p),
                ch[1].ctypes.data_as(u8p),
                ch[2].ctypes.data_as(u8p),
                ch[3].ctypes.data_as(u8p),
                ch[4].ctypes.data_as(u8p),
                ch[6].ctypes.data_as(u8p),
                ch[7].ctypes.data_as(u8p),
                ch[8].ctypes.data_as(u8p),
                ch[9].ctypes.data_as(u8p),
                p_ext,
                p_dz,
                p_dy,
                p_dx,
                n_ext,
                p_oz,
                p_oy,
                p_ox,
                float(off_div_thr),
                band_thr,
                attr_thr,
                rep_thr,
                min_voxels,
                rep_boost,
                out.ctypes.data_as(i32p),
            )
        )
        if n_comp == -1:
            raise MemoryError(f"C++ layer_separator_3d ran out of memory on shape {(Z, H, W)}")
        if n_comp < 0:
            raise RuntimeError(f"C++ layer_separator_3d failed with internal error code {n_comp}")
        return out, n_comp

    # Fallback for older compiled binaries without mutex_watershed_3d_full
    if use_full or (off is not None and off_div_thr > 0.0):
        warnings.warn(
            "Loaded layer_separator_3d library lacks mutex_watershed_3d_full; falling back to XY-6 repulsive edges "
            "(rebuild via `bash csrc/build_layer_separator_3d.sh` for full 15-edge 3D support).",
            RuntimeWarning,
            stacklevel=2,
        )
    if hasattr(lib, "mutex_watershed_3d_ex"):
        n_comp = int(
            lib.mutex_watershed_3d_ex(
                Z,
                H,
                W,
                b_u8.ctypes.data_as(u8p),
                ch[0].ctypes.data_as(u8p),
                ch[1].ctypes.data_as(u8p),
                ch[2].ctypes.data_as(u8p),
                ch[3].ctypes.data_as(u8p),
                ch[4].ctypes.data_as(u8p),
                ch[6].ctypes.data_as(u8p),
                ch[7].ctypes.data_as(u8p),
                ch[8].ctypes.data_as(u8p),
                ch[9].ctypes.data_as(u8p),
                band_thr,
                attr_thr,
                rep_thr,
                min_voxels,
                rep_boost,
                out.ctypes.data_as(i32p),
            )
        )
        if n_comp == -1:
            raise MemoryError(f"C++ layer_separator_3d ran out of memory on shape {(Z, H, W)}")
        if n_comp < 0:
            raise RuntimeError(f"C++ layer_separator_3d failed with internal error code {n_comp}")
        return out, n_comp

    if rep_boost != 8:
        warnings.warn(
            f"Loaded legacy layer_separator_3d binary lacks mutex_watershed_3d_ex; ignoring rep_boost={rep_boost} (using +8).",
            RuntimeWarning,
            stacklevel=2,
        )
    n_comp = int(
        lib.mutex_watershed_3d(
            Z,
            H,
            W,
            b_u8.ctypes.data_as(u8p),
            ch[0].ctypes.data_as(u8p),
            ch[1].ctypes.data_as(u8p),
            ch[2].ctypes.data_as(u8p),
            ch[3].ctypes.data_as(u8p),
            ch[4].ctypes.data_as(u8p),
            ch[6].ctypes.data_as(u8p),
            ch[7].ctypes.data_as(u8p),
            ch[8].ctypes.data_as(u8p),
            ch[9].ctypes.data_as(u8p),
            band_thr,
            attr_thr,
            rep_thr,
            min_voxels,
            out.ctypes.data_as(i32p),
        )
    )
    return out, n_comp


def resolve_layer_separator_lib(lib_path: str | Path | None = None) -> Path:
    """Locate compiled `liblayer_separator_3d.{so,dylib,dll}` automatically or validate an explicit path."""
    if lib_path is not None:
        p = Path(lib_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(
            f"Compiled layer_separator_3d library not found at {p}. "
            "Build it via `bash csrc/build_layer_separator_3d.sh`."
        )

    env_lib = os.environ.get("LAYER_SEPARATOR_3D_LIB", "").strip()
    if env_lib:
        p = Path(env_lib).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"LAYER_SEPARATOR_3D_LIB points to missing file: {p}")

    pkg_root = Path(__file__).resolve().parent.parent
    if sys.platform == "darwin":
        names = ("liblayer_separator_3d.dylib", "liblayer_separator_3d.so", "liblayer_separator_3d.dll")
    elif sys.platform == "win32":
        names = ("liblayer_separator_3d.dll", "liblayer_separator_3d.so", "liblayer_separator_3d.dylib")
    else:
        names = ("liblayer_separator_3d.so", "liblayer_separator_3d.dylib", "liblayer_separator_3d.dll")
    search_dirs = (pkg_root / "csrc", Path.cwd() / "csrc", Path.cwd())
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        "Could not locate compiled liblayer_separator_3d.{so,dylib,dll} in csrc/ or CWD. "
        "Build it via `bash csrc/build_layer_separator_3d.sh` or pass --lib / set LAYER_SEPARATOR_3D_LIB."
    )


def _hsv_to_rgb_vec(h: np.ndarray, s: float = 0.82, v: float = 0.95) -> np.ndarray:
    """Pure-NumPy vectorized HSV->RGB conversion returning uint8 (..., 3)."""
    h6 = (h % 1.0) * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.clip(np.rint(np.stack([r, g, b], axis=-1) * 255.0), 0.0, 255.0).astype(np.uint8)


def render_layer_overlay_rgb(
    labels_2d: np.ndarray,
    ct_2d: np.ndarray | None = None,
    *,
    alpha: float = 0.55,
) -> np.ndarray:
    """Render a deterministic distinct-color RGB overlay of 2D papyrus sheet instance IDs (`0` = background)."""
    lbl = np.asarray(labels_2d)
    if lbl.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) labels_2d, got shape {lbl.shape}")
    if not (math.isfinite(alpha) and 0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be finite in [0, 1], got {alpha}")
    H, W = lbl.shape

    if ct_2d is not None:
        ct = np.asarray(ct_2d, dtype=np.float32)
        if ct.shape != (H, W):
            raise ValueError(f"ct_2d shape {ct.shape} must match labels_2d shape {(H, W)}")
        fin = np.isfinite(ct)
        if fin.any():
            lo, hi = np.percentile(ct[fin], [1.0, 99.0])
            if hi - lo < 1e-5:
                gray = np.clip(ct, 0.0, 255.0)
            else:
                gray = np.clip((ct - lo) / (hi - lo) * 255.0, 0.0, 255.0)
            gray = np.where(fin, gray, 0.0).astype(np.uint8)
        else:
            gray = np.zeros((H, W), dtype=np.uint8)
        base = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        base = np.full((H, W, 3), (18, 20, 24), dtype=np.uint8)

    fg = np.isfinite(lbl) & (lbl > 0)
    if not fg.any():
        return base

    hues = (lbl[fg].astype(np.float64) * 0.6180339887498949 + 0.13) % 1.0
    colors = _hsv_to_rgb_vec(hues)
    out = base.copy()
    if ct_2d is not None:
        a = float(alpha)
        blended = (1.0 - a) * base[fg].astype(np.float32) + a * colors.astype(np.float32)
        out[fg] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    else:
        out[fg] = colors
    return out


def _load_array_file(path: Path) -> np.ndarray:
    p = path.expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        return np.load(str(p))
    if suf in (".tif", ".tiff"):
        import tifffile

        return tifffile.imread(str(p))
    raise ValueError(f"Unsupported array format '{p.suffix}' for {p} (expected .npy, .tif, or .tiff)")


def _run_self_test(lib_path: str | Path | None = None) -> int:
    """Pure-CPU self-test covering Normal-Bundle GASP, RGB overlay rendering, and (if built) C++17 3D Mutex."""
    roots, n_merged, n_blocked = solve_gasp_average_linkage(
        3,
        hard_mutex_pairs=[(1, 2)],
        signed_edges=[(0, 1, 8.0, 0.2, 8.0), (0, 2, 6.0, 0.2, 6.0)],
    )
    assert roots[0] == roots[1] and roots[0] != roots[2], f"GASP mutex failed: {roots}"
    assert n_merged == 1 and n_blocked >= 1, f"Unexpected GASP counts: {n_merged}, {n_blocked}"

    dummy_lbl = np.zeros((16, 16), dtype=np.int32)
    dummy_lbl[2:6, :] = 1
    dummy_lbl[10:14, :] = 2
    dummy_ct = np.full((16, 16), 140, dtype=np.uint8)
    ov = render_layer_overlay_rgb(dummy_lbl, dummy_ct)
    assert ov.shape == (16, 16, 3) and ov.dtype == np.uint8
    assert not np.array_equal(ov[4, 8], ov[12, 8]), "Distinct sheet IDs must get distinct overlay colors"

    try:
        resolved = resolve_layer_separator_lib(lib_path)
    except FileNotFoundError:
        print(
            "[vesuvius-separate-layers --self-test] PASS (pure-CPU GASP + overlay OK; "
            "compiled liblayer_separator_3d not found — run `bash csrc/build_layer_separator_3d.sh --test` to test C++17 solver)"
        )
        return 0

    from .config import LayerSeparatorConfig

    lib = load_layer_separator_3d(resolved)
    Z, H, W = 8, 24, 24
    band = np.zeros((Z, H, W), dtype=np.float32)
    band[:, 6:8, :] = 0.95
    band[:, 10:12, :] = 0.95
    band[:, 8:10, 12] = 0.90  # 1-voxel crushed pinch bridge between sheets 1 and 2

    aff = np.full((18, Z, H, W), 0.95, dtype=np.float32)
    aff[4, :, 6:10, :] = 0.02
    aff[7, :, 5:10, :] = 0.02
    aff[8, :, 5:10, :] = 0.02
    aff[9, :, 5:10, :] = 0.02

    cfg = LayerSeparatorConfig(band_thr=90, attr_thr=118, rep_thr=132, rep_boost=-2, min_voxels=20)
    labels, n_sheets = separate_layers_3d(lib, band, aff, config=cfg)
    l1 = int(labels[4, 6, 4])
    l2 = int(labels[4, 11, 4])
    assert n_sheets >= 2 and l1 > 0 and l2 > 0 and l1 != l2, (
        f"Expected 2 separated sheets across pinch bridge, got n_sheets={n_sheets}, l1={l1}, l2={l2}"
    )
    print(
        f"[vesuvius-separate-layers --self-test] PASS (GASP + overlay + C++17 Full-3D Mutex `{resolved.name}`: "
        f"separated crushed 2-sheet pinch into {n_sheets} distinct sheets)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `vesuvius-separate-layers` (Atlas-Aff18 + C++17 Full-3D Mutex Watershed)."""
    ap = argparse.ArgumentParser(
        prog="vesuvius-separate-layers",
        description="Separate crushed 3D papyrus layers from a raw CT cube (via Atlas-Aff18) or precomputed (band, aff18) maps.",
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in CPU self-test and exit.")
    ap.add_argument("--ct", type=Path, default=None, help="Input 3D raw uint8 [0..255] CT volume (.tif/.tiff/.npy).")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Atlas-Aff18 checkpoint (.safetensors or .pt).")
    ap.add_argument("--atlas-dir", type=Path, default=None, help="Path to Qualzz20/atlas-mini-h repo (or set ATLAS_MINI_H_DIR).")
    ap.add_argument("--band", type=Path, default=None, help="Precomputed 3D band probability (.npy/.tif) for CPU-only solve.")
    ap.add_argument("--aff", type=Path, default=None, help="Precomputed 4D (18,Z,H,W) affinity probability (.npy) for CPU-only solve.")
    ap.add_argument("--npz", type=Path, default=None, help="Precomputed .npz containing `band` and `aff18` (optional `ct`, `off`).")
    ap.add_argument("--lib", type=Path, default=None, help="Path to compiled liblayer_separator_3d.{so,dylib,dll} (auto-detected if omitted).")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for labels_3d.tif, mid_slice_overlay.png, and summary.json.")
    ap.add_argument("--device", type=str, default=None, help="PyTorch device for Atlas-Aff18 inference (default: cuda if available else cpu).")
    ap.add_argument("--band-thr", type=int, default=90, help="Sheet-band uint8 threshold [0..255] (default: 90).")
    ap.add_argument("--attr-thr", type=int, default=118, help="Attractive affinity uint8 threshold (default: 118).")
    ap.add_argument("--rep-thr", type=int, default=132, help="Repulsive affinity uint8 threshold (default: 132).")
    ap.add_argument("--rep-boost", type=int, default=-2, help="Repulsive priority boost (default: -2, calibrated for Atlas-Aff18).")
    ap.add_argument("--min-voxels", type=int, default=45, help="Minimum voxels per separated sheet (default: 45).")
    ap.add_argument("--off-div-thr", type=float, default=0.0, help="Optional 3D offset divergence threshold (>0 enables offset barrier; default: 0.0).")
    ap.add_argument("--xy6-only", action="store_true", help="Disable extra 9 Z/long-range repulsive edges (use core XY-6 only).")
    ap.add_argument("--export-tifxyz", action="store_true", help="Also unroll separated sheets into standard .tifxyz meshes under <out-dir>/tifxyz_sheets/.")
    ap.add_argument("--voxel-um", type=float, default=9.362, help="Physical voxel size in microns when --export-tifxyz is set (default: 9.362).")
    ap.add_argument("--tifxyz-grid-step", type=int, default=4, help=".tifxyz coarse grid step when --export-tifxyz is set (default: 4).")
    ap.add_argument("--tifxyz-top-k", type=int, default=10, help="Max sheets to export when --export-tifxyz is set (default: 10).")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test(args.lib)

    if args.out_dir is None:
        ap.error("--out-dir is required unless --self-test is passed.")

    has_npz = args.npz is not None
    has_pre = (args.band is not None) or (args.aff is not None)
    has_ckpt = args.checkpoint is not None
    if has_pre and (args.band is None or args.aff is None):
        ap.error("Both --band and --aff must be provided together.")
    if sum(int(x) for x in (has_npz, has_pre, has_ckpt)) != 1:
        ap.error("Provide exactly one input mode: (--ct + --checkpoint), (--band + --aff), or --npz.")
    if has_ckpt and args.ct is None:
        ap.error("--ct is required when using --checkpoint.")

    from .config import LayerSeparatorConfig

    try:
        cfg = LayerSeparatorConfig(
            band_thr=args.band_thr,
            attr_thr=args.attr_thr,
            rep_thr=args.rep_thr,
            rep_boost=args.rep_boost,
            min_voxels=args.min_voxels,
            use_full_3d_long_range=not args.xy6_only,
            off_div_thr=args.off_div_thr,
        )
        unroll_cfg = None
        if args.export_tifxyz:
            from .config import UnrollConfig

            unroll_cfg = UnrollConfig(
                voxel_um=args.voxel_um,
                dz_step=1,
                grid_step=args.tifxyz_grid_step,
                top_k=args.tifxyz_top_k,
            )
    except ValueError as exc:
        ap.error(str(exc))

    # Fail fast if compiled C++17 solver library is missing before loading model weights
    lib_p = resolve_layer_separator_lib(args.lib)
    lib = load_layer_separator_3d(lib_p)

    ct_vol: np.ndarray | None = None
    off_vol: np.ndarray | None = None
    if has_npz:
        npz_p = args.npz.expanduser()
        if not npz_p.is_file():
            ap.error(f"Input .npz file not found: {npz_p}")
        with np.load(str(npz_p)) as data:
            keys = list(data.files)
            if "band" not in data:
                raise ValueError(f"Expected key 'band' in {args.npz}, found keys: {keys}")
            aff_key = "aff18" if "aff18" in data else ("aff" if "aff" in data else None)
            if aff_key is None:
                raise ValueError(f"Expected key 'aff18' or 'aff' in {args.npz}, found keys: {keys}")
            band = np.array(data["band"])
            aff = np.array(data[aff_key])
            if args.ct is not None:
                ct_vol = _load_array_file(args.ct)
            elif "ct" in data:
                ct_vol = np.array(data["ct"])
            if cfg.off_div_thr > 0.0 and "off" in data:
                off_vol = np.array(data["off"])
    elif has_pre:
        band = _load_array_file(args.band)
        aff = _load_array_file(args.aff)
        if args.ct is not None:
            ct_vol = _load_array_file(args.ct)
    else:
        from .models.atlas_plus import load_atlas_aff18, predict_cube, predict_volume_tiled

        ct_vol = _load_array_file(args.ct)
        model = load_atlas_aff18(args.checkpoint, atlas_dir=args.atlas_dir, device=args.device)
        if max(ct_vol.shape) > 128 or any((d % 8) != 0 for d in ct_vol.shape):
            band, _, aff, off_pred = predict_volume_tiled(model, ct_vol, tile_size=128, stride=96, device=args.device)
        else:
            band, _, aff, off_pred = predict_cube(model, ct_vol, device=args.device)
        assert aff is not None
        if cfg.off_div_thr > 0.0:
            off_vol = off_pred

    if ct_vol is not None and ct_vol.shape != band.shape:
        raise ValueError(f"CT volume shape {ct_vol.shape} must match band shape {band.shape}")

    labels, n_sheets = separate_layers_3d(lib, band, aff, config=cfg, off=off_vol)
    if labels.shape[0] <= 0 or labels.shape[1] <= 0 or labels.shape[2] <= 0:
        raise ValueError(f"Separated labels volume must be non-empty, got shape {labels.shape}")
    if unroll_cfg is not None and any(d < 2 for d in labels.shape):
        ap.error(f"--export-tifxyz requires a 3D volume with all axes >= 2, got shape {labels.shape}")

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    import tifffile

    labels_tif = out_dir / "labels_3d.tif"
    tifffile.imwrite(str(labels_tif), labels.astype(np.int32), compression="zlib")

    mid_z = labels.shape[0] // 2
    ov_rgb = render_layer_overlay_rgb(labels[mid_z], ct_vol[mid_z] if ct_vol is not None else None)
    import cv2

    ov_png = out_dir / "mid_slice_overlay.png"
    if not cv2.imwrite(str(ov_png), cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Failed to write overlay PNG to {ov_png}")

    exported_sheets: list[dict] | None = None
    if unroll_cfg is not None:
        from .sheet_unroller import export_labels_to_tifxyz

        exported_sheets = export_labels_to_tifxyz(labels, out_dir / "tifxyz_sheets", config=unroll_cfg)

    fg_voxels = int((labels > 0).sum())
    summary = {
        "shape_zyx": [int(x) for x in labels.shape],
        "n_sheets": int(n_sheets),
        "foreground_voxels": fg_voxels,
        "foreground_frac": round(float(fg_voxels / max(int(labels.size), 1)), 6),
        "config": {
            "band_thr": cfg.band_thr,
            "attr_thr": cfg.attr_thr,
            "rep_thr": cfg.rep_thr,
            "rep_boost": cfg.rep_boost,
            "min_voxels": cfg.min_voxels,
            "use_full_3d_long_range": cfg.use_full_3d_long_range,
            "off_div_thr": cfg.off_div_thr,
        },
        "lib_path": str(lib_p),
        "outputs": {
            "labels_3d": str(labels_tif),
            "mid_slice_overlay": str(ov_png),
        },
    }
    if exported_sheets is not None:
        summary["exported_tifxyz_count"] = len(exported_sheets)
        summary["outputs"]["tifxyz_sheets_dir"] = str(out_dir / "tifxyz_sheets")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[vesuvius-separate-layers] Separated {n_sheets} sheets in shape {labels.shape} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
