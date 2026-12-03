"""Before/after ink change visualization & unveiled-ink hotspot detection (MIT License).

Model-agnostic pure-CPU utility for evaluating any surface, alignment, unrolling, or ink-detector
experiment: compares a `before` and `after` 2D ink probability map, renders a signed Red/Green
Ink Change Map (Green = newly revealed ink, Red = cleared false-positive noise), and automatically
clusters and ranks localized unveiled-ink hotspots in physical microns.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
import tifffile

from vesuvius_surface_toolkit.config import InkDiffConfig


def _validate_2d_pair(
    before_prob: np.ndarray,
    after_prob: np.ndarray,
    valid_mask: np.ndarray | None = None,
    dz_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    b = np.asarray(before_prob, dtype=np.float32)
    a = np.asarray(after_prob, dtype=np.float32)
    if b.ndim != 2 or a.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) ink maps, got before={b.shape}, after={a.shape}")
    if b.shape != a.shape:
        raise ValueError(f"Shape mismatch: before={b.shape} vs after={a.shape}")
    valid = np.isfinite(b) & np.isfinite(a)
    if valid_mask is not None:
        m = np.asarray(valid_mask)
        if m.shape != b.shape:
            raise ValueError(f"valid_mask shape {m.shape} does not match ink map shape {b.shape}")
        valid = valid & m.astype(bool)
    dz_arr: np.ndarray | None = None
    if dz_map is not None:
        dz_arr = np.asarray(dz_map, dtype=np.float32)
        if dz_arr.shape != b.shape:
            raise ValueError(f"dz_map shape {dz_arr.shape} does not match ink map shape {b.shape}")
    b_clean = np.clip(np.where(valid, b, 0.0), 0.0, 1.0).astype(np.float32, copy=False)
    a_clean = np.clip(np.where(valid, a, 0.0), 0.0, 1.0).astype(np.float32, copy=False)
    return b_clean, a_clean, valid, dz_arr


def _read_raw_2d_image(path: Path) -> tuple[np.ndarray, np.dtype]:
    """Read `.npy`, `.tif`/`.tiff`, or standard image into 2D while preserving original dtype."""
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    suf = path.suffix.lower()
    if suf == ".npy":
        arr = np.load(str(path), allow_pickle=False)
        orig_dtype = arr.dtype
    elif suf in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
        orig_dtype = arr.dtype
    else:
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"Could not decode image file: {path}")
        orig_dtype = arr.dtype
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
            elif arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)

    if arr.ndim == 3:
        if arr.shape[2] in (3, 4):
            arr = arr[..., :3].astype(np.float32).mean(axis=2)
        elif arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[2] == 1:
            arr = arr[..., 0]
        else:
            raise ValueError(f"Expected a 2D grayscale or RGB array, got shape {arr.shape} from {path}")
    elif arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {arr.shape} from {path}")
    return arr, orig_dtype


def load_ink_map(
    path: str | Path,
    *,
    black_on_white: bool = False,
    contrast_lo: float | None = None,
    contrast_hi: float | None = None,
) -> np.ndarray:
    """Load a 2D ink probability map from `.npy`, `.tif`/`.tiff`, or `.png`/`.jpg` into float32 `[0, 1]`.

    Args:
        path: Path to the 2D ink map file.
        black_on_white: Set True for ink visualizations rendered as dark ink on a light background
            (e.g. Reader V4 grayscale PNGs), so output `1.0` represents ink and `0.0` background.
        contrast_lo: Optional lower bound of a linear display stretch to invert back to `[0, 1]`.
        contrast_hi: Optional upper bound of a linear display stretch to invert back to `[0, 1]`.

    Returns:
        `(H, W)` float32 array in `[0.0, 1.0]` (non-finite pixels mapped safely to `0.0`).
    """
    p = Path(path)
    if (contrast_lo is None) != (contrast_hi is None):
        raise ValueError("Provide both contrast_lo and contrast_hi together, or omit both.")
    if contrast_lo is not None and contrast_hi is not None:
        lo_f, hi_f = float(contrast_lo), float(contrast_hi)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f) and 0.0 <= lo_f < hi_f <= 1.0):
            raise ValueError(f"Expected 0 <= contrast_lo < contrast_hi <= 1, got ({lo_f}, {hi_f})")

    arr, orig_dtype = _read_raw_2d_image(p)
    prob = arr.astype(np.float32, copy=False)
    finite = np.isfinite(prob)

    if orig_dtype.kind == "u" and orig_dtype.itemsize == 1:
        prob = prob / 255.0
    elif orig_dtype.kind == "u" and orig_dtype.itemsize == 2:
        prob = prob / 65535.0
    elif orig_dtype != np.bool_:
        if finite.any():
            hi_val = float(prob[finite].max())
            p995 = float(np.percentile(prob[finite], 99.5))
            if p995 > 1.5:
                prob = prob / (255.0 if hi_val <= 260.0 else 65535.0)

    prob = np.clip(np.where(finite, prob, 0.0), 0.0, 1.0)
    if black_on_white:
        prob = np.where(finite, 1.0 - prob, 0.0)
    if contrast_lo is not None and contrast_hi is not None:
        lo_f, hi_f = float(contrast_lo), float(contrast_hi)
        prob = np.where(finite, lo_f + prob * (hi_f - lo_f), 0.0)
    return np.clip(prob, 0.0, 1.0).astype(np.float32, copy=False)


def _load_binary_mask(path: str | Path) -> np.ndarray:
    """Load a 2D boolean valid mask from `.npy`/`.tif`/`.png`, supporting `{0, 1}`, label masks, and `{0, 255}`/`{0, 65535}`."""
    arr, orig_dtype = _read_raw_2d_image(Path(path))
    if orig_dtype == np.bool_:
        return arr.astype(bool, copy=True)
    f = arr.astype(np.float32, copy=False)
    finite = np.isfinite(f)
    if not finite.any():
        return np.zeros(f.shape, dtype=bool)
    hi_val = float(f[finite].max())
    if hi_val <= 1.0:
        return finite & (f > 0.5 if np.issubdtype(orig_dtype, np.floating) else f > 0.0)
    if orig_dtype.kind == "u" and orig_dtype.itemsize == 1:
        return finite & (f > 127.5 if hi_val >= 128.0 else f > 0.0)
    if orig_dtype.kind == "u" and orig_dtype.itemsize == 2:
        if hi_val >= 32768.0:
            return finite & (f > 32767.5)
        if hi_val >= 128.0:
            return finite & (f > 127.5)
        return finite & (f > 0.0)
    if np.issubdtype(orig_dtype, np.integer):
        return finite & (f > 0.0)
    return finite & (f > 0.5 * hi_val)


def render_ink_diff_rgb(
    before_prob: np.ndarray,
    after_prob: np.ndarray,
    *,
    config: InkDiffConfig | None = None,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render a signed Red/Green Ink Change Map `(H, W, 3)` uint8 RGB image.

    - Bright Green: ink probability increased (`after > before`, newly unveiled ink).
    - Bright Red: ink probability decreased (`after < before`, cleared false-positive noise).
    - Neutral dark gray (`bg_rgb`): unchanged pixels or pixels outside `valid_mask`.
    """
    cfg = config if config is not None else InkDiffConfig()
    b, a, valid, _ = _validate_2d_pair(before_prob, after_prob, valid_mask=valid_mask)
    diff = np.where(valid, a - b, 0.0)

    pos = np.clip(diff * float(cfg.diff_gain_scale), 0.0, 1.0)
    neg = np.clip(-diff * float(cfg.diff_gain_scale), 0.0, 1.0)
    strength = np.maximum(pos, neg)
    bg = float(cfg.bg_rgb) * (1.0 - strength)

    rgb = np.empty((*diff.shape, 3), dtype=np.float32)
    rgb[:, :, 0] = bg + 235.0 * neg
    rgb[:, :, 1] = bg + 240.0 * pos
    rgb[:, :, 2] = bg
    return np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)


def find_unveiled_ink_hotspots(
    before_prob: np.ndarray,
    after_prob: np.ndarray,
    *,
    config: InkDiffConfig | None = None,
    valid_mask: np.ndarray | None = None,
    dz_map: np.ndarray | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Detect and rank clustered regions where `after_prob` newly unveils ink over `before_prob`.

    Groups nearby positive ink-gain pixels within exact Euclidean gap `config.cluster_gap_um`
    (physical microns, `O(H * W)` independent of gap size) so adjacent strokes of a revealed
    letter or word merge into a single ranked hotspot, while scoring each hotspot for peak gain,
    physical unveiled mass, compactness, and low global muddiness.

    Args:
        before_prob: `(H, W)` float32 `[0, 1]` baseline ink probability map.
        after_prob: `(H, W)` float32 `[0, 1]` candidate ink probability map.
        config: Optional `InkDiffConfig` specifying physical pixel size and thresholds.
        valid_mask: Optional `(H, W)` boolean mask of valid surface pixels.
        dz_map: Optional `(H, W)` float32 normal-shift map (voxels) to compute geometric causality.
        top_k: Maximum number of top-ranked hotspots to return.

    Returns:
        JSON-serializable dict with `"summary"` metrics and ranked `"hotspots"` list.
    """
    if int(top_k) < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    cfg = config if config is not None else InkDiffConfig()
    b, a, valid, dz_arr = _validate_2d_pair(before_prob, after_prob, valid_mask=valid_mask, dz_map=dz_map)
    H, W = b.shape
    diff = np.where(valid, a - b, 0.0)

    valid_px = int(valid.sum())
    if valid_px > 0:
        abs_d = np.abs(diff[valid])
        pos_d = np.maximum(diff[valid], 0.0)
        mean_abs_diff = float(abs_d.mean())
        muddy_frac = float((abs_d >= float(cfg.muddy_thr)).mean())
        pos_gain_p995 = float(np.percentile(pos_d, 99.5))
    else:
        mean_abs_diff = 0.0
        muddy_frac = 0.0
        pos_gain_p995 = 0.0

    emergent = (
        valid
        & (diff >= float(cfg.gain_thr))
        & (a >= float(cfg.min_after_ink))
        & (b <= float(cfg.max_before_ink))
    )
    cleared_noise = valid & (diff <= -float(cfg.gain_thr)) & (b >= float(cfg.min_after_ink))
    unveiled_px = int(emergent.sum())
    cleared_noise_px = int(cleared_noise.sum())

    causality_ratio: float | None = None
    moved_mean_abs_diff: float | None = None
    still_mean_abs_diff: float | None = None
    if dz_arr is not None:
        dz_ok = valid & np.isfinite(dz_arr)
        abs_dz = np.abs(np.where(dz_ok, dz_arr, 0.0))
        moved = dz_ok & (abs_dz >= 4.0)
        still = dz_ok & (abs_dz < 1.0)
        if moved.any():
            moved_mean_abs_diff = float(np.abs(diff[moved]).mean())
        if still.any():
            still_mean_abs_diff = float(np.abs(diff[still]).mean())
        if moved_mean_abs_diff is not None and still_mean_abs_diff is not None:
            causality_ratio = float(moved_mean_abs_diff / max(still_mean_abs_diff, 1e-6))

    hotspots: list[dict[str, Any]] = []
    if unveiled_px > 0:
        half_gap_px = 0.5 * (float(cfg.cluster_gap_um) / cfg.px_um)
        if half_gap_px > 0.5:
            # Exact O(H * W) Euclidean dilation by half_gap_px merges any two strokes within cluster_gap_um
            clustered_u8 = (distance_transform_edt(~emergent) <= half_gap_px).astype(np.uint8)
        else:
            clustered_u8 = emergent.astype(np.uint8)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered_u8, connectivity=8)
        em_counts = np.bincount(labels[emergent], minlength=int(n_labels))
        px_um2 = cfg.px_um * cfg.px_um
        px_mm2 = cfg.px_area_mm2
        loc_bonus = 1.0 / (1.0 + 4.0 * muddy_frac)

        for cid in range(1, int(n_labels)):
            area_px = int(em_counts[cid])
            if area_px == 0:
                continue
            area_um2 = float(area_px) * px_um2
            if area_um2 < float(cfg.min_hotspot_um2):
                continue

            sx = int(stats[cid, cv2.CC_STAT_LEFT])
            sy = int(stats[cid, cv2.CC_STAT_TOP])
            sw = int(stats[cid, cv2.CC_STAT_WIDTH])
            sh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            sub_em = emergent[sy : sy + sh, sx : sx + sw] & (labels[sy : sy + sh, sx : sx + sw] == cid)
            ys, xs = np.nonzero(sub_em)
            if ys.size == 0:
                continue
            y0, y1 = sy + int(ys.min()), sy + int(ys.max())
            x0, x1 = sx + int(xs.min()), sx + int(xs.max())
            bw, bh = (x1 - x0 + 1), (y1 - y0 + 1)

            gains = diff[sy : sy + sh, sx : sx + sw][sub_em]
            peak_gain = float(gains.max())
            mean_gain = float(gains.mean())
            mass = float(gains.sum())
            mass_mm2 = float(mass * px_mm2)
            fill_ratio = float(area_px) / float(max(bw * bh, 1))
            conc_score = float(peak_gain * math.sqrt(mass_mm2) * (0.5 + 0.5 * fill_ratio) * loc_bonus)

            entry: dict[str, Any] = {
                "rank": 0,
                "bbox_xywh": [x0, y0, bw, bh],
                "area_px": area_px,
                "area_mm2": float(area_px) * px_mm2,
                "peak_gain": peak_gain,
                "mean_gain": mean_gain,
                "mass": mass,
                "mass_mm2": mass_mm2,
                "fill_ratio": fill_ratio,
                "concentration_score": conc_score,
            }
            if dz_arr is not None:
                dz_comp = dz_arr[sy : sy + sh, sx : sx + sw][sub_em]
                dz_fin = dz_comp[np.isfinite(dz_comp)]
                entry["mean_abs_dz"] = float(np.abs(dz_fin).mean()) if dz_fin.size > 0 else None
            hotspots.append(entry)

    hotspots.sort(
        key=lambda h: (h["concentration_score"], h["peak_gain"], h["area_px"]),
        reverse=True,
    )
    n_total = len(hotspots)
    top_hotspots = hotspots[: int(top_k)]
    for idx, h in enumerate(top_hotspots, 1):
        h["rank"] = idx

    summary: dict[str, Any] = {
        "shape_hw": [H, W],
        "valid_px": valid_px,
        "px_um": cfg.px_um,
        "unveiled_px": unveiled_px,
        "unveiled_mm2": float(unveiled_px) * cfg.px_area_mm2,
        "cleared_noise_px": cleared_noise_px,
        "mean_abs_diff": mean_abs_diff,
        "muddy_frac": muddy_frac,
        "pos_gain_p995": pos_gain_p995,
        "n_hotspots_total": n_total,
        "top_score": float(top_hotspots[0]["concentration_score"]) if top_hotspots else 0.0,
        "causality_ratio": causality_ratio,
        "moved_mean_abs_diff": moved_mean_abs_diff,
        "still_mean_abs_diff": still_mean_abs_diff,
    }
    return {"summary": summary, "hotspots": top_hotspots}


def _to_uint8_rgb_copy(img: np.ndarray) -> np.ndarray:
    """Convert `(H, W)` or `(H, W, 3)` uint8/uint16/int/float array into a C-contiguous `(H, W, 3)` uint8 copy."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        is_gray = True
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_gray = False
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 3) image, got shape {arr.shape}")

    if arr.dtype == np.uint8:
        u8 = np.ascontiguousarray(arr, dtype=np.uint8).copy()
    elif arr.dtype == np.uint16:
        u8 = np.ascontiguousarray(np.clip(np.rint(arr.astype(np.float32) * (255.0 / 65535.0)), 0.0, 255.0), dtype=np.uint8)
    else:
        f = arr.astype(np.float32, copy=False)
        fin = np.isfinite(f)
        scale = 255.0 if (fin.any() and float(f[fin].max()) <= 1.5) else 1.0
        clean = np.where(fin, f * scale, 0.0)
        u8 = np.ascontiguousarray(np.clip(np.rint(clean), 0.0, 255.0), dtype=np.uint8)

    if is_gray:
        return np.ascontiguousarray(np.repeat(u8[:, :, None], 3, axis=2), dtype=np.uint8)
    return u8


def annotate_hotspots_rgb(
    img_rgb: np.ndarray,
    hotspots: list[dict[str, Any]],
    *,
    color: tuple[int, int, int] = (255, 59, 48),
    thickness: int = 2,
    pad_px: int = 4,
    show_labels: bool = True,
) -> np.ndarray:
    """Draw ranked bounding boxes (and optional `#rank +peak` tags) onto a copy of an RGB image."""
    canvas = _to_uint8_rgb_copy(img_rgb)
    H, W = canvas.shape[:2]
    if H == 0 or W == 0 or not hotspots:
        return canvas

    pad = max(0, int(pad_px))
    thick = max(1, int(thickness))
    col_rgb = (int(color[0]), int(color[1]), int(color[2]))

    for h in hotspots:
        x, y, w, bh = [int(v) for v in h["bbox_xywh"]]
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(W - 1, x + w - 1 + pad)
        y1 = min(H - 1, y + bh - 1 + pad)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), col_rgb, thick)
        if show_labels:
            rank = int(h.get("rank", 0))
            pk = float(h.get("peak_gain", 0.0))
            tag = f"#{rank} +{pk:.2f}" if rank > 0 else f"+{pk:.2f}"
            ty = max(14, y0 - 4)
            cv2.putText(canvas, tag, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, tag, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col_rgb, 1, cv2.LINE_AA)
    return canvas


def _run_self_test() -> int:
    H, W = 256, 256
    before = np.full((H, W), 0.12, dtype=np.float32)
    after = before.copy()

    # Synthesize a crisp newly unveiled Greek 'T' stroke cluster (~36 x 40 px)
    after[80:90, 96:140] = 0.86
    after[90:124, 113:123] = 0.84
    # Synthesize a cleared false-positive blotch (should turn RED, NOT register as unveiled hotspot)
    before[180:204, 170:194] = 0.82
    after[180:204, 170:194] = 0.14

    dz = np.zeros((H, W), dtype=np.float32)
    dz[70:134, 86:150] = 6.0
    dz[170:214, 160:204] = 5.0

    cfg = InkDiffConfig(voxel_um=9.362, vx_per_px=1.0)
    diff_rgb = render_ink_diff_rgb(before, after, config=cfg)
    assert diff_rgb.shape == (H, W, 3) and diff_rgb.dtype == np.uint8
    assert int(diff_rgb[85, 118, 1]) > 200 and int(diff_rgb[85, 118, 0]) < 20
    assert int(diff_rgb[190, 180, 0]) > 200 and int(diff_rgb[190, 180, 1]) < 20

    res = find_unveiled_ink_hotspots(before, after, config=cfg, dz_map=dz, top_k=5)
    assert len(res["hotspots"]) == 1, f"Expected 1 unveiled hotspot, got {len(res['hotspots'])}"
    top = res["hotspots"][0]
    assert top["peak_gain"] > 0.70 and top["concentration_score"] > 0.0
    assert res["summary"]["cleared_noise_px"] > 400
    assert res["summary"]["causality_ratio"] is not None and res["summary"]["causality_ratio"] > 10.0

    ann = annotate_hotspots_rgb(diff_rgb, res["hotspots"])
    assert ann.shape == (H, W, 3) and ann.dtype == np.uint8
    print(
        f"[ink_diff --self-test PASS] 1 unveiled hotspot (score={top['concentration_score']:.3f}, "
        f"peak=+{top['peak_gain']:.2f}, causality={res['summary']['causality_ratio']:.1f}x)"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="vesuvius-ink-diff",
        description="Render a signed Red/Green Ink Change Map and rank localized unveiled-ink hotspots.",
    )
    ap.add_argument("before", nargs="?", type=Path, help="Baseline ('before') 2D ink probability map (.npy/.tif/.png)")
    ap.add_argument("after", nargs="?", type=Path, help="Candidate ('after') 2D ink probability map (.npy/.tif/.png)")
    ap.add_argument("--mask", type=Path, default=None, help="Optional 2D valid surface mask (.npy/.tif/.png; supports {0,1} or {0,255})")
    ap.add_argument("--dz-map", type=Path, default=None, help="Optional 2D normal-shift map in voxels (.npy/.tif) for causality ratio")
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory to write ink_diff.png, ink_diff_hotspots.png, and ink_diff_report.json")
    ap.add_argument("--top-k", type=int, default=5, help="Maximum number of ranked hotspots to output (default: 5)")
    ap.add_argument("--voxel-um", type=float, default=9.362, help="CT voxel spacing in microns (default: 9.362)")
    ap.add_argument("--vx-per-px", type=float, default=1.0, help="Surface grid step in voxels per pixel (default: 1.0)")
    ap.add_argument("--gain-thr", type=float, default=0.18, help="Minimum positive ink gain to count as unveiled (default: 0.18)")
    ap.add_argument("--min-after", type=float, default=0.45, help="Minimum 'after' ink probability (default: 0.45)")
    ap.add_argument("--max-before", type=float, default=0.55, help="Maximum 'before' ink probability for newly unveiled ink (default: 0.55)")
    ap.add_argument("--cluster-gap-um", type=float, default=200.0, help="Exact Euclidean stroke-clustering gap in microns (default: 200.0)")
    ap.add_argument("--min-hotspot-um2", type=float, default=15000.0, help="Minimum unveiled ink area in um^2 (default: 15000.0)")
    ap.add_argument("--diff-gain-scale", type=float, default=3.0, help="Visual gain multiplier for Red/Green diff PNG (default: 3.0)")
    ap.add_argument("--black-on-white", action="store_true", help="Invert dark-ink-on-light-background renders (e.g. Reader V4 PNGs)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in pure-CPU verification self-test and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if args.before is None or args.after is None:
        raise SystemExit("error: provide both `before` and `after` ink map paths (or pass --self-test).")

    cfg = InkDiffConfig(
        voxel_um=args.voxel_um,
        vx_per_px=args.vx_per_px,
        gain_thr=args.gain_thr,
        min_after_ink=args.min_after,
        max_before_ink=args.max_before,
        cluster_gap_um=args.cluster_gap_um,
        min_hotspot_um2=args.min_hotspot_um2,
        diff_gain_scale=args.diff_gain_scale,
    )
    before = load_ink_map(args.before, black_on_white=args.black_on_white)
    after = load_ink_map(args.after, black_on_white=args.black_on_white)

    valid_mask: np.ndarray | None = _load_binary_mask(args.mask) if args.mask is not None else None

    dz_map: np.ndarray | None = None
    if args.dz_map is not None:
        dz_p = Path(args.dz_map)
        if not dz_p.is_file():
            raise FileNotFoundError(f"dz-map file not found: {dz_p}")
        dz_map = (np.load(str(dz_p), allow_pickle=False) if dz_p.suffix.lower() == ".npy" else tifffile.imread(str(dz_p))).astype(np.float32)

    diff_rgb = render_ink_diff_rgb(before, after, config=cfg, valid_mask=valid_mask)
    report = find_unveiled_ink_hotspots(before, after, config=cfg, valid_mask=valid_mask, dz_map=dz_map, top_k=args.top_k)

    s = report["summary"]
    print(
        f"[vesuvius-ink-diff] shape={s['shape_hw']} | unveiled={s['unveiled_px']} px ({s['unveiled_mm2']:.3f} mm^2) | "
        f"cleared_noise={s['cleared_noise_px']} px | muddy_frac={s['muddy_frac']:.3f} | p995_gain=+{s['pos_gain_p995']:.3f}"
    )
    if s["causality_ratio"] is not None:
        print(
            f"  causality_ratio={s['causality_ratio']:.2f}x "
            f"(moved |dz|>=4: {s['moved_mean_abs_diff']:.4f} vs still |dz|<1: {s['still_mean_abs_diff']:.4f})"
        )
    for h in report["hotspots"]:
        x, y, w, bh = h["bbox_xywh"]
        dz_str = f" | mean|dz|={h['mean_abs_dz']:.1f}vx" if h.get("mean_abs_dz") is not None else ""
        print(
            f"  #{h['rank']}: score={h['concentration_score']:.3f} | peak=+{h['peak_gain']:.2f} | "
            f"area={h['area_mm2']:.3f} mm^2 ({h['area_px']} px) | bbox=({x},{y},{w},{bh}){dz_str}"
        )

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ink_diff_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if diff_rgb.shape[0] > 0 and diff_rgb.shape[1] > 0:
            diff_path = out_dir / "ink_diff.png"
            ann_path = out_dir / "ink_diff_hotspots.png"
            if not cv2.imwrite(str(diff_path), cv2.cvtColor(diff_rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Failed to write {diff_path}")
            ann = annotate_hotspots_rgb(diff_rgb, report["hotspots"])
            if not cv2.imwrite(str(ann_path), cv2.cvtColor(ann, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Failed to write {ann_path}")
            print(f"  wrote {diff_path}, {ann_path}, {out_dir / 'ink_diff_report.json'}")
        else:
            print(f"  wrote {out_dir / 'ink_diff_report.json'} (skipped PNG export for empty image)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
