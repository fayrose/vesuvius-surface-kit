"""Reproducible 3D Cube Instance-Segmentation Evaluator (CREMI Foreground ARI, VOI_tot, VOI_merge, VOI_split).

Evaluates any directory of ground-truth `.npz` multi-sheet cubes (with keys `ct` and `nid`, or precomputed
`band`/`aff18`/`nid`), comparing:
  - 3D Connected Components baseline on sheet band probability (`scipy.ndimage.label`)
  - Full-3D 15-edge Mutex Watershed (`layer_separator_3d`)

Supports `--val-split 60` to reproduce the exact locked validation / held-out test / Dense-40 protocol.
License: MIT.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label as cc_label

from .config import LayerSeparatorConfig


def compute_foreground_ari_voi(gt_nid: np.ndarray, pred_labels: np.ndarray) -> dict[str, float]:
    """Compute CREMI-style foreground Adjusted Rand Index (ARI) and Variation of Information (VOI).

    Evaluated strictly on CREMI foreground voxels `(gt_nid >= 0) & (pred_labels > 0)`.
    Returns dict with:
      - `ari`: Adjusted Rand Index in `[-1, 1]` (higher is better; `1.0` = exact match)
      - `voi_split`: `H(Pred | GT)` in nats (`np.log`; multiply by `1.4427` for `log2` bits)
      - `voi_merge`: `H(GT | Pred)` in nats (under-segmentation / glued-sheet merge error; lower is better)
      - `voi_tot`: `voi_split + voi_merge` in nats (total topological error; lower is better)
    """
    gt = np.asarray(gt_nid)
    pr = np.asarray(pred_labels)
    if gt.shape != pr.shape:
        raise ValueError(f"gt shape {gt.shape} must match pred shape {pr.shape}")

    fg = (gt >= 0) & (pr > 0)
    n = int(fg.sum())
    if n < 2:
        return {"ari": 0.0, "voi_split": 0.0, "voi_merge": 0.0, "voi_tot": 0.0}

    g = gt[fg].astype(np.int64, copy=False)
    p = pr[fg].astype(np.int64, copy=False)

    # Map arbitrary IDs to dense [0..G-1] and [0..P-1]
    _, g_inv, g_cnt = np.unique(g, return_inverse=True, return_counts=True)
    _, p_inv, p_cnt = np.unique(p, return_inverse=True, return_counts=True)
    n_p = int(p_cnt.size)

    # Sparse contingency table via packed 1D keys (fast even for 128^3 cubes with thousands of labels)
    pairs = g_inv.astype(np.int64) * n_p + p_inv.astype(np.int64)
    uniq_pairs, nij = np.unique(pairs, return_counts=True)
    gi = uniq_pairs // n_p
    pi = uniq_pairs % n_p

    nf = float(n)
    p_ij = nij.astype(np.float64) / nf
    p_g = g_cnt[gi].astype(np.float64) / nf
    p_p = p_cnt[pi].astype(np.float64) / nf

    # H(Pred | GT) = -sum p_ij log(p_ij / p_g); H(GT | Pred) = -sum p_ij log(p_ij / p_p)
    voi_split = float(-np.sum(p_ij * np.log(np.maximum(p_ij / p_g, 1e-15))))
    voi_merge = float(-np.sum(p_ij * np.log(np.maximum(p_ij / p_p, 1e-15))))
    voi_split = max(0.0, voi_split)
    voi_merge = max(0.0, voi_merge)
    voi_tot = voi_split + voi_merge

    # Exact Adjusted Rand Index from contingency counts
    sum_comb_c = float(np.sum(nij.astype(np.float64) * (nij.astype(np.float64) - 1.0) * 0.5))
    sum_comb_g = float(np.sum(g_cnt.astype(np.float64) * (g_cnt.astype(np.float64) - 1.0) * 0.5))
    sum_comb_p = float(np.sum(p_cnt.astype(np.float64) * (p_cnt.astype(np.float64) - 1.0) * 0.5))
    total_pairs = nf * (nf - 1.0) * 0.5
    expected = (sum_comb_g * sum_comb_p) / max(total_pairs, 1.0)
    max_idx = 0.5 * (sum_comb_g + sum_comb_p)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        ari = 1.0 if abs(sum_comb_c - expected) < 1e-12 else 0.0
    else:
        ari = float((sum_comb_c - expected) / denom)
    return {
        "ari": round(ari, 6),
        "voi_split": round(voi_split, 6),
        "voi_merge": round(voi_merge, 6),
        "voi_tot": round(voi_tot, 6),
    }


def segment_band_cc_3d(band_prob: np.ndarray, *, band_thr: float = 0.5, min_voxels: int = 45) -> np.ndarray:
    """Standard 26-connected 3D connected-components baseline on predicted sheet band probability."""
    mask = np.asarray(band_prob) >= float(band_thr)
    lbl, n = cc_label(mask, structure=np.ones((3, 3, 3), dtype=np.int32))
    if n == 0 or min_voxels <= 1:
        return lbl.astype(np.int32)
    cnts = np.bincount(lbl.ravel())
    keep = cnts >= int(min_voxels)
    keep[0] = False
    out = np.where(keep[lbl], lbl, 0)
    return out.astype(np.int32)


def _aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {"n": 0, "ari": 0.0, "voi_tot": 0.0, "voi_merge": 0.0, "voi_split": 0.0}
    return {
        "n": len(rows),
        "ari": round(float(np.mean([r["ari"] for r in rows])), 4),
        "voi_tot": round(float(np.mean([r["voi_tot"] for r in rows])), 4),
        "voi_merge": round(float(np.mean([r["voi_merge"] for r in rows])), 4),
        "voi_split": round(float(np.mean([r["voi_split"] for r in rows])), 4),
    }


def _run_self_test() -> int:
    """Verify exact ARI/VOI mathematical identities (perfect, pure merge, pure split) and 3D CC baseline."""
    gt = np.full((12, 12, 12), -1, dtype=np.int32)
    gt[:, 2:5, :] = 0
    gt[:, 7:10, :] = 1

    # 1. Exact match -> ARI=1, VOI=0
    m_exact = compute_foreground_ari_voi(gt, np.where(gt >= 0, gt + 1, 0))
    assert m_exact["ari"] == 1.0 and m_exact["voi_tot"] == 0.0

    # 2. Pure merge (both sheets glued into label 1) -> VOI_merge = ln(2), VOI_split = 0
    m_merge = compute_foreground_ari_voi(gt, np.where(gt >= 0, 1, 0))
    assert m_merge["voi_split"] == 0.0 and abs(m_merge["voi_merge"] - math.log(2.0)) < 1e-4

    # 3. Pure split (sheet 0 split into two equal halves) -> VOI_merge = 0, VOI_split > 0
    pr_split = np.where(gt >= 0, gt + 1, 0)
    pr_split[:, 2:5, 6:] = 3
    m_split = compute_foreground_ari_voi(gt, pr_split)
    assert m_split["voi_merge"] == 0.0 and m_split["voi_split"] > 0.3

    # 4. 3D CC baseline separates two non-touching sheets cleanly
    band = (gt >= 0).astype(np.float32)
    cc = segment_band_cc_3d(band, band_thr=0.5, min_voxels=10)
    m_cc = compute_foreground_ari_voi(gt, cc)
    assert m_cc["ari"] == 1.0 and m_cc["voi_tot"] == 0.0

    print("[vesuvius-eval-cubes --self-test] PASS (ARI/VOI exact identities + 3D CC baseline OK)")
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate 3D sheet separation (ARI, VOI_tot, VOI_merge, VOI_split) on multi-sheet .npz cubes."
    )
    ap.add_argument("--cubes-dir", type=Path, default=None, help="Directory of .npz cubes containing `nid` and `ct` (or `band`+`aff18`)")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Path to Atlas-Aff18 .safetensors/.pt checkpoint (required for raw CT cubes)")
    ap.add_argument("--atlas-dir", type=Path, default=None, help="Path to Qualzz/atlas-mini-h GitHub checkout (or ATLAS_MINI_H_DIR)")
    ap.add_argument("--lib", type=Path, default=None, help="Optional path to compiled liblayer_separator_3d.{so,dylib,dll}")
    ap.add_argument("--val-split", type=int, default=0, help="Skip the first N multi-sheet cubes (e.g. 60) as validation split")
    ap.add_argument("--band-thr", type=int, default=90, help="Mutex Watershed band threshold [0..255] (default 90)")
    ap.add_argument("--rep-boost", type=int, default=-2, help="Mutex Watershed repulsive boost (default -2)")
    ap.add_argument("--xy6-only", action="store_true", help="Disable 9 extra 3D Z/long-range repulsive edges (ablation mode)")
    ap.add_argument("--device", type=str, default=None, help="Torch device (default cuda if available else cpu)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON report")
    ap.add_argument("--self-test", action="store_true", help="Run fast pure-CPU metric self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        raise SystemExit(_run_self_test())
    if args.cubes_dir is None:
        ap.error("--cubes-dir is required unless --self-test is set.")

    from .layer_separator_3d import load_layer_separator_3d, resolve_layer_separator_lib, separate_layers_3d

    lib = load_layer_separator_3d(resolve_layer_separator_lib(args.lib))
    cfg = LayerSeparatorConfig(
        band_thr=args.band_thr,
        rep_boost=args.rep_boost,
        use_full_3d_long_range=not bool(args.xy6_only),
    )

    cubes_dir = args.cubes_dir.expanduser().resolve()
    all_npz = sorted(cubes_dir.glob("*.npz"))
    multi_sheet: list[tuple[Path, int]] = []
    for p in all_npz:
        with np.load(p) as d:
            if "nid" not in d:
                continue
            gt = d["nid"]
            n_sheets = int(len(np.unique(gt[gt >= 0])))
            if n_sheets >= 2:
                multi_sheet.append((p, n_sheets))

    eval_list = multi_sheet[int(args.val_split) :]
    if not eval_list:
        raise ValueError(f"No multi-sheet cubes found in {cubes_dir} after val_split={args.val_split}")

    model = None
    if args.checkpoint is not None:
        from .models.atlas_plus import load_atlas_aff18, predict_cube

        model = load_atlas_aff18(args.checkpoint, atlas_dir=args.atlas_dir, device=args.device)

    cc_rows: list[dict[str, float]] = []
    mws_rows: list[dict[str, float]] = []
    sheet_counts: list[int] = []
    t_solve = 0.0

    for p, n_sh in eval_list:
        with np.load(p) as d:
            gt = d["nid"].astype(np.int32)
            if "band" in d and ("aff18" in d or "aff" in d):
                band = np.array(d["band"])
                aff = np.array(d["aff18"] if "aff18" in d else d["aff"])
            else:
                if model is None:
                    raise ValueError(f"Cube {p.name} has no precomputed band/aff18; pass --checkpoint to run model inference.")
                band, _, aff, _ = predict_cube(model, np.array(d["ct"]), device=args.device)
                assert aff is not None

        cc_pred = segment_band_cc_3d(band, band_thr=0.5, min_voxels=cfg.min_voxels)
        t0 = time.perf_counter()
        mws_pred, _ = separate_layers_3d(lib, band, aff, config=cfg)
        t_solve += time.perf_counter() - t0

        cc_rows.append(compute_foreground_ari_voi(gt, cc_pred))
        mws_rows.append(compute_foreground_ari_voi(gt, mws_pred))
        sheet_counts.append(n_sh)

    # Dense-40 subset (40 cubes with the most sheets)
    dense_idx = np.argsort(-np.array(sheet_counts))[: min(40, len(sheet_counts))]
    report: dict[str, Any] = {
        "n_cubes": len(eval_list),
        "val_split_skipped": int(args.val_split),
        "mean_cpu_solve_s": round(t_solve / max(len(eval_list), 1), 4),
        "cc_3d_baseline": _aggregate(cc_rows),
        "mutex_watershed": _aggregate(mws_rows),
        "dense_40_cc_3d": _aggregate([cc_rows[i] for i in dense_idx]),
        "dense_40_mutex": _aggregate([mws_rows[i] for i in dense_idx]),
    }
    print(json.dumps(report, indent=2))
    if args.out_json is not None:
        args.out_json.expanduser().resolve().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
