"""Vesuvius Surface Kit: 3D Layer Separator, Zero-Warp .tifxyz Sheet Unroller, Air-Gap Repair, & Ink Diff (MIT).

Uses PEP 562 lazy attribute loading so `python -m vesuvius_surface_toolkit.<submodule>` executes cleanly
with zero eager-import overhead and zero `runpy` RuntimeWarnings.
"""
from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ATLAS_AFF18_EXTRA_REP_SPECS": (".layer_separator_3d", "ATLAS_AFF18_EXTRA_REP_SPECS"),
    "CLEAN_AFF18_OPEN_FILENAME": (".models.clean_aff18_open", "CLEAN_AFF18_OPEN_FILENAME"),
    "CLEAN_AFF18_OPEN_HF_REPO": (".models.clean_aff18_open", "CLEAN_AFF18_OPEN_HF_REPO"),
    "CleanAff18OpenNet": (".models.clean_aff18_open", "CleanAff18OpenNet"),
    "CorridorConfig": (".config", "CorridorConfig"),
    "FastScrollZarr": (".auto_enhance", "FastScrollZarr"),
    "InkDiffConfig": (".config", "InkDiffConfig"),
    "LayerSeparatorConfig": (".config", "LayerSeparatorConfig"),
    "ScanGeometry": (".config", "ScanGeometry"),
    "UnrollConfig": (".config", "UnrollConfig"),
    "annotate_hotspots_rgb": (".ink_diff", "annotate_hotspots_rgb"),
    "check_pr2686_scale_guard": (".auto_enhance", "check_pr2686_scale_guard"),
    "compute_foreground_ari_voi": (".eval_cubes", "compute_foreground_ari_voi"),
    "compute_non_valley_corridor": (".auto_enhance", "compute_non_valley_corridor"),
    "compute_valley_crossing_pct": (".auto_enhance", "compute_valley_crossing_pct"),
    "detect_fiber_tilt_deg": (".auto_enhance", "detect_fiber_tilt_deg"),
    "ensure_uint8_ct_scale": (".auto_enhance", "ensure_uint8_ct_scale"),
    "export_labels_to_tifxyz": (".sheet_unroller", "export_labels_to_tifxyz"),
    "extract_slice_centerline": (".sheet_unroller", "extract_slice_centerline"),
    "find_unveiled_ink_hotspots": (".ink_diff", "find_unveiled_ink_hotspots"),
    "g3_hv_corridor_refine": (".auto_enhance", "g3_hv_corridor_refine"),
    "load_atlas_aff18": (".models.atlas_plus", "load_atlas_aff18"),
    "load_clean_aff18_open": (".models.clean_aff18_open", "load_clean_aff18_open"),
    "load_ink_map": (".ink_diff", "load_ink_map"),
    "load_layer_separator_3d": (".layer_separator_3d", "load_layer_separator_3d"),
    "normalize_ct_for_clean_aff18": (".models.clean_aff18_open", "normalize_ct_for_clean_aff18"),
    "predict_crop": (".models.clean_aff18_open", "predict_crop"),
    "predict_cube": (".models.atlas_plus", "predict_cube"),
    "predict_volume": (".models.clean_aff18_open", "predict_volume"),
    "predict_volume_tiled": (".models.atlas_plus", "predict_volume_tiled"),
    "render_ink_diff_rgb": (".ink_diff", "render_ink_diff_rgb"),
    "render_layer_overlay_rgb": (".layer_separator_3d", "render_layer_overlay_rgb"),
    "resolve_clean_aff18_checkpoint": (".models.clean_aff18_open", "resolve_clean_aff18_checkpoint"),
    "resolve_layer_separator_lib": (".layer_separator_3d", "resolve_layer_separator_lib"),
    "save_preview_png": (".models.clean_aff18_open", "save_preview_png"),
    "separate_layers_3d": (".layer_separator_3d", "separate_layers_3d"),
    "smooth_dz_slope_limited": (".auto_enhance", "smooth_dz_slope_limited"),
    "solve_gasp_average_linkage": (".layer_separator_3d", "solve_gasp_average_linkage"),
    "unroll_sheet_isometric": (".sheet_unroller", "unroll_sheet_isometric"),
    "write_tifxyz": (".sheet_unroller", "write_tifxyz"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
