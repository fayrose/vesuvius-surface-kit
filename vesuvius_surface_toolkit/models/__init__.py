"""Standalone MIT model definitions for vesuvius-surface-kit (PEP 562 lazy exports)."""
from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AFF_OFFSETS": (".atlas_plus", "AFF_OFFSETS"),
    "AtlasMiniHPlus": (".atlas_plus", "AtlasMiniHPlus"),
    "CLEAN_AFF18_OPEN_FILENAME": (".clean_aff18_open", "CLEAN_AFF18_OPEN_FILENAME"),
    "CLEAN_AFF18_OPEN_HF_REPO": (".clean_aff18_open", "CLEAN_AFF18_OPEN_HF_REPO"),
    "CleanAff18OpenNet": (".clean_aff18_open", "CleanAff18OpenNet"),
    "compute_affinity_loss": (".atlas_plus", "compute_affinity_loss"),
    "export_clean_aff18_safetensors": (".clean_aff18_open", "export_clean_aff18_safetensors"),
    "load_atlas_aff18": (".atlas_plus", "load_atlas_aff18"),
    "load_clean_aff18_open": (".clean_aff18_open", "load_clean_aff18_open"),
    "normalize_ct_for_clean_aff18": (".clean_aff18_open", "normalize_ct_for_clean_aff18"),
    "predict_crop": (".clean_aff18_open", "predict_crop"),
    "predict_cube": (".atlas_plus", "predict_cube"),
    "predict_volume": (".clean_aff18_open", "predict_volume"),
    "resolve_clean_aff18_checkpoint": (".clean_aff18_open", "resolve_clean_aff18_checkpoint"),
    "save_preview_png": (".clean_aff18_open", "save_preview_png"),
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
