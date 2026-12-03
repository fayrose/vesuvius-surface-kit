"""Typed physical-unit & scroll-regime configuration dataclasses for vesuvius-surface-kit (MIT).

All spatial scales are expressed in physical microns (um) via ScanGeometry rather than hardcoded
pixel constants, so every module generalizes cleanly across 4 um, 8 um, 9.36 um, and 20 um scans.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers


def _check_pos_finite(name: str, val: float) -> float:
    f = float(val)
    if not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {val}")
    return f


@dataclass(frozen=True)
class ScanGeometry:
    """Physical voxel spacing for a Vesuvius CT volume (microns per voxel)."""

    voxel_um: float = 9.362

    def __post_init__(self) -> None:
        _check_pos_finite("voxel_um", self.voxel_um)

    def um_to_vx(self, um: float) -> float:
        return float(um) / self.voxel_um

    def vx_to_um(self, vx: float) -> float:
        return float(vx) * self.voxel_um


@dataclass(frozen=True)
class CorridorConfig:
    """Scroll-regime configuration for fix_airgaps (Same-Sheet Non-Valley Corridor & Pocket Snap)."""

    max_off: int = 8
    valley_thr: float = 0.20
    corridor_half_width_vx: float = 1.5
    rel_rebound_ratio: float = 0.08
    voxel_um: float = 9.362
    max_slope: float = 0.10

    def __post_init__(self) -> None:
        if int(self.max_off) < 1:
            raise ValueError(f"max_off must be >= 1, got {self.max_off}")
        if not (math.isfinite(self.valley_thr) and 0.0 < float(self.valley_thr) < 1.0):
            raise ValueError(f"valley_thr must be finite in (0, 1), got {self.valley_thr}")
        if not (math.isfinite(self.corridor_half_width_vx) and float(self.corridor_half_width_vx) >= 0.0):
            raise ValueError(f"corridor_half_width_vx must be finite >= 0, got {self.corridor_half_width_vx}")
        if not (math.isfinite(self.rel_rebound_ratio) and float(self.rel_rebound_ratio) >= 0.0):
            raise ValueError(f"rel_rebound_ratio must be finite >= 0, got {self.rel_rebound_ratio}")
        _check_pos_finite("voxel_um", self.voxel_um)
        if not (math.isfinite(self.max_slope) and float(self.max_slope) >= 0.0):
            raise ValueError(f"max_slope must be finite >= 0, got {self.max_slope}")


@dataclass(frozen=True)
class LayerSeparatorConfig:
    """Scroll-regime configuration for `layer_separator_3d` (C++17 Full-3D Mutex Watershed)."""

    band_thr: int = 90
    attr_thr: int = 118
    rep_thr: int = 132
    rep_boost: int = -2
    min_voxels: int = 45
    use_full_3d_long_range: bool = True
    off_div_thr: float = 0.0

    def __post_init__(self) -> None:
        for nm, v in (("band_thr", self.band_thr), ("attr_thr", self.attr_thr), ("rep_thr", self.rep_thr)):
            if not (0 <= int(v) <= 255):
                raise ValueError(f"{nm} must be in [0, 255], got {v}")
        if not (-255 <= int(self.rep_boost) <= 255):
            raise ValueError(f"rep_boost must be in [-255, 255], got {self.rep_boost}")
        if int(self.min_voxels) < 1:
            raise ValueError(f"min_voxels must be >= 1, got {self.min_voxels}")
        if not isinstance(self.use_full_3d_long_range, bool):
            raise ValueError(f"use_full_3d_long_range must be bool, got {self.use_full_3d_long_range!r}")
        if not (math.isfinite(self.off_div_thr) and float(self.off_div_thr) >= 0.0):
            raise ValueError(f"off_div_thr must be finite >= 0, got {self.off_div_thr}")


@dataclass(frozen=True)
class InkDiffConfig:
    """Physical-unit configuration for before/after ink change visualization & unveiled-ink hotspot detection."""

    voxel_um: float = 9.362
    vx_per_px: float = 1.0
    gain_thr: float = 0.18
    min_after_ink: float = 0.45
    max_before_ink: float = 0.55
    cluster_gap_um: float = 200.0
    min_hotspot_um2: float = 15000.0
    diff_gain_scale: float = 3.0
    muddy_thr: float = 0.12
    bg_rgb: int = 24

    def __post_init__(self) -> None:
        _check_pos_finite("voxel_um", self.voxel_um)
        _check_pos_finite("vx_per_px", self.vx_per_px)
        if not (math.isfinite(self.gain_thr) and 0.0 < float(self.gain_thr) < 1.0):
            raise ValueError(f"gain_thr must be finite in (0, 1), got {self.gain_thr}")
        if not (math.isfinite(self.min_after_ink) and 0.0 < float(self.min_after_ink) <= 1.0):
            raise ValueError(f"min_after_ink must be finite in (0, 1], got {self.min_after_ink}")
        if not (math.isfinite(self.max_before_ink) and 0.0 < float(self.max_before_ink) <= 1.0):
            raise ValueError(f"max_before_ink must be finite in (0, 1], got {self.max_before_ink}")
        if not (math.isfinite(self.cluster_gap_um) and float(self.cluster_gap_um) >= 0.0):
            raise ValueError(f"cluster_gap_um must be finite >= 0, got {self.cluster_gap_um}")
        if not (math.isfinite(self.min_hotspot_um2) and float(self.min_hotspot_um2) >= 0.0):
            raise ValueError(f"min_hotspot_um2 must be finite >= 0, got {self.min_hotspot_um2}")
        _check_pos_finite("diff_gain_scale", self.diff_gain_scale)
        if not (math.isfinite(self.muddy_thr) and 0.0 < float(self.muddy_thr) < 1.0):
            raise ValueError(f"muddy_thr must be finite in (0, 1), got {self.muddy_thr}")
        if not (0 <= int(self.bg_rgb) <= 255):
            raise ValueError(f"bg_rgb must be in [0, 255], got {self.bg_rgb}")

    @property
    def px_um(self) -> float:
        """Physical pixel spacing in microns (`voxel_um * vx_per_px`)."""
        return float(self.voxel_um) * float(self.vx_per_px)

    @property
    def px_area_mm2(self) -> float:
        """Physical area of one surface pixel in square millimeters."""
        mm = self.px_um / 1000.0
        return mm * mm


@dataclass(frozen=True)
class UnrollConfig:
    """Configuration for local arc-length cylindrical 3D sheet unrolling and standard `.tifxyz` export."""

    voxel_um: float = 9.362
    dz_step: int = 1
    grid_step: int = 4
    min_slices: int = 8
    min_arc_um: float = 150.0
    max_gap_um: float = 220.0
    close_z_slices: int = 2
    top_k: int = 10
    origin_zyx: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scroll_center_xy: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _check_pos_finite("voxel_um", self.voxel_um)
        if int(self.dz_step) < 1:
            raise ValueError(f"dz_step must be >= 1, got {self.dz_step}")
        if int(self.grid_step) < 1:
            raise ValueError(f"grid_step must be >= 1, got {self.grid_step}")
        if int(self.min_slices) < 2:
            raise ValueError(f"min_slices must be >= 2, got {self.min_slices}")
        _check_pos_finite("min_arc_um", self.min_arc_um)
        _check_pos_finite("max_gap_um", self.max_gap_um)
        if int(self.close_z_slices) < 0:
            raise ValueError(f"close_z_slices must be >= 0, got {self.close_z_slices}")
        if int(self.top_k) < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.scroll_center_xy is not None:
            if len(self.scroll_center_xy) != 2 or not all(
                math.isfinite(float(v)) for v in self.scroll_center_xy
            ):
                raise ValueError(f"scroll_center_xy must be a finite (cx, cy) pair, got {self.scroll_center_xy!r}")
        if (
            not isinstance(self.origin_zyx, (tuple, list))
            or len(self.origin_zyx) != 3
            or any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)) for v in self.origin_zyx)
        ):
            raise ValueError(f"origin_zyx must be a 3-tuple of finite numbers, got {self.origin_zyx!r}")

    @property
    def min_arc_vx(self) -> float:
        """Minimum sheet arc length converted from physical microns to voxels."""
        return max(8.0, float(self.min_arc_um) / float(self.voxel_um))

    @property
    def max_gap_vx(self) -> float:
        """Maximum intra-slice gap converted from physical microns to voxels."""
        return max(4.0, float(self.max_gap_um) / float(self.voxel_um))
