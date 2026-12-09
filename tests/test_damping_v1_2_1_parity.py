"""v1.2.1 damping speedup: bit-for-bit parity against the frozen v1.2 reference, plus a wall-clock benchmark."""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import pytest

from vesuvius_surface_toolkit import auto_enhance as ae
from vesuvius_surface_toolkit.auto_enhance import compute_non_valley_corridor

_ref_spec = importlib.util.spec_from_file_location(
    "_v1_2_damping_reference", Path(__file__).with_name("_v1_2_damping_reference.py")
)
ref = importlib.util.module_from_spec(_ref_spec)
_ref_spec.loader.exec_module(ref)

RUN_BENCHMARKS = os.environ.get("VESUVIUS_RUN_BENCHMARKS") == "1"

VOL_SHAPE = (64, 160, 352)
MAX_OFF = 8
VALLEY_THR = 0.20
RAY_M = 16


def _band_volume() -> np.ndarray:
    """Two stacked sheets with pockets and a 6-vx tear, so repairs must be damped at the tear and near the hole."""
    n_z, n_y, n_x = VOL_SHAPE
    yy, xx = np.indices((n_y, n_x), dtype=np.float32)
    z_sheet = np.full((n_y, n_x), 30.0, dtype=np.float32)
    for cx, cy, amp, sig in ((60, 50, 5.0, 22), (150, 100, 4.0, 26), (250, 60, -4.5, 20), (310, 110, 5.0, 24)):
        z_sheet += amp * np.exp(-0.5 * (((xx - cx) / sig) ** 2 + ((yy - cy) / sig) ** 2))
    z_sheet += np.where(xx > 180.0, 6.0, 0.0)
    zz = np.arange(n_z, dtype=np.float32)[:, None, None]
    band = np.exp(-0.5 * ((zz - z_sheet[None]) / 1.5) ** 2)
    band = np.maximum(band, 0.9 * np.exp(-0.5 * ((zz - (z_sheet[None] - 10.0)) / 1.3) ** 2))
    return band.astype(np.float32)


def _fill_tile_cache(cache: ae._TileProbCache, band: np.ndarray, zv: np.ndarray, yv: np.ndarray, xv: np.ndarray) -> int:
    """Overlapping stride-96 tiles, including origins clipped at the volume end (multi-tile float32 sums)."""
    origins = ae.collect_sparse_tiles(zv, yv, xv, VOL_SHAPE, side=128, stride_tile=96, ray_margin=RAY_M)
    for z0, y0, x0 in origins:
        crop = band[z0 : z0 + 128, y0 : y0 + 128, x0 : x0 + 128]
        tile = np.zeros((128, 128, 128), dtype=np.float32)
        tile[: crop.shape[0], : crop.shape[1], : crop.shape[2]] = crop
        cache.add(z0, y0, x0, tile)
    return len(origins)


def _scene(
    cache: ae._TileProbCache,
    n_rows: int,
    n_cols: int,
    step: int,
    *,
    origin_xy: tuple[float, float] = (120.0, 70.0),
    vol_max_z: float | None = None,
    level_scale: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Mesh placed across the tear (x=180) and across tile seams, so several overlapping tiles are sampled.

    Stored coordinates are level-0 voxels (`level_scale` x the tile-cache voxels); offsets stay in tile-cache voxels.
    """
    ls = float(level_scale)
    band = _band_volume()
    r, c = np.indices((n_rows, n_cols), dtype=np.float32)
    ok_o = np.ones((n_rows, n_cols), dtype=bool)
    ok_o[n_rows // 3 : n_rows // 3 + 3, n_cols // 4 : n_cols // 4 + 4] = False
    x_o = np.where(ok_o, ls * (origin_xy[0] + c * step), -1.0).astype(np.float32)
    y_o = np.where(ok_o, ls * (origin_xy[1] + r * step), -1.0).astype(np.float32)
    z_o = np.where(ok_o, ls * (30.0 + 0.6 * np.sin(c * step / 37.0) * np.cos(r * step / 23.0)), -1.0).astype(np.float32)

    def _normals(rr: np.ndarray, cc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nx = (0.10 * np.sin(cc * step / 29.0)).astype(np.float32)
        ny = (0.06 * np.cos(rr * step / 17.0)).astype(np.float32)
        return nx, ny, np.sqrt(1.0 - nx * nx - ny * ny).astype(np.float32)

    nx_o, ny_o, nz_o = _normals(r, c)
    n_tiles = _fill_tile_cache(cache, band, z_o[ok_o] / ls, y_o[ok_o] / ls, x_o[ok_o] / ls)
    assert n_tiles >= 4, f"scene must span several overlapping tiles, got {n_tiles}"

    h_nat, w_nat = (n_rows - 1) * step + 1, (n_cols - 1) * step + 1
    rows_n, cols_n = np.meshgrid(
        np.linspace(0.0, float(n_rows - 1), h_nat, dtype=np.float32),
        np.linspace(0.0, float(n_cols - 1), w_nat, dtype=np.float32),
        indexing="ij",
    )
    x_n, y_n, z_n, ok_n = ae._bicubic_hermite_sample_surface(x_o, y_o, z_o, ok_o, rows_n, cols_n)
    nx_n, ny_n, nz_n = _normals(rows_n, cols_n)
    b_stack = np.zeros((2 * MAX_OFF + 1, h_nat, w_nat), dtype=np.float32)
    for k, off in enumerate(range(-MAX_OFF, MAX_OFF + 1)):
        b_stack[k], _ = ref._sample_b_from_tile_cache(
            x_n + off * ls * nx_n, y_n + off * ls * ny_n, z_n + off * ls * nz_n, ok_n, ls, VOL_SHAPE, cache, side=128, ray_m=RAY_M
        )
    dz_a, _, _, lobe_lo, lobe_hi = compute_non_valley_corridor(
        b_stack, max_off=MAX_OFF, valley_thr=VALLEY_THR, vx_per_px=1.0, valid=ok_n, return_lobe=True
    )
    dz_stored = np.where(ok_o, ae._sample_native_to_stored(np.where(ok_n, dz_a, 0.0).astype(np.float32), n_rows, n_cols, 1), 0.0)
    kwargs = dict(
        x_orig=x_o, y_orig=y_o, z_orig=z_o, nx_orig=nx_o, ny_orig=ny_o, nz_orig=nz_o,
        ok_orig=ok_o, in_scan_v=ok_o.copy(),
        nx_nat=nx_n, ny_nat=ny_n, nz_nat=nz_n,
        b_stack=b_stack, lobe_lo=lobe_lo, lobe_hi=lobe_hi, valid=ok_n,
        max_off=MAX_OFF, valley_thr=VALLEY_THR, level_scale=ls,
        vol_max_l0=(ls * (float(VOL_SHAPE[0] - 1) if vol_max_z is None else vol_max_z), ls * float(VOL_SHAPE[1] - 1), ls * float(VOL_SHAPE[2] - 1)),
        tile_cache=cache, vol_shape=VOL_SHAPE, ray_m=RAY_M,
    )
    return dz_stored.astype(np.float32), kwargs


def _assert_identical(got: tuple, want: tuple, label: str) -> float:
    dz_g, eff_g, st_g = got
    dz_w, eff_w, st_w = want
    max_abs_diff = max(float(np.abs(dz_g - dz_w).max()), float(np.abs(eff_g - eff_w).max()))
    for name, g, w_ in (("stored", dz_g, dz_w), ("effective", eff_g, eff_w)):
        assert g.dtype == w_.dtype and g.shape == w_.shape, f"{label}: {name} offsets changed dtype/shape vs v1.2"
        assert g.tobytes() == w_.tobytes(), f"{label}: {name} offsets differ from v1.2 (max_abs_diff={max_abs_diff:.3e})"
    assert st_g == st_w, f"{label}: damping stats differ from v1.2: {st_g} != {st_w}"
    return max_abs_diff


def _force_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ae, "_TILE_SAMPLE_PARALLEL_MIN", 0)
    monkeypatch.setattr(ae, "_STRIP_PARALLEL_MIN_SAMPLES", 0)
    monkeypatch.setattr(ae, "_TILE_SAMPLE_WORKERS", 4)
    monkeypatch.setattr(ae, "_STRIP_WORKERS", 4)


def test_hermite_grid_eval_is_bit_identical_to_pointwise_eval() -> None:
    rng = np.random.default_rng(11)
    h_o, w_o = 19, 23
    ok = rng.random((h_o, w_o)) > 0.08
    x, y, z = (np.where(ok, rng.normal(50.0, 20.0, (h_o, w_o)), -1.0).astype(np.float32) for _ in range(3))
    derivs = ae._hermite_derivs(x, y, z, ok)
    rows = np.concatenate([np.linspace(0.0, h_o - 1.0, 141, dtype=np.float32), np.float32([-0.5, h_o - 0.5, np.nan, 3.0, 3.0])])
    cols = np.concatenate([np.linspace(0.0, w_o - 1.0, 177, dtype=np.float32), np.float32([np.inf, -2.0, w_o - 1.0, 0.0])])
    rows_g, cols_g = np.meshgrid(rows, cols, indexing="ij")
    want = ref._hermite_eval_from_derivs(derivs, ok, rows_g, cols_g)
    got = ae._hermite_eval_grid(derivs, ok, rows, cols)
    for g, w_ in zip(got, want):
        assert g.dtype == w_.dtype and np.array_equal(g, w_)
    sub = ae._hermite_eval_grid(derivs, ok, rows[60:75], cols[100:131])
    for g, w_ in zip(sub, want):
        assert np.array_equal(g, w_[60:75, 100:131])
    assert bool(want[3].any()) and not bool(want[3].all())


@pytest.mark.parametrize("threads", [False, True])
@pytest.mark.parametrize("ram_limit", [64, 1])
def test_tile_sampler_and_chord_guard_are_bit_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: bool, ram_limit: int) -> None:
    if threads:
        _force_threads(monkeypatch)
    band = _band_volume()
    rng = np.random.default_rng(5)
    n = 60_000
    zq = rng.uniform(-3.0, VOL_SHAPE[0] + 2.0, n).astype(np.float32)
    yq = rng.uniform(-3.0, VOL_SHAPE[1] + 2.0, n).astype(np.float32)
    xq = rng.uniform(-3.0, VOL_SHAPE[2] + 2.0, n).astype(np.float32)
    zq[::997] = np.nan
    shape = (200, 300)
    xq, yq, zq = xq.reshape(shape), yq.reshape(shape), zq.reshape(shape)
    with ae._TileProbCache(ram_limit=ram_limit, side=128, max_open_mmaps=3, spill_parent=tmp_path) as cache:
        in_v = np.isfinite(zq) & (zq >= 0) & (zq < VOL_SHAPE[0]) & (yq >= 0) & (yq < VOL_SHAPE[1]) & (xq >= 0) & (xq < VOL_SHAPE[2])
        n_tiles = _fill_tile_cache(cache, band, zq[in_v], yq[in_v], xq[in_v])
        assert (cache.spilled_tiles > 0) == (ram_limit < n_tiles)
        for mask in (np.ones(shape, dtype=bool), rng.random(shape) < 0.35, np.zeros(shape, dtype=bool)):
            want = ref._sample_b_from_tile_cache(xq, yq, zq, mask, 1.0, VOL_SHAPE, cache, side=128, ray_m=RAY_M)
            got = ae._sample_b_from_tile_cache(xq, yq, zq, mask, 1.0, VOL_SHAPE, cache, side=128, ray_m=RAY_M)
            assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
            assert got[0].dtype == want[0].dtype
        assert not want[1].any(), "empty mask must sample nothing"

        dz_c = rng.uniform(-7.5, 7.5, shape).astype(np.float32)
        kw = dict(valley_thr=VALLEY_THR, max_off=MAX_OFF, level_scale=1.0, vol_shape=VOL_SHAPE, tile_cache=cache, ray_m=RAY_M)
        cand = rng.random(shape) < 0.6
        want_v = ref._check_chord_valley_3d(xq, yq, zq, xq, yq, zq + dz_c, np.abs(dz_c), cand, **kw)
        got_v = ae._check_chord_valley_3d(xq, yq, zq, xq, yq, zq + dz_c, np.abs(dz_c), cand, **kw)
        assert np.array_equal(got_v, want_v) and bool(want_v.any())


DAMPING_CASES = {
    "subcell_default": {},
    "subcell_row_strips_uncached": dict(overrides={"strip_max_samples": 4096}, cache_bytes=0),
    "subcell_row_strips_partial_cache": dict(overrides={"strip_max_samples": 4096}, cache_bytes=60_000),
    "subcell_row_strips_threads": dict(overrides={"strip_max_samples": 4096}, threads=True),
    "subcell_column_split_strips_threads": dict(overrides={"strip_max_samples": 1024}, threads=True),
    "subcell_column_split_strips_uncached": dict(overrides={"strip_max_samples": 1024}, cache_bytes=0),
    "subcell_spilled_tiles_threads": dict(overrides={"strip_max_samples": 4096}, threads=True, ram_limit=1),
    "subcell_phase1_converges": dict(overrides={"strip_max_samples": 4096}, threads=True, origin_xy=(60.0, 70.0), spikes=(3.0, 0.02), expect="phase1_converges"),
    "subcell_phase2_halving": dict(overrides={"strip_max_samples": 4096, "max_quality_iters": 0}, vol_max_z=33.0, expect="phase2"),
    "subcell_phase2_zeroing_threads": dict(overrides={"strip_max_samples": 4096, "max_quality_iters": 0}, threads=True, vol_max_z=31.0, expect="phase2_zeroing"),
    "subcell_2d_band_stack": dict(overrides={"strip_max_samples": 4096}, use_3d=False),
    "subcell_2d_band_stack_threads": dict(overrides={"strip_max_samples": 4096}, use_3d=False, threads=True),
    "subcell_zarr_level_1": dict(overrides={"strip_max_samples": 4096}, threads=True, level_scale=2.0),
    "primary_only_coarse": dict(mesh=(9, 21, 8), threads=True),
}


@pytest.mark.parametrize("label", list(DAMPING_CASES))
def test_damp_stored_offsets_is_bit_identical_to_v1_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    case = DAMPING_CASES[label]
    mesh = case.get("mesh", (17, 57, 2))
    overrides = case.get("overrides", {})
    use_3d = case.get("use_3d", True)
    expect = case.get("expect", "iterates")
    with ae._TileProbCache(ram_limit=case.get("ram_limit", 64), side=128, max_open_mmaps=3, spill_parent=tmp_path) as cache:
        dz0, kw = _scene(
            cache, *mesh,
            origin_xy=case.get("origin_xy", (120.0, 70.0)),
            vol_max_z=case.get("vol_max_z"),
            level_scale=case.get("level_scale", 1.0),
        )
        if "spikes" in case:
            amp, frac = case["spikes"]
            rng = np.random.default_rng(3)
            spikes = (rng.random(dz0.shape) < frac) * amp * rng.choice([-1.0, 1.0], dz0.shape)
            dz0 = np.where(kw["ok_orig"], dz0 + spikes, 0.0).astype(np.float32)
        if not use_3d:
            kw = dict(kw, tile_cache=None, vol_shape=None)
        want = ref._damp_stored_offsets(dz0, **dict(kw, **overrides))
        if case.get("threads", False):
            _force_threads(monkeypatch)
        got = ae._damp_stored_offsets(dz0, strip_const_cache_bytes=case.get("cache_bytes", 256 * 1024**2), **dict(kw, **overrides))
    assert _assert_identical(got, want, label) == 0.0
    stats = want[2]
    assert stats["subcell_checked"] is (mesh[2] < 8) and stats["direct_3d_checked"] is use_3d
    assert stats["hard_bounds_clean"] is True and stats["residual_oob_violations"] == 0
    assert float(np.abs(got[0]).max()) > 2.0, f"{label}: repairs must survive damping"
    if expect == "iterates":
        assert stats["quality_iters"] >= 1, f"{label}: scene must exercise iterative damping"
    elif expect == "phase1_converges":
        assert 1 <= stats["quality_iters"] < 20, f"{label}: Phase 1 must stop on convergence, got {stats['quality_iters']} iters"
        assert stats["residual_band_violations"] == 0 and stats["residual_lobe_violations"] == 0
    elif expect == "phase2":
        assert 1 <= stats["hard_oob_iters"] <= 8, f"{label}: must stay in Phase 2 halving, got {stats['hard_oob_iters']}"
    elif expect == "phase2_zeroing":
        assert stats["hard_oob_iters"] > 8, f"{label}: must reach Phase 2 zeroing, got {stats['hard_oob_iters']}"


def test_sub_cell_strips_stay_within_cv2_remap_size_limit() -> None:
    """A stored side >= 4097 makes the 8x/cell strip >= 32767 samples wide, which `cv2.remap` rejects (v1.2 crashed)."""
    for h_o, w_o, h_n, w_n in ((3, 4100, 17, 4096), (4100, 3, 4096, 17)):
        r, c = np.indices((h_o, w_o), dtype=np.float32)
        flat_o = np.zeros((h_o, w_o), dtype=np.float32)
        flat_n = np.zeros((h_n, w_n), dtype=np.float32)
        dz, _, stats = ae._damp_stored_offsets(
            np.full((h_o, w_o), 1.0, dtype=np.float32),
            x_orig=8.0 + c, y_orig=8.0 + r, z_orig=flat_o + 20.0,
            nx_orig=flat_o, ny_orig=flat_o, nz_orig=flat_o + 1.0,
            ok_orig=np.ones((h_o, w_o), dtype=bool), in_scan_v=np.ones((h_o, w_o), dtype=bool),
            nx_nat=flat_n, ny_nat=flat_n, nz_nat=flat_n + 1.0,
            b_stack=np.full((2 * MAX_OFF + 1, h_n, w_n), 0.8, dtype=np.float32),
            lobe_lo=flat_n - 8.0, lobe_hi=flat_n + 8.0, valid=np.ones((h_n, w_n), dtype=bool),
            max_off=MAX_OFF, valley_thr=VALLEY_THR, level_scale=1.0, vol_max_l0=(63.0, 9999.0, 9999.0),
        )
        assert stats["subcell_checked"] is True and stats["hard_bounds_clean"] is True
        assert stats["subcell_checked_samples"] >= 8 * (max(h_o, w_o) - 1) and np.array_equal(dz, np.full((h_o, w_o), 1.0, dtype=np.float32))


def test_tile_worker_failure_waits_for_sibling_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With spilled tiles, a failing worker must not surface while siblings still read memmaps the caller will close."""
    import threading

    _force_threads(monkeypatch)
    band = _band_volume()
    rng = np.random.default_rng(9)
    shape = (120, 300)
    zq = rng.uniform(0.0, VOL_SHAPE[0] - 1.0, shape).astype(np.float32)
    yq = rng.uniform(0.0, VOL_SHAPE[1] - 1.0, shape).astype(np.float32)
    xq = rng.uniform(0.0, VOL_SHAPE[2] - 1.0, shape).astype(np.float32)
    real_trilinear = ae._trilinear_u8
    lock = threading.Lock()
    counts = {"started": 0, "finished": 0}

    def _flaky_trilinear(cube, sz, sy, sx):
        with lock:
            counts["started"] += 1
            first = counts["started"] == 1
        try:
            if first:
                raise MemoryError("injected worker failure")
            time.sleep(0.15)
            return real_trilinear(cube, sz, sy, sx)
        finally:
            with lock:
                counts["finished"] += 1

    monkeypatch.setattr(ae, "_trilinear_u8", _flaky_trilinear)
    with ae._TileProbCache(ram_limit=0, side=128, max_open_mmaps=4, spill_parent=tmp_path) as cache:
        assert _fill_tile_cache(cache, band, zq.ravel(), yq.ravel(), xq.ravel()) >= 4 and cache.spilled_tiles >= 4
        with pytest.raises(MemoryError, match="injected"):
            ae._sample_b_from_tile_cache(xq, yq, zq, np.ones(shape, dtype=bool), 1.0, VOL_SHAPE, cache, side=128, ray_m=RAY_M)
        assert counts["started"] >= 2, "fault injection must race at least two workers"
        assert counts["finished"] == counts["started"], "exception surfaced while sibling tile workers were still running"


def test_fix_refuses_destination_that_would_delete_the_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    out_dir = tmp_path / "out"
    nested = out_dir / "repaired_tifxyz" / "mesh"
    nested.mkdir(parents=True)
    sibling = tmp_path / "mesh"
    with pytest.raises(ValueError, match="lies inside the export destination"):
        ae._assert_export_destination_safe(nested, out_dir / "repaired_tifxyz")
    with pytest.raises(ValueError, match="in-place"):
        ae._assert_export_destination_safe(sibling, sibling)
    ae._assert_export_destination_safe(sibling, out_dir / "repaired_tifxyz")
    sibling.mkdir()
    link = out_dir / "repaired_tifxyz" / "link_to_mesh"
    try:
        link.symlink_to(sibling, target_is_directory=True)
    except OSError:
        link = None
    if link is not None:
        with pytest.raises(ValueError, match="lies inside the export destination"):
            ae._assert_export_destination_safe(link, out_dir / "repaired_tifxyz")

    import tifffile

    r, c = np.indices((4, 4), dtype=np.float32)
    for name, arr in (("x", 8.0 + c * 4.0), ("y", 8.0 + r * 4.0), ("z", np.full((4, 4), 9.0, dtype=np.float32))):
        tifffile.imwrite(nested / f"{name}.tif", arr.astype(np.float32))
    (nested / "meta.json").write_text('{"scale": [0.25, 0.25]}', encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["vesuvius-fix-airgaps", str(nested), "--zarr", str(tmp_path / "volume_never_opened.zarr"), "--out-dir", str(out_dir), "--fix"],
    )
    with pytest.raises(SystemExit) as exit_info:
        ae.main()
    assert exit_info.value.code == 2 and "lies inside the export destination" in capsys.readouterr().err
    assert (nested / "x.tif").exists(), "input mesh must survive a refused export"


def _tile_scene(rng, shape, vol_shape, max_off, *, invalid_frac=0.1):
    side = 128
    eff_stride = min(96, max(16, side - 2 * max_off))
    ray_m = max(4, min(max_off, (side - eff_stride) // 2))
    h, w = shape
    r, c = np.indices(shape, dtype=np.float64)
    hi = np.array(vol_shape, dtype=np.float64) - 1.0
    z = 0.35 * hi[0] + 0.3 * hi[0] * np.sin(c / max(w, 1) * 5.0) * np.cos(r / max(h, 1) * 3.0)
    y = r / max(h - 1, 1) * (hi[1] + 6.0) - 3.0
    x = c / max(w - 1, 1) * (hi[2] + 6.0) - 3.0
    seam_px = rng.random(shape) < 0.3
    z = np.where(seam_px, np.round(z), z)
    y = np.where(seam_px, np.round(y), y)
    x = np.where(seam_px, np.round(x), x)
    ok = rng.random(shape) >= invalid_frac
    z, y, x = (np.where(ok, v, -1.0) for v in (z, y, x))
    in_vol = ok & (x >= 0.0) & (x <= hi[2]) & (y >= 0.0) & (y <= hi[1]) & (z >= 0.0) & (z <= hi[0])
    z32, y32, x32 = (v.astype(np.float32) for v in (z, y, x))
    tiles = ae.collect_sparse_tiles(z32[in_vol], y32[in_vol], x32[in_vol], vol_shape, side=side, stride_tile=eff_stride, ray_margin=ray_m)
    return tiles, (z, y, x, in_vol, vol_shape), dict(side=side, ray_m=ray_m)


def _assert_same_tile_assignment(got, want, label) -> None:
    assert [t[:3] for t in got] == [t[:3] for t in want], f"{label}: active tile list differs from v1.2"
    for (z0, y0, x0, vi_g, ui_g), (_, _, _, vi_w, ui_w) in zip(got, want):
        assert vi_g.dtype == vi_w.dtype and ui_g.dtype == ui_w.dtype, f"{label}: index dtype changed"
        assert np.array_equal(vi_g, vi_w) and np.array_equal(ui_g, ui_w), f"{label}: tile {(z0, y0, x0)} owns different pixels"


@pytest.mark.parametrize(
    "shape, vol_shape, max_off",
    [
        ((301, 517), (200, 333, 517), 8),
        ((257, 400), (97, 300, 450), 8),
        ((180, 260), (310, 100, 390), 24),
        ((150, 210), (260, 290, 300), 56),
        ((3, 700), (140, 128, 700), 8),
        ((64, 64), (128, 128, 128), 4),
    ],
)
def test_tile_pixel_assignment_matches_v1_2_mask_loop(shape, vol_shape, max_off) -> None:
    rng = np.random.default_rng(shape[0] * 1000 + max_off)
    tiles, fields, kw = _tile_scene(rng, shape, vol_shape, max_off)
    want = ref._assign_pixels_to_tiles(tiles, *fields, **kw)
    got = ae._assign_pixels_to_tiles(tiles, *fields, **kw)
    assert len(want) >= 1 and sum(t[3].size for t in want) >= fields[3].sum(), "every in-volume pixel must be owned"
    _assert_same_tile_assignment(got, want, f"{shape}/{vol_shape}/max_off={max_off}")
    with_empty_tile = tiles + [(vol_shape[0] + 4096, 0, 0)]
    _assert_same_tile_assignment(
        ae._assign_pixels_to_tiles(with_empty_tile, *fields, **kw), ref._assign_pixels_to_tiles(with_empty_tile, *fields, **kw), "empty tile"
    )


@pytest.mark.skipif(not RUN_BENCHMARKS, reason="~2 GiB wall-clock benchmark; set VESUVIUS_RUN_BENCHMARKS=1")
def test_tile_pixel_assignment_benchmark_on_4096_square_mask() -> None:
    """v1.2 rebuilt a full-image mask per tile; the reference is timed on a tile sample because it costs minutes in full."""
    rng = np.random.default_rng(4096)
    tiles, fields, kw = _tile_scene(rng, (4096, 4096), (640, 4200, 4200), 8, invalid_frac=0.02)
    sample = tiles[:: max(1, len(tiles) // 24)]
    t0 = time.perf_counter()
    want = ref._assign_pixels_to_tiles(sample, *fields, **kw)
    t_ref_per_tile = (time.perf_counter() - t0) / len(sample)
    t0 = time.perf_counter()
    got_all = ae._assign_pixels_to_tiles(tiles, *fields, **kw)
    t_new = time.perf_counter() - t0
    sample_set = set(sample)
    _assert_same_tile_assignment([t for t in got_all if t[:3] in sample_set], want, "4096x4096")
    t_ref_est = t_ref_per_tile * len(tiles)
    print(
        f"\n[v1.2.1 tile-assignment benchmark] 4096x4096 native, {len(tiles)} tiles: "
        f"v1.2 {t_ref_per_tile * 1e3:.0f} ms/tile (~{t_ref_est:.0f}s for all tiles, extrapolated from {len(sample)}) "
        f"-> v1.2.1 {t_new:.2f}s for all tiles ({t_ref_est / t_new:.0f}x faster), identical pixel sets"
    )
    assert t_ref_est / t_new >= 5.0


def test_explicit_cuda_request_fails_without_cuda_but_default_falls_back(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(ae.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(ae.torch.backends.mps, "is_available", lambda: False)
    for requested, message in (("cuda", "CUDA is not available"), (" CUDA:0 ", "CUDA is not available"), ("mps", "MPS is not available"), ("gpu", "unknown --device"), ("cuda:x", "unknown --device")):
        with pytest.raises(SystemExit) as exit_info:
            ae._resolve_cli_device(requested)
        assert exit_info.value.code == 2 and message in capsys.readouterr().err
    assert ae._resolve_cli_device(None) == "cpu" and "running on CPU" in capsys.readouterr().err
    assert ae._resolve_cli_device("auto") == "cpu"
    assert ae._resolve_cli_device(" CPU ") == "cpu"
    monkeypatch.setattr(ae.torch.cuda, "is_available", lambda: True)
    capsys.readouterr()
    assert ae._resolve_cli_device(None) == "cuda" and ae._resolve_cli_device("cuda:1") == "cuda:1"
    assert capsys.readouterr().err == ""


def test_fix_with_failed_scale_guard_exits_before_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    import tifffile

    mesh = tmp_path / "mesh"
    mesh.mkdir()
    r, c = np.indices((4, 4), dtype=np.float32)
    for name, arr in (("x", 8.0 + c * 4.0), ("y", 8.0 + r * 4.0), ("z", np.full((4, 4), 9.0, dtype=np.float32))):
        tifffile.imwrite(mesh / f"{name}.tif", arr.astype(np.float32))

    def _no_inference(*args, **kwargs):
        raise AssertionError("inference must not start when --fix cannot export")

    monkeypatch.setattr(ae, "sparse_surface_atlas_eval", _no_inference)
    monkeypatch.setattr(ae.torch.cuda, "is_available", lambda: False)
    base = ["vesuvius-fix-airgaps", str(mesh), "--zarr", str(tmp_path / "volume_never_opened.zarr"), "--out-dir", str(tmp_path / "out")]
    monkeypatch.setattr("sys.argv", base + ["--fix"])
    with pytest.raises(SystemExit) as exit_info:
        ae.main()
    assert exit_info.value.code == 2 and "scale guard failed" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()

    (mesh / "meta.json").write_text('{"scale": [0.25, 0.25]}', encoding="utf-8")
    monkeypatch.setattr("sys.argv", base + ["--fix", "--device", "cuda"])
    with pytest.raises(SystemExit) as exit_info:
        ae.main()
    assert exit_info.value.code == 2 and "CUDA is not available" in capsys.readouterr().err

    monkeypatch.setattr("sys.argv", base + ["--fix"])
    with pytest.raises(AssertionError, match="inference must not start"):
        ae.main()


def _flat_mesh(h: int, w: int, spacing: float):
    r, c = np.indices((h, w), dtype=np.float32)
    zero = np.zeros((h, w), dtype=np.float32)
    return 8.0 + c * spacing, 8.0 + r * spacing, zero + 9.0, zero, zero, zero + 1.0, np.ones((h, w), dtype=bool)


@pytest.mark.parametrize(
    "stored, spacing, uv_step, cap, native, blamed",
    [
        ((30, 30), 1.0, 1, 4096, (30, 30), []),
        ((30, 30), 2.0, 2, 4096, (30, 30), []),
        ((15, 20), 20.0, 2, 20, (15, 20), []),
        ((9, 31), 20.0, 2, 200, (54, 200), []),
        ((30, 30), 1.0, 4, 4096, (30, 30), ["--uv-step 4"]),
        ((30, 30), 1.0, 1, 16, (30, 30), ["--max-native-side 16"]),
        ((30, 30), 1.0, 4, 16, (30, 30), ["--max-native-side 16", "--uv-step 4"]),
        ((30, 30), 1.0, 1, 0, (30, 30), []),
    ],
)
def test_floored_native_grid_warns_only_when_a_flag_is_overridden(capsys, stored, spacing, uv_step, cap, native, blamed) -> None:
    out = ae.upsample_tifxyz_to_native(
        *_flat_mesh(*stored, spacing), target_vx_per_px=float(uv_step), max_native_side=cap, uv_step=uv_step
    )
    assert out[0].shape == native
    err = capsys.readouterr().err
    assert ("WARNING" in err) is bool(blamed)
    for flag in ("--uv-step", "--max-native-side"):
        assert (flag in err) is any(b.startswith(flag) for b in blamed)
    for b in blamed:
        assert b in err and "GiB" in err


def test_run_all_cancels_pending_and_drains_running_tasks_on_failure() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    lock = threading.Lock()
    state = {"started": 0, "finished": 0}

    def _task(i: int) -> int:
        with lock:
            state["started"] += 1
        try:
            if i == 0:
                raise MemoryError("injected")
            time.sleep(0.05)
            return i
        finally:
            with lock:
                state["finished"] += 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        with pytest.raises(MemoryError, match="injected"):
            ae._run_all(pool, _task, range(200))
        assert state["finished"] == state["started"] < 200, "pending tasks must be cancelled, running ones drained"
        assert ae._run_all(pool, lambda i: i * 2, range(5)) == [0, 2, 4, 6, 8]


def test_v1_2_1_damping_benchmark_speedup_with_zero_diff(capsys: pytest.CaptureFixture) -> None:
    """Default-settings dense strip (8x/cell sub-cell audit, direct 3D checks): wall clock v1.2 vs v1.2.1."""
    with ae._TileProbCache(ram_limit=64, side=128) as cache:
        dz0, kw = _scene(cache, 31, 121, 2, origin_xy=(40.0, 60.0))
        t0 = time.perf_counter()
        want = ref._damp_stored_offsets(dz0, **kw)
        t_ref = time.perf_counter() - t0
        t_new = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            got = ae._damp_stored_offsets(dz0, **kw)
            t_new = min(t_new, time.perf_counter() - t0)
    max_abs_diff = _assert_identical(got, want, "benchmark")
    speedup = t_ref / t_new
    stats = got[2]
    with capsys.disabled():
        print(
            f"\n[v1.2.1 damping benchmark] stored 31x121 (2 vx/cell), {stats['checked_samples']:,} checked samples, "
            f"{stats['quality_iters']} quality iters: v1.2 {t_ref:.2f}s -> v1.2.1 {t_new:.2f}s "
            f"({speedup:.1f}x faster), max_abs_diff={max_abs_diff:.1e}"
        )
    assert max_abs_diff == 0.0
    assert stats["subcell_checked"] is True and stats["quality_iters"] >= 5
    if RUN_BENCHMARKS:
        assert speedup >= 2.0, f"v1.2.1 damping only {speedup:.1f}x faster than v1.2 ({t_ref:.2f}s vs {t_new:.2f}s)"

