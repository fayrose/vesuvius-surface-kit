"""Pure-CPU pytest suite covering all tools in vesuvius-surface-kit (MIT):
  1. `layer_separator_3d`: Atlas-Aff18 + C++17 Full-3D Mutex Watershed + Normal-Bundle GASP
  2. `fix_airgaps`: same-sheet non-valley corridor air-gap detection & off-sheet pocket repair
  3. `ink_diff`: `vesuvius-ink-diff` signed Red/Green change maps & unveiled-ink hotspot ranking
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius_surface_toolkit import (
    ATLAS_AFF18_EXTRA_REP_SPECS,
    CorridorConfig,
    InkDiffConfig,
    LayerSeparatorConfig,
    ScanGeometry,
    annotate_hotspots_rgb,
    check_pr2686_scale_guard,
    compute_non_valley_corridor,
    compute_valley_crossing_pct,
    detect_fiber_tilt_deg,
    ensure_uint8_ct_scale,
    find_unveiled_ink_hotspots,
    g3_hv_corridor_refine,
    load_ink_map,
    render_ink_diff_rgb,
    solve_gasp_average_linkage,
)
from vesuvius_surface_toolkit.benchmarks.bench_external_tifxyz import (
    blend_unsigned_normals_tile,
    verify_formal_manifold_grid,
)
from vesuvius_surface_toolkit.models.atlas_plus import AFF_OFFSETS, compute_affinity_loss


def test_fix_airgaps_uint8_guard_and_fft_tilt() -> None:
    bad = torch.rand(1, 8, 8, 8, dtype=torch.float32)
    with pytest.raises(ValueError, match="Detected \\[0..1\\]"):
        ensure_uint8_ct_scale(bad)
    good = torch.randint(10, 240, (1, 8, 8, 8), dtype=torch.uint8)
    assert ensure_uint8_ct_scale(good) is good

    H, W = 256, 256
    yy, xx = np.indices((H, W), dtype=np.float32)
    rad = math.radians(24.0)
    img = 120.0 + 40.0 * np.sin(2.0 * np.pi * (-xx * math.sin(rad) + yy * math.cos(rad)) / 7.5)
    est = detect_fiber_tilt_deg(img, max_deg=90.0)
    assert abs(est - 24.0) <= 2.5


def test_fix_airgaps_adaptive_pocket_snap_and_papyrus_core_guard() -> None:
    """Verify off-sheet pocket snap recovers drifted sheet cleanly and papyrus-core guard blocks air-skirt pull."""
    D, H, W = 17, 128, 128
    max_off = 8
    z = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)

    # Sheet center sits at dz=+3.5 inside a localized 24px pocket (air void at dz=0!) and dz=0 outside
    pocket = np.hypot(yy - 64.0, xx - 64.0) <= 24.0
    center = np.where(pocket, 3.5, 0.0).astype(np.float32)
    b_stack = np.exp(-0.5 * ((z - center[None]) / 1.35) ** 2).astype(np.float32)
    # Add adjacent wrap across an air valley at center - 7.5 (must NEVER be crossed!)
    b_stack = np.maximum(b_stack, 0.90 * np.exp(-0.5 * ((z - (center[None] - 7.5)) / 1.1) ** 2)).astype(np.float32)

    cfg = CorridorConfig(max_off=max_off, valley_thr=0.20, voxel_um=9.362)
    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(b_stack, config=cfg)

    assert np.isfinite(dz_a).all()
    assert (dz_lo <= dz_a + 1e-5).all() and (dz_a <= dz_hi + 1e-5).all()
    # Inside pocket center, adaptive 32 um snap must land cleanly near +3.5 (not blurred down to 0 or air rim!)
    assert abs(float(dz_a[64, 64]) - 3.5) < 0.45, f"Pocket snap failed: dz={float(dz_a[64, 64]):.2f}"
    # Papyrus-core guard must keep dz_lo inside bright sheet core (b >= 0.45 * peak), NOT air rim (b ~ 0.20)
    k_lo = int(np.clip(round(float(dz_lo[64, 64]) + max_off), 0, D - 1))
    assert float(b_stack[k_lo, 64, 64]) >= 0.40, f"Papyrus-core guard failed: b(dz_lo)={float(b_stack[k_lo, 64, 64]):.3f}"

    # Verify g3_hv_corridor_refine stays strictly inside [dz_lo, dz_hi] with 0% valley crossing
    vol_stack = np.clip(30.0 + 180.0 * b_stack, 0, 255).astype(np.uint8)
    dz_f, hv_span = g3_hv_corridor_refine(vol_stack, dz_a, dz_lo, dz_hi, config=cfg)
    assert np.isfinite(dz_f).all() and hv_span > 0.0
    assert (dz_f >= dz_lo - 1e-4).all() and (dz_f <= dz_hi + 1e-4).all()
    vc = compute_valley_crossing_pct(b_stack, dz_f, np.ones((H, W), dtype=bool), max_off=max_off)
    assert vc == 0.0


def test_layer_separator_gasp_normal_blend_manifold_and_aff_loss(tmp_path) -> None:
    signed = [(0, 1, 4.0, 0.0, 5.0), (2, 3, 4.0, 0.0, 5.0), (1, 2, 0.2, 0.6, 5.0)]
    roots, n_m, _ = solve_gasp_average_linkage(4, [], signed)
    assert roots[0] == roots[1] and roots[2] == roots[3] and roots[0] != roots[2] and n_m == 2

    n1 = np.zeros((3, 4, 4, 4), dtype=np.float32)
    n1[0], n1[1] = 0.6, 0.8
    w = np.ones((4, 4, 4), dtype=np.float32)
    blended = blend_unsigned_normals_tile(n1 * w[None], w, -n1, w) / (2.0 * w[None])
    assert abs(float(np.sqrt((blended**2).sum(axis=0)).mean()) - 1.0) < 1e-5

    yy, xx = np.indices((12, 12), dtype=np.float32)
    mf = verify_formal_manifold_grid(xx * 2.0, yy * 4.0, np.full_like(xx, 40.0), save_tifxyz_dir=tmp_path / "mf_test")
    assert mf["euler_chi"] == 1 and mf["manifold_n_cc"] == 1 and mf["n_degen_tris"] == 0 and mf["vc3d_roundtrip_ok"]
    assert check_pr2686_scale_guard(tmp_path / "mf_test")["pr2686_pass"] is True

    aff_log = torch.randn(1, 18, 12, 12, 12, requires_grad=True)
    nid = torch.zeros(1, 12, 12, 12, dtype=torch.int32)
    nid[:, :, 6:, :] = 1
    loss = compute_affinity_loss(aff_log, nid, neg_weight=4.5)
    loss.backward()
    assert torch.isfinite(loss) and aff_log.grad is not None

    # Verify small-dim affinity loss stability and exact channel-to-offset alignment for all 9 extra 3D edges
    tiny_loss = compute_affinity_loss(torch.randn(1, 18, 6, 6, 6), torch.zeros(1, 6, 6, 6, dtype=torch.int32))
    assert torch.isfinite(tiny_loss)
    assert len(ATLAS_AFF18_EXTRA_REP_SPECS) == 9
    for ch_idx, dz, dy, dx in ATLAS_AFF18_EXTRA_REP_SPECS:
        assert AFF_OFFSETS[ch_idx] == (dz, dy, dx), f"Channel {ch_idx} offset mismatch: {AFF_OFFSETS[ch_idx]} vs {(dz, dy, dx)}"


def test_di_configs_and_physical_um_scaling() -> None:
    """Verify typed DI configs (ScanGeometry, CorridorConfig, LayerSeparatorConfig) and validation guards."""
    geom_4um = ScanGeometry(voxel_um=4.0)
    assert geom_4um.um_to_vx(40.0) == pytest.approx(10.0)
    assert geom_4um.vx_to_um(10.0) == pytest.approx(40.0)
    with pytest.raises(ValueError):
        ScanGeometry(voxel_um=0.0)
    with pytest.raises(ValueError):
        ScanGeometry(voxel_um=float("nan"))

    # CorridorConfig physical scaling at 4 um
    D, H, W = 17, 64, 64
    z = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    b_stack = np.broadcast_to(np.exp(-0.5 * ((z - 3.0) / 1.4) ** 2), (D, H, W)).astype(np.float32).copy()
    cfg_m1 = CorridorConfig(max_off=8, valley_thr=0.20, voxel_um=4.0)
    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(b_stack, config=cfg_m1)
    assert np.isfinite(dz_a).all() and abs(float(np.median(dz_a)) - 3.0) < 0.25
    assert (dz_lo <= dz_a + 1e-5).all() and (dz_a <= dz_hi + 1e-5).all()

    # LayerSeparatorConfig defaults (validation-locked rb=-2, Full-3D long-range enabled) & guards
    cfg_sep = LayerSeparatorConfig()
    assert cfg_sep.rep_boost == -2 and cfg_sep.use_full_3d_long_range is True and cfg_sep.off_div_thr == 0.0
    with pytest.raises(ValueError):
        LayerSeparatorConfig(rep_boost=300)
    with pytest.raises(ValueError):
        LayerSeparatorConfig(off_div_thr=-1.0)
    with pytest.raises(ValueError):
        LayerSeparatorConfig(band_thr=256)


def test_fix_airgaps_thin_sheet_corridor_distant_corner_and_config_parity() -> None:
    """Regression tests for thin 20 um sheets, strictly-local pocket mask, default parity, and ndarray scale guard."""
    # 1. ensure_uint8_ct_scale supports numpy.ndarray as well as torch.Tensor
    good_np = np.full((4, 4, 4), 120, dtype=np.uint8)
    assert ensure_uint8_ct_scale(good_np) is good_np
    with pytest.raises(ValueError, match="Detected \\[0..1\\]"):
        ensure_uint8_ct_scale(np.full((4, 4, 4), 0.5, dtype=np.float32))

    # 2. Default CorridorConfig() matches bare compute_non_valley_corridor(...) bit-for-bit
    D, H, W = 17, 64, 64
    z = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    b_thin = np.broadcast_to(np.exp(-0.5 * ((z - 0.0) / 0.75) ** 2), (D, H, W)).astype(np.float32).copy()
    dz_a0, lo0, hi0 = compute_non_valley_corridor(b_thin)
    dz_a1, lo1, hi1 = compute_non_valley_corridor(b_thin, config=CorridorConfig())
    assert np.array_equal(dz_a0, dz_a1) and np.array_equal(lo0, lo1) and np.array_equal(hi0, hi1)

    # 3. Thin 20 um sheet (sigma=0.75 vx) retains a non-zero corridor width (>= 0.5 vx)
    assert float(np.median(hi0 - lo0)) >= 0.5

    # 4. Distant corner off-sheet pixel (< valley_thr) must NOT alter faint on-sheet interior dz_atlas
    b_faint = np.broadcast_to(0.42 * np.exp(-0.5 * ((z - 1.5) / 1.5) ** 2), (D, H, W)).astype(np.float32).copy()
    dz_clean, _, _ = compute_non_valley_corridor(b_faint, max_off=8, voxel_um=9.362)
    b_corner = b_faint.copy()
    b_corner[:, 0, 0] = 0.0
    dz_corner, _, _ = compute_non_valley_corridor(b_corner, max_off=8, voxel_um=9.362)
    assert np.allclose(dz_clean[32:, 32:], dz_corner[32:, 32:], atol=1e-5)


def test_layer_separator_3d_full3d_z_separation_when_compiled() -> None:
    """Exercise Python->C++ load_layer_separator_3d + separate_layers_3d when built (Linux/macOS/Windows CI)."""
    from vesuvius_surface_toolkit.layer_separator_3d import load_layer_separator_3d, separate_layers_3d

    csrc = Path(__file__).resolve().parents[1] / "csrc"
    so_path = next(
        (p for p in (csrc / "liblayer_separator_3d.so", csrc / "liblayer_separator_3d.dylib", csrc / "liblayer_separator_3d.dll") if p.is_file()),
        None,
    )
    if so_path is None:
        if os.environ.get("CI"):
            pytest.fail("CI requires compiled csrc/liblayer_separator_3d.{so,dylib,dll} (run bash csrc/build_layer_separator_3d.sh --test first)")
        pytest.skip("csrc/liblayer_separator_3d.{so,dylib,dll} not compiled locally (run bash csrc/build_layer_separator_3d.sh)")

    lib = load_layer_separator_3d(so_path)
    Z, H, W = 12, 16, 16
    band = np.full((Z, H, W), 0.9, dtype=np.float32)
    aff = np.full((18, Z, H, W), 0.9, dtype=np.float32)
    # Two Z-stacked sheets separated across z=5..6 by true Z-axis channels:
    # ch 2 = (1,0,0) dz=1, ch 5 = (2,0,0) dz=2, ch 10 = (4,0,0) dz=4
    aff[2, 5, :, :] = 0.02
    aff[5, 4:6, :, :] = 0.02
    aff[10, 2:6, :, :] = 0.02
    lbl, nc = separate_layers_3d(lib, band, aff, config=LayerSeparatorConfig(band_thr=128, min_voxels=10))
    assert nc == 2 and lbl.shape == (Z, H, W) and lbl.dtype == np.int32
    top_id = int(lbl[2, 8, 8])
    bot_id = int(lbl[9, 8, 8])
    assert top_id > 0 and bot_id > 0 and top_id != bot_id
    assert int(lbl[2, 2, 2]) == top_id and int(lbl[2, 12, 12]) == top_id
    assert int(lbl[9, 2, 2]) == bot_id and int(lbl[9, 12, 12]) == bot_id


def test_ink_diff_concentrated_letter_vs_muddy_noise_and_causality(tmp_path) -> None:
    """Verify vesuvius-ink-diff: Red/Green diff, hotspot clustering, muddy penalty, causality ratio, & I/O."""
    H, W = 256, 256
    before = np.full((H, W), 0.10, dtype=np.float32)
    after_clean = before.copy()
    # Two nearby strokes of one Greek 'T' (separated by 8 px < 200 um cluster gap) -> must cluster into 1 hotspot
    after_clean[70:80, 90:134] = 0.88
    after_clean[88:124, 107:117] = 0.85
    # Cleared false-positive blotch -> turns RED, must NOT create a positive unveiled hotspot
    before[176:204, 168:196] = 0.82
    after_clean[176:204, 168:196] = 0.12

    dz = np.zeros((H, W), dtype=np.float32)
    dz[60:136, 80:146] = 6.5
    dz[168:212, 160:204] = -5.0

    cfg = InkDiffConfig(voxel_um=9.362, vx_per_px=1.0)
    diff_rgb = render_ink_diff_rgb(before, after_clean, config=cfg)
    assert diff_rgb.shape == (H, W, 3) and diff_rgb.dtype == np.uint8
    assert int(diff_rgb[75, 112, 1]) > 210 and int(diff_rgb[75, 112, 0]) < 15  # crisp green revealed ink
    assert int(diff_rgb[190, 180, 0]) > 210 and int(diff_rgb[190, 180, 1]) < 15  # crisp red cleared noise
    assert tuple(int(c) for c in diff_rgb[10, 10]) == (cfg.bg_rgb, cfg.bg_rgb, cfg.bg_rgb)  # neutral unchanged floor

    rep_clean = find_unveiled_ink_hotspots(before, after_clean, config=cfg, dz_map=dz, top_k=5)
    assert len(rep_clean["hotspots"]) == 1
    top_clean = rep_clean["hotspots"][0]
    assert top_clean["rank"] == 1 and top_clean["peak_gain"] > 0.75
    assert rep_clean["summary"]["cleared_noise_px"] == 28 * 28
    assert rep_clean["summary"]["causality_ratio"] is not None and rep_clean["summary"]["causality_ratio"] > 10.0
    assert top_clean["mean_abs_dz"] == pytest.approx(6.5, abs=1e-4)

    # Globally muddy noisy diff with the same letter must get a strictly lower concentration_score
    rng = np.random.default_rng(7)
    after_muddy = np.clip(after_clean + rng.uniform(-0.22, 0.28, size=(H, W)).astype(np.float32), 0.0, 1.0)
    rep_muddy = find_unveiled_ink_hotspots(before, after_muddy, config=cfg, top_k=5)
    assert rep_muddy["summary"]["muddy_frac"] > 0.30
    assert rep_clean["summary"]["top_score"] > rep_muddy["summary"]["top_score"]

    # Exact Euclidean gap: 25 px gap (~234 um) > 200 um must NOT merge, whereas 8 px gap (~75 um) DID merge above
    after_far = before.copy()
    after_far[40:60, 40:60] = 0.88
    after_far[40:60, 86:106] = 0.88  # 26 px gap = ~243 um > 200 um
    rep_far = find_unveiled_ink_hotspots(before, after_far, config=cfg, top_k=5)
    assert len(rep_far["hotspots"]) == 2

    # Physical-unit scale invariance: 2x finer scan (4.681 um/vx, 2x pixels) scores nearly identically
    before_2x = np.repeat(np.repeat(before, 2, axis=0), 2, axis=1)
    after_2x = np.repeat(np.repeat(after_clean, 2, axis=0), 2, axis=1)
    rep_2x = find_unveiled_ink_hotspots(before_2x, after_2x, config=InkDiffConfig(voxel_um=4.681, vx_per_px=1.0))
    assert len(rep_2x["hotspots"]) == 1
    assert rep_2x["hotspots"][0]["area_mm2"] == pytest.approx(top_clean["area_mm2"], rel=0.05)
    assert rep_2x["hotspots"][0]["concentration_score"] == pytest.approx(top_clean["concentration_score"], rel=0.08)

    # Round-trip load_ink_map (black_on_white PNG, dark uint16 RGB NPY, NaN under black_on_white) & CLI with {0,1} mask
    import cv2
    from vesuvius_surface_toolkit.ink_diff import main as ink_diff_main

    b_png = tmp_path / "before.png"
    a_png = tmp_path / "after.png"
    cv2.imwrite(str(b_png), np.clip(np.rint((1.0 - before) * 255.0), 0, 255).astype(np.uint8))
    cv2.imwrite(str(a_png), np.clip(np.rint((1.0 - after_clean) * 255.0), 0, 255).astype(np.uint8))
    b_loaded = load_ink_map(b_png, black_on_white=True)
    assert np.allclose(b_loaded, before, atol=0.01)

    # Dark uint16 RGB NPY preserves uint16 scale (200 / 65535 ~= 0.00305, NOT 200 / 255)
    u16_rgb_p = tmp_path / "dark_u16_rgb.npy"
    np.save(u16_rgb_p, np.full((16, 16, 3), 200, dtype=np.uint16))
    assert float(load_ink_map(u16_rgb_p).mean()) == pytest.approx(200.0 / 65535.0, abs=1e-4)

    # NaN in float NPY under black_on_white=True must stay 0.0 (NOT flip to fake 1.0 ink)
    nan_f_p = tmp_path / "nan_f32.npy"
    nan_f = np.full((16, 16), 0.2, dtype=np.float32)
    nan_f[0, 0] = np.nan
    np.save(nan_f_p, nan_f)
    loaded_nan = load_ink_map(nan_f_p, black_on_white=True)
    assert float(loaded_nan[0, 0]) == 0.0 and float(loaded_nan[8, 8]) == pytest.approx(0.8, abs=1e-5)

    # Standard {0, 1} uint8 binary mask passed via CLI --mask must NOT be zeroed out
    bin_mask_p = tmp_path / "mask_01.npy"
    np.save(bin_mask_p, np.ones((H, W), dtype=np.uint8))
    out_dir = tmp_path / "diff_out"
    rc = ink_diff_main([str(b_png), str(a_png), "--black-on-white", "--mask", str(bin_mask_p), "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "ink_diff.png").is_file()
    assert (out_dir / "ink_diff_hotspots.png").is_file()
    import json
    rep_json = json.loads((out_dir / "ink_diff_report.json").read_text(encoding="utf-8"))
    assert rep_json["summary"]["valid_px"] == H * W and len(rep_json["hotspots"]) == 1

    # Edge cases: all-zero, NaN/Inf RGB, Fortran-order RGB, uint16 RGB, empty image, shape mismatch, invalid config
    z0 = np.zeros((32, 32), dtype=np.float32)
    rep_z = find_unveiled_ink_hotspots(z0, z0, config=cfg)
    assert rep_z["hotspots"] == [] and rep_z["summary"]["top_score"] == 0.0
    nan_rgb = np.full((32, 32, 3), np.nan, dtype=np.float32)
    assert annotate_hotspots_rgb(nan_rgb, top_clean_list := [{"rank": 1, "bbox_xywh": [4, 4, 10, 10], "peak_gain": 0.5}]).shape == (32, 32, 3)
    f_order_rgb = np.asfortranarray(np.full((32, 32, 3), 120, dtype=np.uint8))
    assert annotate_hotspots_rgb(f_order_rgb, top_clean_list).shape == (32, 32, 3)
    u16_gray = np.full((32, 32), 32768, dtype=np.uint16)
    ann_u16 = annotate_hotspots_rgb(u16_gray, [])
    assert abs(int(ann_u16[0, 0, 0]) - 128) <= 1
    assert annotate_hotspots_rgb(np.zeros((0, 0, 3), dtype=np.uint8), top_clean_list).shape == (0, 0, 3)
    with pytest.raises(ValueError, match="Shape mismatch"):
        render_ink_diff_rgb(z0, np.zeros((32, 33), dtype=np.float32))
    with pytest.raises(ValueError):
        InkDiffConfig(gain_thr=1.2)
    with pytest.raises(ValueError):
        InkDiffConfig(voxel_um=-1.0)


def test_layer_separator_overlay_predict_cube_and_cli_self_test(tmp_path: Path) -> None:
    """Verify 3D layer separator overlay, predict_cube edge cases, load_atlas_aff18 errors, and CLI error/happy paths."""
    from vesuvius_surface_toolkit import (
        load_atlas_aff18,
        predict_cube,
        render_layer_overlay_rgb,
        resolve_layer_separator_lib,
    )
    from vesuvius_surface_toolkit.layer_separator_3d import main as sep_main

    # 1. Deterministic overlay rendering + NaN/constant CT + float +inf label safety + validation
    lbl = np.zeros((24, 24), dtype=np.int32)
    lbl[2:8, 2:22] = 1
    lbl[14:20, 2:22] = 2
    ct_nan = np.full((24, 24), 120.0, dtype=np.float32)
    ct_nan[0, 0] = np.nan
    ov = render_layer_overlay_rgb(lbl, ct_nan, alpha=0.6)
    assert ov.shape == (24, 24, 3) and ov.dtype == np.uint8
    assert not np.array_equal(ov[5, 10], ov[17, 10])
    lbl_inf = lbl.astype(np.float32)
    lbl_inf[0, 1] = np.inf
    ov_inf = render_layer_overlay_rgb(lbl_inf, ct_nan)
    assert ov_inf.shape == (24, 24, 3) and ov_inf.dtype == np.uint8
    ov_no_ct = render_layer_overlay_rgb(lbl)
    assert ov_no_ct.shape == (24, 24, 3) and tuple(ov_no_ct[0, 0]) == (18, 20, 24)
    with pytest.raises(ValueError):
        render_layer_overlay_rgb(lbl, np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        render_layer_overlay_rgb(lbl, alpha=1.5)

    # 2. predict_cube input validation + uint16 auto-scale + dark int + empty cube + device mismatch + eval restore
    class _DummyAff18(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.last_input_max = 0.0

        def forward(self, x):
            if x.is_floating_point() and x.numel() > 0:
                mx = float(x.max().item())
                mn = float(x.min().item())
                if 0.0 <= mn and mx <= 1.0001 and mx > 0.0:
                    raise ValueError(f"Detected [0..1] float CT input (max={mx:.4f})!")
            self.last_input_dtype = x.dtype
            self.last_input_max = float(x.max().item())
            b, _, z, h, w = x.shape
            band = torch.zeros((b, 1, z, h, w), dtype=torch.float32, device=x.device)
            norm = torch.zeros((b, 3, z, h, w), dtype=torch.float32, device=x.device)
            norm[:, 0] = 1.0
            aff = torch.zeros((b, 18, z, h, w), dtype=torch.float32, device=x.device)
            off = torch.zeros((b, 3, z, h, w), dtype=torch.float32, device=x.device)
            return band, norm, aff, off

    dummy_model = _DummyAff18()
    dummy_model.train()
    band_p, norm_p, aff_p, off_p = predict_cube(dummy_model, np.full((8, 16, 16), 128, dtype=np.uint8), amp=False)
    assert dummy_model.training is True  # training flag cleanly restored
    assert dummy_model.last_input_dtype == torch.uint8
    assert band_p.shape == (8, 16, 16) and band_p.dtype == np.float32
    assert norm_p.shape == (3, 8, 16, 16)
    assert aff_p is not None and aff_p.shape == (18, 8, 16, 16)
    assert off_p is not None and off_p.shape == (3, 8, 16, 16)
    assert np.allclose(band_p, 0.5, atol=1e-5)

    # uint16 [0..65535] auto-scales to uint8 [0..255], and dark uint16 (200->1) / int32 (max=1) stay uint8 & never trip [0..1] float guard
    predict_cube(dummy_model, np.full((8, 16, 16), 65535, dtype=np.uint16), amp=False)
    assert dummy_model.last_input_dtype == torch.uint8 and dummy_model.last_input_max == pytest.approx(255.0, abs=1e-4)
    predict_cube(dummy_model, np.full((8, 16, 16), 200, dtype=np.uint16), amp=False)
    assert dummy_model.last_input_dtype == torch.uint8 and dummy_model.last_input_max == pytest.approx(1.0, abs=1e-4)
    predict_cube(dummy_model, np.ones((8, 16, 16), dtype=np.int32), amp=False)
    assert dummy_model.last_input_dtype == torch.uint8 and dummy_model.last_input_max == pytest.approx(1.0, abs=1e-4)

    with pytest.raises(ValueError, match="non-empty"):
        predict_cube(dummy_model, np.zeros((0, 8, 8), dtype=np.uint8), amp=False)
    with pytest.raises(ValueError, match="divisible by 8"):
        predict_cube(dummy_model, np.full((10, 16, 16), 128, dtype=np.uint8), amp=False)
    with pytest.raises(ValueError, match=r"\[0\.\.1\]"):
        predict_cube(dummy_model, np.full((8, 16, 16), 0.5, dtype=np.float32), amp=False)
    with pytest.raises(ValueError, match="does not match model device"):
        predict_cube(dummy_model, np.full((8, 16, 16), 128, dtype=np.uint8), device="meta", amp=False)

    # 3. Clean actionable errors for missing checkpoint / missing library / CLI validation
    with pytest.raises(FileNotFoundError):
        load_atlas_aff18(tmp_path / "does_not_exist.safetensors", atlas_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        resolve_layer_separator_lib(tmp_path / "missing_lib.so")

    with pytest.raises(SystemExit):
        sep_main(["--npz", str(tmp_path / "x.npz")])  # missing --out-dir
    with pytest.raises(SystemExit):
        sep_main(["--npz", str(tmp_path / "x.npz"), "--checkpoint", str(tmp_path / "m.pt"), "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        sep_main(["--npz", str(tmp_path / "x.npz"), "--band-thr", "999", "--out-dir", str(tmp_path)])

    # 4. CLI --self-test returns 0 cleanly
    assert sep_main(["--self-test"]) == 0

    # 5. Test CLI --npz happy path and missing-key error against compiled C++17 library
    try:
        lib_p = resolve_layer_separator_lib()
    except FileNotFoundError:
        if os.environ.get("CI"):
            pytest.fail("CI requires compiled csrc/liblayer_separator_3d.{so,dylib,dll} for CLI --npz test")
        return

    bad_npz = tmp_path / "bad.npz"
    np.savez(str(bad_npz), only_band=np.zeros((4, 8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected key 'band'"):
        sep_main(["--npz", str(bad_npz), "--lib", str(lib_p), "--out-dir", str(tmp_path / "bad_out")])

    good_npz = tmp_path / "good.npz"
    band = np.full((8, 16, 16), 0.9, dtype=np.float32)
    aff = np.full((18, 8, 16, 16), 0.9, dtype=np.float32)
    aff[2, 3, :, :] = 0.02
    aff[5, 2:4, :, :] = 0.02
    np.savez(str(good_npz), band=band, aff18=aff, ct=np.full((8, 16, 16), 140, dtype=np.uint8))
    out_dir = tmp_path / "cli_out"
    assert sep_main(["--npz", str(good_npz), "--lib", str(lib_p), "--min-voxels", "20", "--out-dir", str(out_dir)]) == 0
    assert (out_dir / "labels_3d.tif").is_file()
    assert (out_dir / "mid_slice_overlay.png").is_file()
    assert (out_dir / "summary.json").is_file()


def test_sheet_unroller_isometric_tifxyz_and_pr2686_roundtrip(tmp_path: Path) -> None:
    """Verify zero-warp 1:1 isometric unrolling, torn-sheet non-stretching, micron scaling, and PR #2686 .tifxyz parity."""
    import tifffile
    from vesuvius_surface_toolkit import (
        UnrollConfig,
        check_pr2686_scale_guard,
        export_labels_to_tifxyz,
        extract_slice_centerline,
    )
    from vesuvius_surface_toolkit.sheet_unroller import main as unroll_main

    # 1. UnrollConfig physical-micron scaling & validation
    c4 = UnrollConfig(voxel_um=4.0, min_arc_um=160.0, max_gap_um=200.0)
    c8 = UnrollConfig(voxel_um=8.0, min_arc_um=160.0, max_gap_um=200.0)
    assert c4.min_arc_vx == pytest.approx(2.0 * c8.min_arc_vx, rel=1e-5)
    assert c4.max_gap_vx == pytest.approx(2.0 * c8.max_gap_vx, rel=1e-5)
    with pytest.raises(ValueError):
        UnrollConfig(voxel_um=-1.0)
    with pytest.raises(ValueError):
        UnrollConfig(origin_zyx=(0.0, float("nan"), 0.0))
    with pytest.raises(ValueError):
        UnrollConfig(origin_zyx="123")  # type: ignore[arg-type]
    # NumPy real scalars accepted cleanly
    c_np = UnrollConfig(origin_zyx=(np.float32(10.0), np.int64(20), 30.0))
    assert float(c_np.origin_zyx[0]) == pytest.approx(10.0)

    # 2. Thick 5-px horizontal strip: medial-axis centerline MUST stay dead-center (y=12.0, not edge y=10.0!)
    thick_m = np.zeros((32, 64), dtype=bool)
    thick_m[10:15, 6:58] = True
    xy_thick, hp_thick = extract_slice_centerline(thick_m)
    assert xy_thick is not None and not hp_thick
    mid_x = (xy_thick[:, 0] >= 12.0) & (xy_thick[:, 0] <= 50.0)
    assert float(np.abs(xy_thick[mid_x, 1] - 12.0).mean()) < 0.25

    # Clean curved C-wrap (180-deg turn, single layer) must NOT false-positive as hairpin
    c_mask = np.zeros((64, 64), dtype=bool)
    ang = np.linspace(0.0, math.pi, 180)
    cy = np.rint(32.0 + 18.0 * np.sin(ang)).astype(np.int32)
    cx = np.rint(32.0 + 18.0 * np.cos(ang)).astype(np.int32)
    for yv, xv in zip(cy, cx):
        c_mask[yv - 1 : yv + 2, xv - 1 : xv + 2] = True
    xy_c, hp_c = extract_slice_centerline(c_mask)
    assert xy_c is not None and not hp_c
    assert extract_slice_centerline(np.zeros((16, 16), dtype=bool)) == (None, False)

    # 3. Synthetic 2-sheet curved 3D volume (uint16 labels): sheet 1 intact, sheet 2 torn on one quadrant
    Z, H, W = 24, 52, 84
    lab = np.zeros((Z, H, W), dtype=np.uint16)
    xs = np.arange(8, 76)
    y1 = np.rint(14.0 + 3.0 * np.sin(xs / 14.0)).astype(np.int32)
    y2 = np.rint(33.0 + 3.0 * np.sin(xs / 14.0)).astype(np.int32)
    for z in range(Z):
        for x, yy1, yy2 in zip(xs, y1, y2):
            lab[z, yy1 - 2 : yy1 + 3, x] = 1
            if z < 16 or x < 42:
                lab[z, yy2 - 2 : yy2 + 3, x] = 2

    cfg = UnrollConfig(voxel_um=9.032, dz_step=1, grid_step=4, min_slices=8, min_arc_um=180.0, origin_zyx=(100.0, 200.0, 300.0))
    out_dir = tmp_path / "unrolled"
    exported = export_labels_to_tifxyz(lab, out_dir, config=cfg)
    assert len(exported) == 2
    by_id = {e["sheet_id"]: e for e in exported}
    assert by_id[1]["coverage_pct"] >= 90.0
    assert by_id[2]["coverage_pct"] < by_id[1]["coverage_pct"] - 10.0  # torn quadrant preserved as blank, not stretched!
    assert (out_dir / "sheets_manifest.json").is_file()

    # Every exported .tifxyz passes fix_airgaps' PR #2686 scale guard and honors global origin_zyx!
    for e in exported:
        tdir = Path(e["tifxyz_dir"])
        guard = check_pr2686_scale_guard(tdir)
        assert guard["pr2686_pass"], f"PR #2686 guard failed: {guard}"
        z_tif = tifffile.imread(tdir / "z.tif")
        valid_z = z_tif[z_tif >= 0.0]
        assert float(valid_z.min()) >= 100.0

    # 4. dz_step=4 exact zero-phase-shift Z-interpolation + slanted sheet PR #2686 + NaN/Inf curve resilience
    from vesuvius_surface_toolkit import unroll_sheet_isometric, write_tifxyz

    curves_slanted = {
        k: np.column_stack([np.linspace(10.0, 60.0, 51, dtype=np.float32), np.full(51, 20.0 + 4.0 * k, dtype=np.float32)])
        for k in range(10)
    }
    curves_slanted[99] = np.array([[np.nan, np.inf], [1.0, 2.0]], dtype=np.float32)  # out-of-range + NaN/Inf ignored
    curves_slanted[0][25] = [np.nan, np.nan]  # single NaN vertex filtered cleanly
    cfg_dz4 = UnrollConfig(voxel_um=9.0, dz_step=4, grid_step=4, min_slices=8, min_arc_um=150.0)
    xn, yn, zn, vn, _ = unroll_sheet_isometric(curves_slanted, 10, config=cfg_dz4)
    assert xn.shape[0] == (10 - 1) * 4 + 1  # exact (n_z - 1)*dz_step + 1
    assert np.allclose(yn[0::4, 20], [20.0 + 4.0 * k for k in range(10)], atol=1e-4)  # zero Z phase shift!
    slanted_dir = write_tifxyz(tmp_path / "slanted.tifxyz", xn, yn, zn, vn, grid_step=4)
    assert check_pr2686_scale_guard(slanted_dir)["pr2686_pass"]  # slanted 45-deg sheet still passes PR #2686!

    # Outlier tip resilience + Inf-safe write_tifxyz (zero RuntimeWarnings under -W error::RuntimeWarning)
    curves_tip = {
        k: np.column_stack([np.linspace(10.0, 60.0, 51, dtype=np.float32), np.full(51, 20.0, dtype=np.float32)])
        for k in range(10)
    }
    curves_tip[3][0] = [58.0, 20.0]  # single misprojected start tip must NOT drop the slice!
    xt, yt, zt, vt, _ = unroll_sheet_isometric(curves_tip, 10, config=UnrollConfig(voxel_um=9.0, dz_step=1, min_slices=8, min_arc_um=150.0))
    assert float(vt[3].mean()) > 0.85
    xt_inf = xt.copy()
    vt_inf = vt.copy()
    xt_inf[0, :8] = np.inf
    vt_inf[0, :8] = False
    inf_dir = write_tifxyz(tmp_path / "inf_safe.tifxyz", xt_inf, yt, zt, vt_inf, grid_step=4)
    assert check_pr2686_scale_guard(inf_dir)["pr2686_pass"]

    # Degenerate grid_step >= dim and float labels rejected cleanly
    with pytest.raises(ValueError, match="too small"):
        write_tifxyz(tmp_path / "tiny.tifxyz", xn[:3, :3], yn[:3, :3], zn[:3, :3], vn[:3, :3], grid_step=4)
    with pytest.raises(ValueError, match="integer dtype"):
        export_labels_to_tifxyz(lab.astype(np.float32), tmp_path / "float_out")

    # 5. CLI happy path (.tif + .npy) + --self-test + missing/bad-arg errors
    lbl_tif = tmp_path / "labels.tif"
    tifffile.imwrite(str(lbl_tif), lab)
    cli_out = tmp_path / "cli_unroll"
    assert unroll_main(["--labels", str(lbl_tif), "--out-dir", str(cli_out), "--grid-step", "4"]) == 0
    assert (cli_out / "sheets_manifest.json").is_file()
    assert unroll_main(["--self-test"]) == 0
    with pytest.raises(SystemExit):
        unroll_main(["--labels", str(tmp_path / "missing_file"), "--out-dir", str(cli_out)])
    with pytest.raises(SystemExit):
        unroll_main(["--labels", str(lbl_tif)])  # missing --out-dir
    with pytest.raises(SystemExit):
        unroll_main(["--labels", str(lbl_tif), "--out-dir", str(cli_out), "--grid-step", "0"])


def test_fix_airgaps_opposite_wrap_cliff_guard_and_slope_smoothing() -> None:
    """Regression test for Scroll 1 anti-smudge fixes:
    1. Off-sheet pixel whose true wrap dipped past +max_off must NOT teleport to opposite -wrap.
    2. True physical holes (b_stack == 0) must still remain 0.0.
    3. smooth_dz_slope_limited preserves gentle ramps while flattening jagged vertical cliffs.
    """
    from vesuvius_surface_toolkit import smooth_dz_slope_limited

    D, H, W = 17, 128, 128
    max_off = 8
    z = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)

    # Coherent drifted sheet at +5.5 vx, EXCEPT in a 16-px center pocket where the true sheet
    # dips past +max_off (only the opposite neighbor wrap at -6.0 vx is visible inside [-8, +8]).
    dip = np.hypot(yy - 64.0, xx - 64.0) <= 10.0
    b_stack = np.where(
        dip[None],
        0.90 * np.exp(-0.5 * ((z + 6.0) / 1.1) ** 2),
        0.90 * np.exp(-0.5 * ((z - 5.5) / 1.2) ** 2),
    ).astype(np.float32)
    # Add a true physical hole in the top-left corner (must stay 0.0, never filled!)
    b_stack[:, :12, :12] = 0.0

    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(b_stack, max_off=max_off, voxel_um=9.362)
    assert np.isfinite(dz_a).all()
    assert (dz_lo <= dz_a + 1e-5).all() and (dz_a <= dz_hi + 1e-5).all()
    # Center dip MUST inherit coherent +wrap (never teleporting to -6.0 vx!)
    assert float(dz_a[64, 64]) > 2.0, f"Opposite-wrap cliff teleport occurred: dz={float(dz_a[64, 64]):.2f}"
    # True physical hole stays strictly 0.0
    assert float(dz_a[2, 2]) == 0.0

    # Gentle ramp (slope = 0.05 <= 0.12) is 100% preserved by smooth_dz_slope_limited
    ramp = (0.05 * xx).astype(np.float32)
    ramp_sm = smooth_dz_slope_limited(ramp, max_slope=0.12, vx_per_px=1.0, n_iters=40)
    assert np.allclose(ramp_sm, ramp, atol=1e-5)
    # max_slope=0.0 is an exact no-op
    cliff = np.where(xx >= 64, 10.0, 0.0).astype(np.float32)
    assert np.array_equal(smooth_dz_slope_limited(cliff, max_slope=0.0), cliff)
    # Jagged 10-vx cliff has its max gradient reduced cleanly while respecting valid mask
    valid = np.ones((H, W), dtype=bool)
    valid[:8, :] = False
    cliff_sm = smooth_dz_slope_limited(cliff, valid=valid, max_slope=0.10, vx_per_px=1.0, n_iters=40)
    assert float(np.abs(np.diff(cliff_sm[64, :])).max()) < 0.8
    assert float(np.abs(cliff_sm[:8, :]).max()) == 0.0


def test_adversarial_blind_spots_airgaps_unroller_atlas_and_ink_diff(tmp_path: Path) -> None:
    """Regression suite covering adversarial blind spots missed by narrow synthetic tests:
    1. Benign single-sheet blister (-3.5 vx) with +1.0 vx on-sheet rim must NOT be falsely vetoed.
    2. upsample_tifxyz_to_native endpoint alignment (zero duplicated border pixels, exact 1.0 vx/px, NaN-safe).
    3. export_repaired_tifxyz sign-aligns fallback normals on inward-facing (nz=-1) meshes & clamps >= 0.
    4. sheet_unroller: no endpoint clamping wave, preserves both halves across 2D interior tear,
       exact max_gap_vx span, border-touching sheet medial axis, and linear Z-interpolation on close_z_slices.
    5. predict_cube big-endian >u2 & signed int16 scaling + [-1, 1] float guard; ink_diff uint16 {0, 255} & float overshoot.
    """
    import tifffile
    from vesuvius_surface_toolkit import (
        UnrollConfig,
        export_labels_to_tifxyz,
        extract_slice_centerline,
        load_ink_map,
        predict_cube,
        unroll_sheet_isometric,
    )
    from vesuvius_surface_toolkit.auto_enhance import export_repaired_tifxyz, upsample_tifxyz_to_native
    from vesuvius_surface_toolkit.ink_diff import _load_binary_mask

    # 1. Benign single-sheet blister with +1.0 vx on-sheet rim (P0-2)
    D, H, W = 17, 128, 128
    z = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)
    z_sheet = 1.0 - 4.5 * np.exp(-0.5 * (((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / (14.0**2)))
    b_blister = (0.90 * np.exp(-0.5 * ((z - z_sheet[None]) / 1.2) ** 2)).astype(np.float32)
    dz_b, _, _ = compute_non_valley_corridor(b_blister, max_off=8, voxel_um=9.362)
    assert float(dz_b[64, 64]) <= -2.5, f"Benign single-sheet blister was falsely vetoed: dz={float(dz_b[64, 64]):.2f}"

    # 2. Endpoint-aligned upsample_tifxyz_to_native (P0-3) + NaN hole safety
    gy, gx = np.indices((17, 17), dtype=np.float32)
    x_g, y_g, z_g = 100.0 + gx * 16.0, 200.0 + gy * 16.0, np.full_like(gx, 50.0)
    ok_g = np.ones((17, 17), dtype=bool)
    x_g[0, 0] = np.nan
    ok_g[0, 0] = False
    nx_g, ny_g, nz_g = np.zeros_like(gx), np.zeros_like(gx), np.ones_like(gx)
    xn, yn, zn, _, _, _, okn, eff = upsample_tifxyz_to_native(x_g, y_g, z_g, nx_g, ny_g, nz_g, ok_g)
    assert xn.shape == (257, 257) and abs(eff - 1.0) < 1e-4
    # Interior row 128 must step by exact 1.000 vx/px with zero flat duplicated edge pixels
    diffs_x = np.diff(xn[128, :])
    assert float(diffs_x.min()) > 0.99 and float(diffs_x.max()) < 1.01, f"Border clamp/stretch: {diffs_x[:10]}"

    # 3. Inward-facing mesh (nz=-1) with a missing normal vertex must NOT spike in +Z (P0-4)
    src_dir = tmp_path / "inward_src.tifxyz"
    dst_dir = tmp_path / "inward_dst.tifxyz"
    src_dir.mkdir()
    gx2, gy2 = np.meshgrid(np.arange(16, dtype=np.float32) * 10.0 + 10.0, np.arange(16, dtype=np.float32) * 10.0 + 10.0)
    z2 = np.full_like(gx2, 500.0)
    nz2 = np.full_like(gx2, -1.0)
    nz2[8, 8] = 0.0  # missing normal on valid interior vertex
    tifffile.imwrite(src_dir / "x.tif", gx2)
    tifffile.imwrite(src_dir / "y.tif", gy2)
    tifffile.imwrite(src_dir / "z.tif", z2)
    tifffile.imwrite(src_dir / "nx.tif", np.zeros_like(gx2))
    tifffile.imwrite(src_dir / "ny.tif", np.zeros_like(gx2))
    tifffile.imwrite(src_dir / "nz.tif", nz2)
    (src_dir / "meta.json").write_text('{"scale": [0.1, 0.1]}', encoding="utf-8")
    export_repaired_tifxyz(src_dir, dst_dir, np.full((16, 16), 5.0, dtype=np.float32), {"verdict": "TEST"})
    z_rep = tifffile.imread(dst_dir / "z.tif")
    assert abs(float(z_rep[8, 8]) - 495.0) < 0.25, f"Inward fallback normal spiked wrong way: z={float(z_rep[8, 8])}"

    # 4a. sheet_unroller: shifting slice past best_k must NOT create cascading stretch wave (P0-1)
    curves = {}
    for k in range(10):
        xs = np.linspace(10.0, 70.0, 61, dtype=np.float32)
        curves[k] = np.column_stack([xs, np.full_like(xs, 30.0)])
    for k in range(10, 20):
        xs = np.linspace(35.0, 90.0, 56, dtype=np.float32)
        curves[k] = np.column_stack([xs, np.full_like(xs, 30.0)])
    xn_u, yn_u, zn_u, vn_u, _ = unroll_sheet_isometric(curves, 20, config=UnrollConfig(dz_step=1, min_slices=4))
    du_u = np.diff(xn_u, axis=1)
    oku_u = vn_u[:, :-1] & vn_u[:, 1:]
    assert float(np.abs(du_u[oku_u]).max()) < 2.0, f"Endpoint clamp stretch wave: max du={float(np.abs(du_u[oku_u]).max())}"

    # 4b. sheet_unroller: 3D-reunited sheet with interior 2D tear preserves BOTH halves (P0-2)
    lab = np.zeros((16, 40, 80), dtype=np.int32)
    lab[:, 18:22, 6:74] = 1
    lab[:8, 18:22, 36:44] = 0  # interior 8-px 2D tear on top 8 slices
    exported = export_labels_to_tifxyz(lab, tmp_path / "tear_out", config=UnrollConfig(dz_step=1, grid_step=1, max_gap_um=40.0))
    assert len(exported) == 1
    x_tear = tifffile.imread(Path(exported[0]["tifxyz_dir"]) / "x.tif")
    # Row 0 (torn slice) must recover BOTH left (<25) and right (>55) halves!
    row0 = x_tear[0]
    row0_ok = row0[row0 >= 0.0]
    assert float(row0_ok.min()) < 15.0 and float(row0_ok.max()) > 60.0, f"Dropped torn half: [{row0_ok.min()}, {row0_ok.max()}]"

    # 4c. sheet_unroller: border-touching sheet at y=0..4 keeps true medial axis ~y=2.0 (P1-8)
    m_border = np.zeros((32, 64), dtype=bool)
    m_border[0:5, 8:56] = True
    xy_b, _ = extract_slice_centerline(m_border)
    assert xy_b is not None and 1.2 <= float(xy_b[:, 1].mean()) <= 2.8, f"Border sheet slammed onto y=0: {xy_b[:, 1].mean()}"

    # 4d. sheet_unroller: close_z_slices linearly interpolates slanted Z dropouts (P1-6)
    slanted = {}
    for k in range(12):
        if k in (5, 6):
            continue
        xs = np.linspace(10.0, 60.0, 51, dtype=np.float32)
        slanted[k] = np.column_stack([xs, np.full_like(xs, 10.0 + 2.0 * k, dtype=np.float32)])
    _, yn_s, _, vn_s, _ = unroll_sheet_isometric(slanted, 12, config=UnrollConfig(dz_step=1, close_z_slices=2))
    assert vn_s[5, 25] and vn_s[6, 25]
    assert abs(float(yn_s[5, 25]) - 20.0) < 0.5 and abs(float(yn_s[6, 25]) - 22.0) < 0.5

    # 5a. predict_cube: big-endian >u2 & signed int16 scale cleanly (no 255 clip); [-1, 1] float rejected (P0-4)
    import torch

    seen_means: list[float] = []

    class _PassThroughModel(torch.nn.Module):
        def forward(self, x):
            seen_means.append(float(x.float().mean().item()))
            B, _, Zc, Hc, Wc = x.shape
            return torch.zeros((B, 1, Zc, Hc, Wc)), torch.zeros((B, 3, Zc, Hc, Wc)), None, None

    dummy = _PassThroughModel()
    be_u2 = np.full((8, 8, 8), 32768, dtype=">u2")
    predict_cube(dummy, be_u2, amp=False)
    assert 125.0 <= seen_means[-1] <= 130.0, f"Big-endian >u2 saturated: {seen_means[-1]}"
    s16 = np.full((8, 8, 8), 0, dtype=np.int16)
    s16[0, 0, 0] = -32768
    s16[0, 0, 1] = 32767
    predict_cube(dummy, s16, amp=False)
    assert 125.0 <= seen_means[-1] <= 130.0, f"Signed int16 clipped: {seen_means[-1]}"
    neg_f = np.linspace(-0.5, 0.5, 8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8)
    with pytest.raises(ValueError, match="normalized float"):
        predict_cube(dummy, neg_f, amp=False)

    # 5b. ink_diff: uint16 {0, 255} mask & uint8 label mask {0, 1, 2} & float 255.05 overshoot (P0-5)
    m_u16 = tmp_path / "mask_u16.npy"
    np.save(m_u16, np.array([[0, 255], [255, 0]], dtype=np.uint16))
    assert int(_load_binary_mask(m_u16).sum()) == 2
    m_lbl = tmp_path / "mask_lbl.npy"
    np.save(m_lbl, np.array([[0, 1], [2, 3]], dtype=np.uint8))
    assert int(_load_binary_mask(m_lbl).sum()) == 3
    f_over = tmp_path / "ink_over.npy"
    np.save(f_over, np.array([[0.0, 200.0], [255.05, 128.0]], dtype=np.float32))
    ink_o = load_ink_map(f_over)
    assert float(ink_o[0, 1]) > 0.75, f"Float [0..255.05] crushed by 65535: {ink_o}"

    # 5c. _is_safetensors_file detects extensionless HF cache blobs (hf_hub_download symlink resolution)
    from vesuvius_surface_toolkit.models.atlas_plus import _is_safetensors_file

    blob_p = tmp_path / "595a31eee3783f5404a488bae23700c8e1f32d42"
    hdr = b'{"__metadata__":{}}'
    blob_p.write_bytes(len(hdr).to_bytes(8, "little") + hdr)
    assert _is_safetensors_file(blob_p, blob_p) is True
    pt_p = tmp_path / "weights.pt"
    pt_p.write_bytes(b"PK\x03\x04dummyzip")
    assert _is_safetensors_file(pt_p, pt_p) is False


def test_audit_p0_p1_p2_regressions(tmp_path: Path) -> None:
    """Regression suite covering every verified P0/P1/P2 finding from external adversarial audit:
    1. P0-1: load_atlas_aff18 skips 2.6 GB base download when checkpoint carries full backbone weights.
    2. P0-2: README air-gap Python snippet runs cleanly with CorridorConfig + smooth_dz_slope_limited.
    3. P0-3 & P1-7: export_repaired_tifxyz exact endpoint-aligned inverse mapping for uv_step=4 & narrow pockets.
    4. P1-6: smooth_dz_slope_limited does NOT leak across thin 2-px cracks.
    5. P1-8: UnrollConfig(scroll_center_xy=...) enforces consistent orientation across all 4 quadrants.
    6. P1-11: predict_volume_tiled runs Hann-blended overlapping tiles with hemisphere-aligned normals.
    7. P1-12: predict_cube preserves wide int32/uint32 and non-negative int16 > 255 dynamic ranges.
    8. P2: load_ink_map float outlier (1.6) does not divide map by 255; PR #2686 scale guard uses +-10%.
    """
    import tifffile
    from vesuvius_surface_toolkit import (
        UnrollConfig,
        load_atlas_aff18,
        predict_volume_tiled,
        smooth_dz_slope_limited,
        unroll_sheet_isometric,
    )
    from vesuvius_surface_toolkit.auto_enhance import export_repaired_tifxyz, upsample_tifxyz_to_native
    from vesuvius_surface_toolkit.models.atlas_plus import predict_cube

    # 1. P0-1: Full checkpoint skips AtlasMiniH() (2.6 GB DINOvol base download)
    mock_atlas = tmp_path / "mock_atlas"
    mock_atlas.mkdir()
    (mock_atlas / "model.py").write_text(
        """
import torch
from torch import nn
BACKBONE = {"dummy": True}
def standardise(ct):
    return ct.float()
class _BB(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Conv3d(1, 1, 1)])
    def forward_features(self, x):
        return {"x_norm_patchtokens": x, "embed_skips": [x, x, x]}
def build_backbone(cfg):
    return _BB()
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.band = nn.Conv3d(1, 1, 1)
class AtlasMiniH(nn.Module):
    def __init__(self, **kw):
        raise RuntimeError("Should NOT download 2.6 GB base backbone when loading a full checkpoint!")
""",
        encoding="utf-8",
    )
    # Build a shell via load_base_weights=False, save its exact state_dict, and reload via load_atlas_aff18
    from vesuvius_surface_toolkit.models.atlas_plus import AtlasMiniHPlus

    m_init = AtlasMiniHPlus(mock_atlas, use_aff=False, use_off=False, load_base_weights=False)
    ckpt_pt = tmp_path / "full_mock.pt"
    torch.save(m_init.state_dict(), ckpt_pt)
    m_loaded = load_atlas_aff18(ckpt_pt, atlas_dir=mock_atlas, device="cpu", use_aff=False, use_off=False, strict=True)
    assert any(k.startswith("base.backbone.blocks.0.") for k in m_loaded.state_dict())

    # 2. P0-2: README air-gap Python snippet executes cleanly without AttributeError
    z_ax = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    band_stack = np.broadcast_to(np.exp(-0.5 * (z_ax / 1.4) ** 2), (17, 32, 32)).astype(np.float32).copy()
    ct_stack = np.clip(40.0 + 160.0 * band_stack, 0, 255).astype(np.uint8)
    cfg = CorridorConfig(max_off=8, valley_thr=0.20, voxel_um=7.91, max_slope=0.10)
    dz_atlas, dz_lo, dz_hi = compute_non_valley_corridor(band_stack, config=cfg)
    dz_raw, _ = g3_hv_corridor_refine(ct_stack, dz_atlas, dz_lo, dz_hi, config=cfg)
    dz_final = smooth_dz_slope_limited(dz_raw, config=cfg, vx_per_px=1.0)
    assert dz_final.shape == (32, 32) and np.isfinite(dz_final).all()

    # 3a. P0-3: export_repaired_tifxyz with uv_step=4 on 100-column grid (zero stretch shift!)
    src_uv = tmp_path / "uv_step_src.tifxyz"
    dst_uv = tmp_path / "uv_step_dst.tifxyz"
    src_uv.mkdir()
    gx = np.tile(np.arange(100, dtype=np.float32) * 16.0, (10, 1))
    gy = np.tile((np.arange(10, dtype=np.float32) * 16.0)[:, None], (1, 100))
    gz = np.full_like(gx, 100.0)
    tifffile.imwrite(src_uv / "x.tif", gx)
    tifffile.imwrite(src_uv / "y.tif", gy)
    tifffile.imwrite(src_uv / "z.tif", gz)
    tifffile.imwrite(src_uv / "nx.tif", np.zeros_like(gx))
    tifffile.imwrite(src_uv / "ny.tif", np.zeros_like(gx))
    tifffile.imwrite(src_uv / "nz.tif", np.ones_like(gx))
    (src_uv / "meta.json").write_text('{"scale": [0.0625, 0.0625]}', encoding="utf-8")
    x_sub = gx[::4, ::4]
    y_sub = gy[::4, ::4]
    z_sub = gz[::4, ::4]
    ok_sub = np.ones_like(x_sub, dtype=bool)
    xn, _, _, _, _, _, _, _ = upsample_tifxyz_to_native(
        x_sub, y_sub, z_sub, np.zeros_like(x_sub), np.zeros_like(x_sub), np.ones_like(x_sub), ok_sub
    )
    export_repaired_tifxyz(src_uv, dst_uv, xn, {"verdict": "TEST"}, uv_step=4)
    z_out = tifffile.imread(dst_uv / "z.tif")
    dz_applied = z_out[0] - 100.0
    assert abs(float(dz_applied[96]) - 1536.0) < 0.05, f"uv_step=4 node 96 shifted: {dz_applied[96]}"
    assert abs(float(dz_applied[50]) - 800.0) < 0.05, f"uv_step=4 node 50 shifted: {dz_applied[50]}"

    # 3b. P1-7: 17x17 grid at 16 vx -> narrow 7-px pocket centered on node 8 preserves full dz=8, linear ramp zero edge shift
    src_np = tmp_path / "narrow_src.tifxyz"
    dst_np = tmp_path / "narrow_dst.tifxyz"
    src_np.mkdir()
    gx17, gy17 = np.meshgrid(np.arange(17, dtype=np.float32) * 16.0, np.arange(17, dtype=np.float32) * 16.0)
    gz17 = np.full_like(gx17, 100.0)
    tifffile.imwrite(src_np / "x.tif", gx17)
    tifffile.imwrite(src_np / "y.tif", gy17)
    tifffile.imwrite(src_np / "z.tif", gz17)
    tifffile.imwrite(src_np / "nx.tif", np.zeros_like(gx17))
    tifffile.imwrite(src_np / "ny.tif", np.zeros_like(gx17))
    tifffile.imwrite(src_np / "nz.tif", np.ones_like(gx17))
    (src_np / "meta.json").write_text('{"scale": [0.0625, 0.0625]}', encoding="utf-8")
    dz_nat = np.zeros((257, 257), dtype=np.float32)
    dz_nat[125:132, 125:132] = 8.0  # 7x7 px pocket centered on node (8, 8) -> native (128, 128)
    export_repaired_tifxyz(src_np, dst_np, dz_nat, {"verdict": "TEST"})
    z_np = tifffile.imread(dst_np / "z.tif")
    assert abs(float(z_np[8, 8] - 100.0) - 8.0) < 1e-4, f"Narrow pocket halved: {z_np[8, 8] - 100.0}"
    ramp_nat = np.broadcast_to(np.arange(257, dtype=np.float32)[None, :], (257, 257)).copy()
    dst_rmp = tmp_path / "ramp_dst.tifxyz"
    export_repaired_tifxyz(src_np, dst_rmp, ramp_nat, {"verdict": "TEST"})
    z_rmp = tifffile.imread(dst_rmp / "z.tif")
    assert abs(float(z_rmp[0, 0] - 100.0) - 0.0) < 1e-4 and abs(float(z_rmp[0, 16] - 100.0) - 256.0) < 1e-4

    # 4. P1-6: smooth_dz_slope_limited must NOT leak across a 2-px invalid crack
    dz_crack = np.zeros((64, 64), dtype=np.float32)
    dz_crack[:, 33:] = 8.0
    v_crack = np.ones((64, 64), dtype=bool)
    v_crack[:, 31:33] = False  # 2-px invalid column separating 0 and 8 plateaus
    sm_crack = smooth_dz_slope_limited(dz_crack, valid=v_crack, max_slope=0.10, vx_per_px=1.0, n_iters=40)
    assert float(np.abs(sm_crack[:, :31]).max()) == 0.0, f"Crack leaked left: {np.abs(sm_crack[:, :31]).max()}"
    assert float(np.abs(sm_crack[:, 33:] - 8.0).max()) == 0.0, f"Crack leaked right: {np.abs(sm_crack[:, 33:] - 8.0).max()}"

    # 5. P1-8: scroll_center_xy enforces consistent outward normal across all 4 circular quadrants
    cx, cy, rad = 100.0, 100.0, 50.0
    quad_dots = []
    for th0, th1 in [(0.2, 1.3), (1.8, 2.9), (3.4, 4.5), (5.0, 6.1)]:
        ths = np.linspace(th0, th1, 60, dtype=np.float32)
        arc = np.column_stack([cx + rad * np.cos(ths), cy + rad * np.sin(ths)]).astype(np.float32)
        curves = {k: [arc] for k in range(10)}
        xn_q, yn_q, zn_q, vn_q, _ = unroll_sheet_isometric(
            curves, 10, config=UnrollConfig(min_slices=4, min_arc_um=50.0, scroll_center_xy=(cx, cy))
        )
        mid_r, mid_c = xn_q.shape[0] // 2, xn_q.shape[1] // 2
        du = np.array([xn_q[mid_r, mid_c + 1] - xn_q[mid_r, mid_c], yn_q[mid_r, mid_c + 1] - yn_q[mid_r, mid_c], zn_q[mid_r, mid_c + 1] - zn_q[mid_r, mid_c]])
        dv = np.array([xn_q[mid_r + 1, mid_c] - xn_q[mid_r, mid_c], yn_q[mid_r + 1, mid_c] - yn_q[mid_r, mid_c], zn_q[mid_r + 1, mid_c] - zn_q[mid_r, mid_c]])
        outward = np.array([xn_q[mid_r, mid_c] - cx, yn_q[mid_r, mid_c] - cy, 0.0])
        outward /= np.linalg.norm(outward)
        quad_dots.append(float(np.dot(np.cross(du, dv), outward)))
    assert all(d > 0.5 for d in quad_dots), f"Quadrant mirror flip detected: {quad_dots}"

    # 6 & 7. P1-11 & P1-12: predict_volume_tiled + wide integer CT dynamic range preservation
    seen_ranges: list[tuple[float, float]] = []

    class _TileDummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            seen_ranges.append((float(x.min().item()), float(x.max().item())))
            b, _, z, h, w = x.shape
            band = torch.zeros((b, 1, z, h, w), dtype=torch.float32)
            # Flip normal sign on odd calls to verify hemisphere-aligned blending never cancels!
            sign = 1.0 if (self.calls % 2 == 1) else -1.0
            norm = torch.zeros((b, 3, z, h, w), dtype=torch.float32)
            norm[:, 2] = sign
            aff = torch.zeros((b, 18, z, h, w), dtype=torch.float32)
            off = torch.zeros((b, 3, z, h, w), dtype=torch.float32)
            return band, norm, aff, off

    td = _TileDummy()
    # int32 carrying uint16 range [100..40000] must NOT clip to 255
    vol_i32 = np.linspace(100, 40000, 8 * 8 * 8, dtype=np.int32).reshape(8, 8, 8)
    predict_cube(td, vol_i32, amp=False)
    assert seen_ranges[-1][1] > 39000.0, f"int32 clipped: {seen_ranges[-1]}"
    # non-negative int16 with max=300 must NOT crush to max=2
    vol_i16 = np.linspace(0, 300, 8 * 8 * 8, dtype=np.int16).reshape(8, 8, 8)
    predict_cube(td, vol_i16, amp=False)
    assert seen_ranges[-1][1] > 290.0, f"int16 max=300 crushed: {seen_ranges[-1]}"

    # Tiled inference across 24x24x24 with tile_size=16, stride=8 (including float32 CT with a dim [0..0.9] tile!)
    td.calls = 0
    fvol = np.full((24, 24, 24), 120.0, dtype=np.float32)
    fvol[:16, :16, :16] = np.linspace(0.0, 0.9, 16 * 16 * 16, dtype=np.float32).reshape(16, 16, 16)
    bp, nm, af, of = predict_volume_tiled(td, fvol, tile_size=16, stride=8, amp=False)
    assert td.calls == 8 and bp.shape == (24, 24, 24) and af is not None and af.shape == (18, 24, 24, 24)
    assert float(np.abs(nm[2]).min()) > 0.99, "Hemisphere normal cancellation in predict_volume_tiled!"

    # 8. P2: load_ink_map single 1.6 float outlier does not divide map by 255, while sparse 0.4% float [0..255] DOES scale!
    f_out = tmp_path / "ink_outlier.npy"
    arr_out = np.full((32, 32), 0.75, dtype=np.float32)
    arr_out[0, 0] = 1.6
    np.save(f_out, arr_out)
    loaded_out = load_ink_map(f_out)
    assert float(np.median(loaded_out)) == pytest.approx(0.75, abs=1e-4)

    f_sparse = tmp_path / "ink_sparse255.npy"
    arr_sp = np.zeros((32, 32), dtype=np.float32)
    arr_sp[0, :4] = 200.0  # ~0.4% pixels at 200.0 in [0..255] float map
    np.save(f_sparse, arr_sp)
    loaded_sp = load_ink_map(f_sparse)
    assert float(loaded_sp[0, 0]) == pytest.approx(200.0 / 255.0, abs=1e-3)

    # 12% scale mismatch must fail default +-10% PR #2686 guard
    bad_sc = tmp_path / "scale12.tifxyz"
    bad_sc.mkdir()
    gx_s, gy_s = np.meshgrid(np.arange(8, dtype=np.float32) * 11.2, np.arange(8, dtype=np.float32) * 11.2)
    tifffile.imwrite(bad_sc / "x.tif", gx_s)
    tifffile.imwrite(bad_sc / "y.tif", gy_s)
    tifffile.imwrite(bad_sc / "z.tif", np.full_like(gx_s, 10.0))
    (bad_sc / "meta.json").write_text('{"scale": [0.1, 0.1]}', encoding="utf-8")
    assert check_pr2686_scale_guard(bad_sc)["pr2686_pass"] is False


def test_train_aff18_and_eval_cubes_reproducibility(tmp_path: Path) -> None:
    """Verify MIT training pipeline (`train_aff18`) and CREMI foreground ARI/VOI evaluator (`eval_cubes`)."""
    from vesuvius_surface_toolkit.eval_cubes import compute_foreground_ari_voi, segment_band_cc_3d
    from vesuvius_surface_toolkit.train_aff18 import (
        AtlasAff18Dataset,
        compute_multitask_loss,
        discover_cube_records,
        save_safetensors_state,
    )

    # 1. Exact ARI / VOI identities on synthetic two-sheet 3D cube
    gt = np.full((12, 12, 12), -1, dtype=np.int32)
    gt[:, 2:5, :] = 0
    gt[:, 7:10, :] = 1
    assert compute_foreground_ari_voi(gt, np.where(gt >= 0, gt + 1, 0))["ari"] == 1.0
    m_merge = compute_foreground_ari_voi(gt, np.where(gt >= 0, 1, 0))
    assert m_merge["voi_split"] == 0.0 and abs(m_merge["voi_merge"] - math.log(2.0)) < 1e-4
    pr_split = np.where(gt >= 0, gt + 1, 0)
    pr_split[:, 2:5, 6:] = 3
    m_split = compute_foreground_ari_voi(gt, pr_split)
    assert m_split["voi_merge"] == 0.0 and m_split["voi_split"] > 0.3
    cc = segment_band_cc_3d((gt >= 0).astype(np.float32), band_thr=0.5, min_voxels=10)
    assert compute_foreground_ari_voi(gt, cc)["ari"] == 1.0

    # 2. Training dataset discovery, augmentation, multi-task loss backward, and safetensors save
    Z, Y, X = 16, 16, 16
    ct = np.full((Z, Y, X), 120, dtype=np.uint8)
    tgt = np.zeros((Z, Y, X), dtype=np.uint8)
    tgt[:, 4:7, :] = 255
    tgt[:, 10:13, :] = 255
    code = np.full((Z, Y, X), 3, dtype=np.uint8)
    code[:, 4:7, :] = 1
    code[:, 7:10, :] = 2
    code[:, 10:13, :] = 1
    nid = np.full((Z, Y, X), -1, dtype=np.int16)
    nid[:, 4:7, :] = 0
    nid[:, 10:13, :] = 1
    normal = np.zeros((3, Z, Y, X), dtype=np.int8)
    normal[1, :, 4:13, :] = 127
    off = np.zeros((3, Z, Y, X), dtype=np.int16)
    for k in range(3):
        np.savez_compressed(tmp_path / f"cube_{k}.npz", ct=ct, target=tgt, code=code, normal=normal, nid=nid, center_off=off)

    tr, va = discover_cube_records(tmp_path)
    assert len(tr) == 2 and len(va) == 1
    ds = AtlasAff18Dataset(tr, augment=True, scale_lowsnr=False, seed=7)
    c_t, t_t, cd_t, n_t, nid_t, o_t = ds[0]
    assert c_t.shape == (Z, Y, X) and n_t.shape == (3, Z, Y, X)

    b_log = torch.randn(1, 1, Z, Y, X, requires_grad=True)
    n_pr = torch.nn.functional.normalize(torch.randn(1, 3, Z, Y, X), dim=1).requires_grad_(True)
    aff_log = torch.randn(1, len(AFF_OFFSETS), Z, Y, X, requires_grad=True)
    off_pr = torch.randn(1, 3, Z, Y, X, requires_grad=True)
    loss = compute_multitask_loss(b_log, n_pr, aff_log, off_pr, t_t[None], cd_t[None], n_t[None], nid_t[None], o_t[None])
    loss.backward()
    assert torch.isfinite(loss) and aff_log.grad is not None and float(aff_log.grad.abs().sum().item()) > 0.0

    st_p = tmp_path / "trained.safetensors"
    save_safetensors_state({"aff_head.weight": torch.ones(18, 32, 1, 1, 1)}, st_p)
    assert st_p.is_file() and st_p.stat().st_size > 16


def test_fix_airgaps_backported_corridor_mask_ckpt_bounds_and_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify corridor-projected smoothing, mask.tif preservation, partial/full ckpt checks, 64^3 OOB guard, and export-faithful audit."""
    import json
    from types import SimpleNamespace
    import tifffile
    from torch import nn
    from vesuvius_surface_toolkit import auto_enhance as ae

    # 1. Corridor-projected slope diffusion keeps 100% of initially on-band pixels on-sheet
    D, H, W = 17, 64, 64
    max_off = 8
    z = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)
    pocket = (np.abs(yy - 32.0) <= 10.0) & (np.abs(xx - 32.0) <= 10.0)
    b_stack = np.exp(-0.5 * ((z - np.where(pocket, 4.0, 0.0)[None]) / 1.1) ** 2).astype(np.float32)
    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(b_stack, max_off=max_off, valley_thr=0.20, vx_per_px=1.0)
    vol_st = np.clip(20.0 + 200.0 * b_stack, 0, 255).astype(np.uint8)
    dz_ref, _ = g3_hv_corridor_refine(vol_st, dz_a, dz_lo, dz_hi, max_off=max_off, vx_per_px=1.0)
    dz_sm = ae.smooth_dz_slope_limited(dz_ref, b_stack.max(axis=0) >= 0.20, max_slope=0.10, vx_per_px=1.0, dz_lo=dz_lo, dz_hi=dz_hi)
    assert (dz_sm >= dz_lo - 1e-5).all() and (dz_sm <= dz_hi + 1e-5).all()
    k_sm = np.clip(np.rint(dz_sm + max_off).astype(np.int32), 0, D - 1)
    y_i, x_i = np.indices((H, W))
    assert int(((b_stack[max_off] >= 0.20) & (b_stack[k_sm, y_i, x_i] < 0.20)).sum()) == 0

    # 2. mask.tif hidden-XYZ preservation, active-only bbox, vol_bounds_l0 OOB clamping, & uv_step trailing freeze
    src = tmp_path / "masked_src"
    dst = tmp_path / "masked_dst"
    src.mkdir()
    gy, gx = np.indices((12, 12), dtype=np.float32)
    z_m = np.full_like(gx, 30.0)
    z_m[1, 1] = 90.0  # hidden valid coord excluded by mask.tif
    x_m = 10.0 + gx * 4.0
    y_m = 10.0 + gy * 4.0
    x_m[0, 0], y_m[0, 0], z_m[0, 0] = -1.0, -1.0, -1.0  # true invalid hole
    tifffile.imwrite(src / "x.tif", x_m)
    tifffile.imwrite(src / "y.tif", y_m)
    tifffile.imwrite(src / "z.tif", z_m)
    m = np.full((12, 12), 255, dtype=np.uint8)
    m[:3, :3] = 0
    tifffile.imwrite(src / "mask.tif", m)
    (src / "meta.json").write_text('{"scale": [0.25, 0.25], "bbox": [[0, 0, 0], [100, 100, 100]]}', encoding="utf-8")
    ae.export_repaired_tifxyz(src, dst, np.full((12, 12), 4.0, dtype=np.float32), {"verdict": "OK"}, vol_bounds_l0=(63.0, 63.0, 63.0))
    m_out = tifffile.imread(dst / "mask.tif")
    z_out = tifffile.imread(dst / "z.tif")
    meta_out = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
    assert (m_out[:3, :3] == 0).all() and (m_out[3:, 3:] == 255).all()
    assert float(z_out[0, 0]) == -1.0
    assert float(z_out[1, 1]) == pytest.approx(90.0, abs=1e-4)
    assert float(z_out[0, 2]) == pytest.approx(30.0, abs=1e-4)
    assert float(z_out[3:, 3:].max()) <= 63.0
    assert meta_out["bbox"][1][2] <= 63.0
    # Unsampled trailing row 7 and col 7 under uv_step=2 stay frozen at 0.0
    dz_s = ae._sample_native_to_stored(np.full((13, 13), 4.0, dtype=np.float32), 8, 8, uv_step=2)
    assert np.allclose(dz_s[7, :], 0.0) and np.allclose(dz_s[:, 7], 0.0) and np.allclose(dz_s[:7, :7], 4.0)

    # 3. Partial & full-backbone _load_atlas_checkpoint guards
    calls = {"n": 0}

    class _BB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])

    class _Dec(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.band = nn.Linear(2, 2)

    class _Mini(nn.Module):
        def __init__(self, grad_checkpointing: bool = False) -> None:
            super().__init__()
            calls["n"] += 1
            self.backbone = _BB()
            self.decoder = _Dec()

    fmod = SimpleNamespace(BACKBONE={}, build_backbone=lambda cfg: _BB(), Decoder=_Dec, AtlasMiniH=_Mini)
    ref = _Mini()
    calls["n"] = 0
    partial_sd = {k: v + 1.0 for k, v in ref.state_dict().items() if k.startswith("decoder.") or k.startswith("backbone.blocks.1.")}
    p_part = tmp_path / "part.pt"
    torch.save(partial_sd, p_part)
    mod_p, is_p, _ = ae._load_atlas_checkpoint(fmod, str(p_part), torch.device("cpu"))
    assert not is_p and calls["n"] == 1 and torch.allclose(mod_p.decoder.band.weight, partial_sd["decoder.band.weight"])

    p_miss = tmp_path / "miss.pt"
    torch.save({k: v for k, v in partial_sd.items() if k != "decoder.band.bias"}, p_miss)
    with pytest.raises(RuntimeError, match="Missing required non-backbone keys"):
        ae._load_atlas_checkpoint(fmod, str(p_miss), torch.device("cpu"))

    calls["n"] = 0
    p_full = tmp_path / "full.pt"
    torch.save(ref.state_dict(), p_full)
    ae._load_atlas_checkpoint(fmod, str(p_full), torch.device("cpu"))
    assert calls["n"] == 0

    # 4. 64^3 Zarr + plane at z=90 fails with FAIL_NO_VOLUME_OVERLAP, exit 2, and does NOT export repaired_tifxyz
    zdir = tmp_path / "small64.zarr" / "0"
    zdir.mkdir(parents=True)
    vol64 = np.full((64, 64, 64), 20, dtype=np.uint8)
    (zdir / ".zarray").write_text(
        json.dumps({"chunks": [64, 64, 64], "compressor": None, "dtype": "|u1", "fill_value": 0, "filters": None, "order": "C", "shape": [64, 64, 64], "zarr_format": 2}),
        encoding="utf-8",
    )
    (zdir / "0.0.0").write_bytes(vol64.tobytes())
    atlas_dir = tmp_path / "stub_atlas"
    atlas_dir.mkdir()
    (atlas_dir / "model.py").write_text(
        "import torch\nfrom torch import nn\nclass AtlasMiniH(nn.Module):\n"
        "    @classmethod\n    def from_pretrained(cls): return cls()\n"
        "    def forward(self, ct): return ((ct.float()-100.0)/15.0).unsqueeze(1), torch.zeros((ct.shape[0],3,*ct.shape[1:]))\n",
        encoding="utf-8",
    )
    oob = tmp_path / "oob90"
    oob.mkdir()
    gy8, gx8 = np.indices((8, 8), dtype=np.float32)
    tifffile.imwrite(oob / "x.tif", 10.0 + gx8 * 4.0)
    tifffile.imwrite(oob / "y.tif", 10.0 + gy8 * 4.0)
    tifffile.imwrite(oob / "z.tif", np.full_like(gx8, 90.0))
    (oob / "meta.json").write_text('{"scale": [0.25, 0.25]}', encoding="utf-8")
    out_oob = tmp_path / "out_oob90"
    monkeypatch.setattr(
        "sys.argv",
        ["vesuvius-fix-airgaps", str(oob), "--zarr", str(tmp_path / "small64.zarr"), "--atlas-dir", str(atlas_dir), "--out-dir", str(out_oob), "--device", "cpu", "--fix"],
    )
    with pytest.raises(SystemExit) as ex:
        ae.main()
    assert ex.value.code == 2
    rep_oob = json.loads((out_oob / "same_sheet_report.json").read_text(encoding="utf-8"))
    assert rep_oob["verdict"] == "FAIL_NO_VOLUME_OVERLAP" and rep_oob["valid_vertex_pct"] == 0.0
    assert not (out_oob / "repaired_tifxyz").exists()

    # 5. Normalized hole blur (weak rim b=0.28 next to ~valid hole must NOT jump onto bright wrap at dz=+5)
    b_hole = np.zeros((17, 32, 32), dtype=np.float32)
    v_hole = np.ones((32, 32), dtype=bool)
    v_hole[:, :16] = False
    z_h = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    b_v = 0.28 * np.exp(-0.5 * (z_h / 1.1) ** 2) + 0.90 * np.exp(-0.5 * ((z_h - 5.0) / 1.1) ** 2)
    b_hole[:, v_hole] = np.broadcast_to(b_v, (17, 32, 32))[:, v_hole]
    dz_h, _, dz_hi_h = compute_non_valley_corridor(b_hole, max_off=8, valley_thr=0.20, vx_per_px=1.0, valid=v_hole)
    assert float(np.abs(dz_h[16, 16])) < 1.0 and float(dz_hi_h[16, 16]) < 2.5

    # 6. Fresh uuid / cleared area + BaseException fallback rollback & double-failure backup preservation
    (src / "meta.json").write_text('{"uuid": "src-old-uuid", "area": 123.4, "scale": [0.25, 0.25]}', encoding="utf-8")
    dst2 = tmp_path / "atomic_dst"
    ae.export_repaired_tifxyz(src, dst2, np.full((12, 12), 2.0, dtype=np.float32), {"verdict": "OK"})
    meta2 = json.loads((dst2 / "meta.json").read_text(encoding="utf-8"))
    assert meta2.get("uuid") and meta2["uuid"] != "src-old-uuid"
    assert "area" not in meta2 and meta2["auto_surface_enhancer"].get("source_uuid") == "src-old-uuid"
    mid_z = tifffile.imread(dst2 / "z.tif").copy()

    real_replace = ae.os.replace
    n_rep = {"n": 0}

    def _kb_on_second(a, b):
        n_rep["n"] += 1
        if n_rep["n"] == 2:
            raise KeyboardInterrupt("simulated interrupt")
        return real_replace(a, b)

    monkeypatch.setattr(ae, "_try_linux_atomic_exchange", lambda a, b: False)
    monkeypatch.setattr(ae.os, "replace", _kb_on_second)
    with pytest.raises(KeyboardInterrupt):
        ae.export_repaired_tifxyz(src, dst2, np.full((12, 12), 5.0, dtype=np.float32), {"verdict": "OK"})
    monkeypatch.undo()
    assert np.allclose(tifffile.imread(dst2 / "z.tif"), mid_z, atol=1e-5)

    def _fail_both(a, b):
        if Path(b) == dst2:
            raise OSError("simulated publish + restore failure")
        return real_replace(a, b)

    monkeypatch.setattr(ae, "_try_linux_atomic_exchange", lambda a, b: False)
    monkeypatch.setattr(ae.os, "replace", _fail_both)
    with pytest.raises(OSError):
        ae.export_repaired_tifxyz(src, dst2, np.full((12, 12), 5.0, dtype=np.float32), {"verdict": "OK"})
    monkeypatch.undo()
    baks = list(dst2.parent.glob(f".{dst2.name}_bak_*"))
    assert not dst2.exists() and len(baks) == 1 and (baks[0] / "prev" / "z.tif").is_file()

    # 7. Scale mismatch with --fix exits 2 and refuses to export repaired_tifxyz
    bad_sc = tmp_path / "bad_sc"
    bad_sc.mkdir()
    tifffile.imwrite(bad_sc / "x.tif", 10.0 + gx8 * 4.0)
    tifffile.imwrite(bad_sc / "y.tif", 10.0 + gy8 * 4.0)
    tifffile.imwrite(bad_sc / "z.tif", np.full_like(gx8, 30.0))
    (bad_sc / "meta.json").write_text('{"scale": [0.05, 0.05]}', encoding="utf-8")
    out_sc = tmp_path / "out_bad_sc"
    monkeypatch.setattr(
        "sys.argv",
        ["vesuvius-fix-airgaps", str(bad_sc), "--zarr", str(tmp_path / "small64.zarr"), "--atlas-dir", str(atlas_dir), "--out-dir", str(out_sc), "--device", "cpu", "--fix"],
    )
    with pytest.raises(SystemExit) as ex2:
        ae.main()
    assert ex2.value.code == 2
    assert not (out_sc / "repaired_tifxyz").exists()


def test_bicubic_hermite_parity_holes_lobe_and_tile_prob_cache_disk_spill(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify Hermite bicubic interpolation, hole handling, return_lobe=True, and disk-spilled _TileProbCache parity."""
    from vesuvius_surface_toolkit import auto_enhance as ae

    # 1. Cubic polynomial reproduction & hole isolation (no -1.0 bleed from invalid vertices)
    H, W = 8, 8
    rr, cc = np.indices((H, W), dtype=np.float32)
    x_g = 10.0 + 4.0 * cc + 0.05 * cc**2
    y_g = 20.0 + 4.0 * rr - 0.04 * rr**2
    z_g = 30.0 + 0.5 * cc - 0.3 * rr + 0.02 * rr * cc
    ok_g = np.ones((H, W), dtype=bool)
    rq, cq = np.meshgrid(
        np.linspace(0.0, float(H - 1), (H - 1) * 4 + 1, dtype=np.float32),
        np.linspace(0.0, float(W - 1), (W - 1) * 4 + 1, dtype=np.float32),
        indexing="ij",
    )
    xq, yq, zq, okq = ae._bicubic_hermite_sample_surface(x_g, y_g, z_g, ok_g, rq, cq)
    assert okq.all()
    # Bilinear surfaces are exact everywhere (including one-sided border cells); quadratics are exact on interior cells
    interior = (rq >= 1.0) & (rq <= float(H - 2)) & (cq >= 1.0) & (cq <= float(W - 2))
    assert np.allclose(xq[interior], (10.0 + 4.0 * cq + 0.05 * cq**2)[interior], atol=1e-3)
    assert np.allclose(yq[interior], (20.0 + 4.0 * rq - 0.04 * rq**2)[interior], atol=1e-3)
    assert np.allclose(zq, 30.0 + 0.5 * cq - 0.3 * rq + 0.02 * rq * cq, atol=1e-3)

    # Interior hole masks only incident cells and never bleeds -1.0 into valid cells
    ok_h = ok_g.copy()
    ok_h[3, 4] = False
    xh_in = np.where(ok_h, x_g, -1.0).astype(np.float32)
    yh_in = np.where(ok_h, y_g, -1.0).astype(np.float32)
    zh_in = np.where(ok_h, z_g, -1.0).astype(np.float32)
    xh, yh, zh, okh = ae._bicubic_hermite_sample_surface(xh_in, yh_in, zh_in, ok_h, rq, cq)
    assert not okh[3 * 4, 4 * 4]
    assert okh[0, 0] and okh[-1, -1]
    assert np.all(xh[okh] >= 9.0) and np.all(yh[okh] >= 19.0) and np.all(zh[okh] >= 25.0)

    # Optional C++ vc_reader parity check when vc_reader is installed
    try:
        from vc_reader import tifxyz as vc_tifxyz
        import tifffile
    except ImportError:
        vc_tifxyz = None
    if vc_tifxyz is not None:
        m_dir = tmp_path / "hermite_parity_mesh"
        m_dir.mkdir()
        tifffile.imwrite(m_dir / "x.tif", xh_in)
        tifffile.imwrite(m_dir / "y.tif", yh_in)
        tifffile.imwrite(m_dir / "z.tif", zh_in)
        tifffile.imwrite(m_dir / "mask.tif", np.where(ok_h, 255, 0).astype(np.uint8))
        (m_dir / "meta.json").write_text('{"scale": [0.25, 0.25]}', encoding="utf-8")
        surf = vc_tifxyz.read(m_dir)
        pts_cpp, ok_cpp = surf.points_at(rq, cq, interpolation="bicubic")
        both = okh & np.asarray(ok_cpp, dtype=bool)
        assert both.any()
        err = np.sqrt((xh[both] - pts_cpp[both, 0]) ** 2 + (yh[both] - pts_cpp[both, 1]) ** 2 + (zh[both] - pts_cpp[both, 2]) ** 2)
        assert float(err.max()) < 0.02, f"Hermite vs vc_reader max_err={float(err.max()):.4f} vx"

    # 2. compute_non_valley_corridor(return_lobe=True) invariants & backwards compatibility
    z_ax = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    b_stack = np.broadcast_to(np.exp(-0.5 * ((z_ax - 2.0) / 1.5) ** 2), (17, 32, 32)).astype(np.float32).copy()
    dz3, lo3, hi3 = compute_non_valley_corridor(b_stack, max_off=8)
    dz5, lo5, hi5, lob_lo, lob_hi = compute_non_valley_corridor(b_stack, max_off=8, return_lobe=True)
    assert np.array_equal(dz3, dz5) and np.array_equal(lo3, lo5) and np.array_equal(hi3, hi5)
    assert (lob_lo <= lo5 + 1e-5).all() and (hi5 <= lob_hi + 1e-5).all()
    assert (lob_lo <= 1e-5).all() and (lob_hi >= -1e-5).all()

    # 3. _TileProbCache disk spill at scale (64 tiles, ram_limit=16, max_open_mmaps=8) matches all-RAM and cleans temp dir
    rng = np.random.default_rng(42)
    tiles_scale = [rng.random((32, 32, 32), dtype=np.float32) for _ in range(64)]
    xq_c = np.linspace(2.0, 24 * 63 + 28.0, 128, dtype=np.float32)[None, :].repeat(32, axis=0)
    yq_c = np.linspace(2.0, 29.0, 32, dtype=np.float32)[:, None].repeat(128, axis=1)
    zq_c = np.full_like(xq_c, 15.5)
    m_c = np.ones((32, 128), dtype=bool)
    vol_sc = (32, 32, 24 * 63 + 32)
    spill_root = tmp_path / "spill_root"
    with ae._TileProbCache(ram_limit=64, side=32) as tc_ram, ae._TileProbCache(ram_limit=16, side=32, max_open_mmaps=8, spill_parent=spill_root) as tc_disk:
        for ti, arr in enumerate(tiles_scale):
            tc_ram.add(0, 0, 24 * ti, arr)
            tc_disk.add(0, 0, 24 * ti, arr)
        disk_dir = tc_disk.spill_dir
        assert disk_dir is not None and disk_dir.parent == spill_root and disk_dir.is_dir()
        assert tc_disk.spilled_tiles == 48 and tc_disk.spilled_bytes == 48 * 32 * 32 * 32
        assert len(list(disk_dir.glob("*.u8"))) == 48
        b_ram, c_ram = ae._sample_b_from_tile_cache(xq_c, yq_c, zq_c, m_c, 1.0, vol_sc, tc_ram, side=32, ray_m=2)
        b_disk, c_disk = ae._sample_b_from_tile_cache(xq_c, yq_c, zq_c, m_c, 1.0, vol_sc, tc_disk, side=32, ray_m=2)
        assert np.array_equal(c_ram, c_disk) and c_ram.all()
        assert np.allclose(b_ram, b_disk, atol=1e-5)  # RAM & disk both store exact uint8 -> bit-identical
        assert len(tc_disk._mmap_lru) <= 8
    assert not disk_dir.exists()

    # 4. Disk-space guard: warns once when free < 5 GiB, raises ENOSPC and cleans spill dir when free < 1 GiB
    import errno
    from types import SimpleNamespace

    monkeypatch.setattr(ae.shutil, "disk_usage", lambda p: SimpleNamespace(total=10 * 1024**3, used=7 * 1024**3, free=3 * 1024**3))
    with ae._TileProbCache(ram_limit=0, side=16, spill_parent=spill_root, disk_check_interval=1) as tc_warn:
        tc_warn.add(0, 0, 0, np.zeros((16, 16, 16), dtype=np.float32))
        tc_warn.add(0, 0, 16, np.zeros((16, 16, 16), dtype=np.float32))
    err_txt = capsys.readouterr().err
    assert err_txt.count("WARNING: low free disk space") == 1 and "--cache-dir" in err_txt

    monkeypatch.setattr(ae.shutil, "disk_usage", lambda p: SimpleNamespace(total=10 * 1024**3, used=95 * 1024**2, free=512 * 1024**2))
    spill_fail_dir: list[Path | None] = [None]
    with pytest.raises(OSError) as ex_enospc:
        with ae._TileProbCache(ram_limit=0, side=16, spill_parent=spill_root) as tc_enospc:
            try:
                tc_enospc.add(0, 0, 0, np.zeros((16, 16, 16), dtype=np.float32))
            finally:
                spill_fail_dir[0] = tc_enospc.spill_dir
    assert ex_enospc.value.errno == errno.ENOSPC
    assert spill_fail_dir[0] is not None and not spill_fail_dir[0].exists()


def test_damp_stored_offsets_scan_edge_oob_anti_overdamping_vcross_and_report_schema(tmp_path: Path, monkeypatch) -> None:
    """Exercise Phase 2 cascade OOB, strip parity, holes, chord valley guard, --uv-step, --zarr-level, and JSON schema."""
    import json
    import tifffile
    from vesuvius_surface_toolkit import auto_enhance as ae

    # 1. Phase 2 scan-edge OOB cascade test: zeroing one 4x4 block creates a NEW Hermite OOB overshoot next door!
    H_c, W_c = 6, 26
    rrc, ccc = np.indices((H_c, W_c), dtype=np.float32)
    x_c = 8.0 + ccc * 4.0
    y_c = 8.0 + rrc * 6.0
    z_c = np.full((H_c, W_c), 0.05, dtype=np.float32)
    ok_c = np.ones((H_c, W_c), dtype=bool)
    in_scan_c = np.ones((H_c, W_c), dtype=bool)
    # Initial dip at cell [2, 3] (col 1=+6, cols 2-3=0, cols 4..25=+6). Zeroing cols 1..4 drops col 4 to 0 while
    # col 5 stays +6, creating a new negative Hermite dip in cell [3, 4], cascading >= 10 zeroing passes!
    dz_casc = np.zeros((H_c, W_c), dtype=np.float32)
    dz_casc[:, 1] = 6.0
    dz_casc[:, 4:] = 6.0
    H_cn, W_cn = (H_c - 1) * 4 + 1, (W_c - 1) * 4 + 1
    rqc, cqc = np.meshgrid(
        np.linspace(0.0, float(H_c - 1), H_cn, dtype=np.float32),
        np.linspace(0.0, float(W_c - 1), W_cn, dtype=np.float32),
        indexing="ij",
    )
    _, _, z_pre_c, _ = ae._bicubic_hermite_sample_surface(x_c, y_c, z_c + dz_casc, ok_c, rqc, cqc)
    assert float(z_pre_c.min()) < 0.0, "Synthetic cascade must produce Hermite OOB overshoot < 0"
    b_flat_c = np.full((17, H_cn, W_cn), 0.85, dtype=np.float32)
    val_cn = np.ones((H_cn, W_cn), dtype=bool)
    # max_quality_iters=0, max_hard_iters=0 -> Phase 2 immediately zeroes cascading 4x4 blocks until clean!
    dz_hc, _, st_hc = ae._damp_stored_offsets(
        dz_casc,
        x_orig=x_c, y_orig=y_c, z_orig=z_c,
        nx_orig=np.zeros_like(x_c), ny_orig=np.zeros_like(x_c), nz_orig=np.ones_like(x_c),
        ok_orig=ok_c, in_scan_v=in_scan_c,
        nx_nat=np.zeros((H_cn, W_cn), dtype=np.float32),
        ny_nat=np.zeros((H_cn, W_cn), dtype=np.float32),
        nz_nat=np.ones((H_cn, W_cn), dtype=np.float32),
        b_stack=b_flat_c,
        lobe_lo=np.full((H_cn, W_cn), -8.0, dtype=np.float32),
        lobe_hi=np.full((H_cn, W_cn), 8.0, dtype=np.float32),
        valid=val_cn, max_off=8, valley_thr=0.20, level_scale=1.0,
        vol_max_l0=(63.0, 127.0, 127.0),
        max_quality_iters=0, max_hard_iters=0,
    )
    assert st_hc["hard_oob_iters"] >= 8, f"Expected multi-step Phase 2 cascade, got {st_hc['hard_oob_iters']} iters"
    assert st_hc["hard_bounds_clean"] is True and st_hc["residual_oob_violations"] == 0
    _, _, z_post_c, _ = ae._bicubic_hermite_sample_surface(x_c, y_c, np.clip(z_c + dz_hc, 0.0, 63.0), ok_c, rqc, cqc)
    assert float(z_post_c.min()) >= -1e-6, f"Post-Phase-2 cascade surface still OOB: min_z={float(z_post_c.min())}"

    # 2. Direct 3D chord valley-crossing guard: jumping across air valley (z=23) onto second sheet (z=26) is blocked
    H_o, W_o = 8, 8
    rr, cc = np.indices((H_o, W_o), dtype=np.float32)
    x_o = 8.0 + cc * 6.0
    y_o = 8.0 + rr * 6.0
    nx_o, ny_o, nz_o = np.zeros_like(x_o), np.zeros_like(x_o), np.ones_like(x_o)
    ok_o = np.ones((H_o, W_o), dtype=bool)
    in_scan_v = np.ones((H_o, W_o), dtype=bool)
    H_n, W_n = (H_o - 1) * 4 + 1, (W_o - 1) * 4 + 1
    b_flat = np.full((17, H_n, W_n), 0.85, dtype=np.float32)
    val_n = np.ones((H_n, W_n), dtype=bool)
    Z3, Y3, X3 = 48, 64, 64
    zz3 = np.arange(Z3, dtype=np.float32)[:, None, None]
    b_two = np.broadcast_to(
        np.maximum(np.exp(-0.5 * ((zz3 - 20.0) / 1.0) ** 2), np.exp(-0.5 * ((zz3 - 26.0) / 1.0) ** 2)),
        (Z3, Y3, X3),
    ).astype(np.float32).copy()
    z_two = np.full((H_o, W_o), 20.0, dtype=np.float32)
    dz_jump = np.full((H_o, W_o), 6.0, dtype=np.float32)
    with ae._TileProbCache(ram_limit=8, side=64) as tc_two:
        pad64 = np.zeros((64, 64, 64), dtype=np.float32)
        pad64[:Z3, :Y3, :X3] = b_two
        tc_two.add(0, 0, 0, pad64)
        dz_vc, _, st_vc = ae._damp_stored_offsets(
            dz_jump,
            x_orig=x_o, y_orig=y_o, z_orig=z_two,
            nx_orig=nx_o, ny_orig=ny_o, nz_orig=nz_o,
            ok_orig=ok_o, in_scan_v=in_scan_v,
            nx_nat=np.zeros((H_n, W_n), dtype=np.float32),
            ny_nat=np.zeros((H_n, W_n), dtype=np.float32),
            nz_nat=np.ones((H_n, W_n), dtype=np.float32),
            b_stack=b_flat,
            lobe_lo=np.full((H_n, W_n), -8.0, dtype=np.float32),
            lobe_hi=np.full((H_n, W_n), 8.0, dtype=np.float32),
            valid=val_n, max_off=8, valley_thr=0.20, level_scale=1.0,
            vol_max_l0=(float(Z3 - 1), float(Y3 - 1), float(X3 - 1)),
            tile_cache=tc_two, vol_shape=(Z3, Y3, X3), ray_m=4,
        )
    assert st_vc["direct_3d_checked"] is True and st_vc["residual_vcross_violations"] == 0
    assert float(dz_vc.max()) < 3.0, f"Chord valley guard failed to block wrap jump: max dz={float(dz_vc.max()):.2f}"

    # 3. Anti-overdamping + multi-strip 8x/cell bit-for-bit parity + interior hole handling inside damping
    H_p, W_p = 12, 12
    rp, cp = np.indices((H_p, W_p), dtype=np.float32)
    xp_o = 8.0 + cp * 10.0
    yp_o = 8.0 + rp * 10.0
    zp_o = np.full((H_p, W_p), 32.0, dtype=np.float32)
    vol_s = (64, 128, 128)
    zzv, yyv, xxv = np.indices(vol_s, dtype=np.float32)
    r2_p = ((xxv - 63.0) / 22.0) ** 2 + ((yyv - 63.0) / 22.0) ** 2
    z_sheet = 32.0 + 4.0 * np.exp(-0.5 * r2_p)
    b_pocket = np.exp(-0.5 * ((zzv - z_sheet) / 1.35) ** 2).astype(np.float32)
    b_pocket = np.maximum(b_pocket, 0.90 * np.exp(-0.5 * ((zzv - (z_sheet - 9.0)) / 1.1) ** 2)).astype(np.float32)
    pad128 = np.zeros((128, 128, 128), dtype=np.float32)
    pad128[:64, :128, :128] = b_pocket
    with ae._TileProbCache(ram_limit=8, side=128) as tc_pk:
        tc_pk.add(0, 0, 0, pad128)
        for side_eval, expect_subcell in ((111, False), (24, True)):
            rn_p, cn_p = np.meshgrid(
                np.linspace(0.0, float(H_p - 1), side_eval, dtype=np.float32),
                np.linspace(0.0, float(W_p - 1), side_eval, dtype=np.float32),
                indexing="ij",
            )
            xn_p, yn_p, zn_p, okn_p = ae._bicubic_hermite_sample_surface(xp_o, yp_o, zp_o, np.ones((H_p, W_p), dtype=bool), rn_p, cn_p)
            bs_pk = np.zeros((17, side_eval, side_eval), dtype=np.float32)
            for ki, off in enumerate(range(-8, 9)):
                bk, _ = ae._sample_b_from_tile_cache(xn_p, yn_p, zn_p + float(off), okn_p, 1.0, vol_s, tc_pk, side=128, ray_m=4)
                bs_pk[ki] = bk
            dz_a, _, _, lob_lo, lob_hi = compute_non_valley_corridor(bs_pk, max_off=8, valley_thr=0.20, vx_per_px=110.0 / (side_eval - 1), return_lobe=True)
            dz_st0 = ae._sample_native_to_stored(dz_a, H_p, W_p, 1)
            kw_pk = dict(
                x_orig=xp_o, y_orig=yp_o, z_orig=zp_o,
                nx_orig=np.zeros_like(xp_o), ny_orig=np.zeros_like(xp_o), nz_orig=np.ones_like(xp_o),
                ok_orig=np.ones((H_p, W_p), dtype=bool), in_scan_v=np.ones((H_p, W_p), dtype=bool),
                nx_nat=np.zeros((side_eval, side_eval), dtype=np.float32),
                ny_nat=np.zeros((side_eval, side_eval), dtype=np.float32),
                nz_nat=np.ones((side_eval, side_eval), dtype=np.float32),
                b_stack=bs_pk, lobe_lo=lob_lo, lobe_hi=lob_hi,
                valid=okn_p, max_off=8, valley_thr=0.20, level_scale=1.0,
                vol_max_l0=(63.0, 127.0, 127.0),
                tile_cache=tc_pk, vol_shape=vol_s, ray_m=4,
            )
            dz_st, dz_eff_1, st_pk = ae._damp_stored_offsets(dz_st0, **kw_pk)
            assert st_pk["subcell_checked"] is expect_subcell
            assert st_pk["subcell_steps_per_cell"] == (8 if expect_subcell else 0)
            assert st_pk["hard_bounds_clean"] is True and st_pk["residual_vcross_violations"] == 0
            assert st_pk["checked_sample_on20_drop_pct"] <= 0.5
            assert float(dz_st[5:7, 5:7].mean()) > 2.5, f"Over-damped pocket at side={side_eval}: center={float(dz_st[5:7, 5:7].mean()):.2f}"
            if expect_subcell:
                # Multi-strip 2D chunking (strip_max_samples=256 -> dozens of strips) must be bit-identical to 1 strip!
                dz_st_m, dz_eff_m, st_pk_m = ae._damp_stored_offsets(dz_st0, strip_max_samples=256, **kw_pk)
                assert np.array_equal(dz_st, dz_st_m) and np.array_equal(dz_eff_1, dz_eff_m) and st_pk == st_pk_m

            # Interior hole inside damping loop: no NaN/Inf, hole vertex stays 0.0, pocket still lifts cleanly
            ok_hole = np.ones((H_p, W_p), dtype=bool)
            ok_hole[2, 2] = False
            dz_st_h0 = np.where(ok_hole, dz_st0, 0.0).astype(np.float32)
            kw_hole = dict(kw_pk, x_orig=np.where(ok_hole, xp_o, -1.0).astype(np.float32), ok_orig=ok_hole, strip_max_samples=256)
            dz_st_h, _, st_hole = ae._damp_stored_offsets(dz_st_h0, **kw_hole)
            assert np.isfinite(dz_st_h).all() and float(dz_st_h[2, 2]) == 0.0
            assert st_hole["hard_bounds_clean"] is True and float(dz_st_h[5:7, 5:7].mean()) > 2.5

    # 4. End-to-end CLI tests: default, --uv-step 2, and --zarr-level 1 (2-level pyramid) + schema check
    zroot = tmp_path / "pk64.zarr"
    vol64 = np.clip(20.0 + 180.0 * np.exp(-0.5 * ((np.arange(64, dtype=np.float32)[:, None, None] - 34.0) / 1.5) ** 2), 0, 255).astype(np.uint8)
    vol64 = np.broadcast_to(vol64, (64, 64, 64)).copy()
    vol32 = vol64[::2, ::2, ::2].copy()
    for lvl, arr in (("0", vol64), ("1", vol32)):
        zdir = zroot / lvl
        zdir.mkdir(parents=True)
        sh = list(arr.shape)
        (zdir / ".zarray").write_text(
            json.dumps({"chunks": sh, "compressor": None, "dtype": "|u1", "fill_value": 0, "filters": None, "order": "C", "shape": sh, "zarr_format": 2}),
            encoding="utf-8",
        )
        (zdir / "0.0.0").write_bytes(arr.tobytes())
    atlas_dir = tmp_path / "stub_atlas_damp"
    atlas_dir.mkdir()
    (atlas_dir / "model.py").write_text(
        "import torch\nfrom torch import nn\nclass AtlasMiniH(nn.Module):\n"
        "    @classmethod\n    def from_pretrained(cls): return cls()\n"
        "    def forward(self, ct): return ((ct.float()-90.0)/20.0).unsqueeze(1), torch.zeros((ct.shape[0],3,*ct.shape[1:]))\n",
        encoding="utf-8",
    )
    m_in = tmp_path / "mesh_in"
    m_in.mkdir()
    tifffile.imwrite(m_in / "x.tif", 8.0 + cc * 6.0)
    tifffile.imwrite(m_in / "y.tif", 8.0 + rr * 6.0)
    tifffile.imwrite(m_in / "z.tif", np.full((H_o, W_o), 31.0, dtype=np.float32))
    (m_in / "meta.json").write_text('{"scale": [0.1666667, 0.1666667]}', encoding="utf-8")
    expected_keys = {
        "quality_iters", "hard_oob_iters", "hard_bounds_clean", "within_checked_limits",
        "subcell_checked", "subcell_steps_per_cell", "direct_3d_checked",
        "primary_checked_samples", "subcell_checked_samples", "checked_samples",
        "residual_lobe_violations", "residual_band_violations", "residual_vcross_violations",
        "residual_oob_violations", "residual_uncovered_violations",
        "checked_sample_on20_drop_pct", "checked_sample_vcross_pct",
    }
    for tag, extra_args, expect_sub in (
        ("default", [], True),
        ("uv2", ["--uv-step", "2"], True),
        ("lvl1", ["--zarr-level", "1"], True),
    ):
        out_d = tmp_path / f"out_{tag}"
        monkeypatch.setattr(
            "sys.argv",
            ["vesuvius-fix-airgaps", str(m_in), "--zarr", str(zroot), "--atlas-dir", str(atlas_dir), "--out-dir", str(out_d), "--device", "cpu", "--fix", *extra_args],
        )
        ae.main()
        rep = json.loads((out_d / "same_sheet_report.json").read_text(encoding="utf-8"))
        damp = rep["damping"]
        assert expected_keys.issubset(damp.keys())
        assert damp["direct_3d_checked"] is True and damp["hard_bounds_clean"] is True
        assert damp["residual_oob_violations"] == 0 and damp["subcell_checked"] is expect_sub
        if expect_sub:
            assert damp["subcell_steps_per_cell"] == 8 and damp["subcell_checked_samples"] > 0
        z_rep = tifffile.imread(out_d / "repaired_tifxyz" / "z.tif")
        assert float(np.median(z_rep)) > 32.5, f"CLI {tag} failed to lift sheet from 31->34: med z={float(np.median(z_rep)):.2f}"
