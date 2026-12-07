"""Pure-CPU unit tests for Clean-Aff18-Open v1.1 (MIT, zero external/private imports)."""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from vesuvius_surface_toolkit import (
    CLEAN_AFF18_OPEN_FILENAME,
    CLEAN_AFF18_OPEN_HF_REPO,
    CleanAff18OpenNet,
    load_clean_aff18_open,
    normalize_ct_for_clean_aff18,
    predict_crop,
    predict_volume,
    resolve_clean_aff18_checkpoint,
)
from vesuvius_surface_toolkit.models import clean_aff18_open as cao


def _tiny_model() -> CleanAff18OpenNet:
    torch.manual_seed(0)
    return CleanAff18OpenNet(
        decoder_dims=(16, 16, 16, 16),
        embed_dim=48,
        depth=1,
        num_heads=2,
        mlp_hidden=64,
    )


def test_predict_crop_shapes_bounds_and_unit_normals() -> None:
    """Verify predict_crop output shapes, [0, 1] bounds, and unit-norm 3D normals on aligned & non-aligned crops."""
    rng = np.random.default_rng(42)
    model = _tiny_model()
    model.train()

    # Exact multiple-of-8 crop
    ct_aligned = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    band, normals, aff18 = predict_crop(ct_aligned, model=model, amp=False)
    assert model.training is True  # training flag restored cleanly
    assert band.shape == (16, 16, 16) and band.dtype == np.float32
    assert normals.shape == (3, 16, 16, 16) and normals.dtype == np.float32
    assert aff18.shape == (18, 16, 16, 16) and aff18.dtype == np.float32
    assert np.isfinite(band).all() and np.isfinite(normals).all() and np.isfinite(aff18).all()
    assert float(band.min()) >= 0.0 and float(band.max()) <= 1.0
    assert float(aff18.min()) >= 0.0 and float(aff18.max()) <= 1.0
    norms = np.linalg.norm(normals, axis=0)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Non-unit normals: [{norms.min()}, {norms.max()}]"

    # Arbitrary non-multiple-of-8 crop + optional return_gap=True
    ct_odd = rng.integers(10, 240, size=(13, 18, 11), dtype=np.uint8)
    band2, normals2, aff18_2, gap2 = predict_crop(ct_odd, model=model, amp=False, return_gap=True)
    assert band2.shape == (13, 18, 11) and gap2.shape == (13, 18, 11)
    assert normals2.shape == (3, 13, 18, 11) and aff18_2.shape == (18, 13, 18, 11)
    assert float(gap2.min()) >= 0.0 and float(gap2.max()) <= 1.0
    assert np.allclose(np.linalg.norm(normals2, axis=0), 1.0, atol=1e-4)


def test_predict_volume_sliding_window_and_input_guards() -> None:
    """Verify Hann-blended sliding-window wrapper and strict uint8/float CT guards."""
    rng = np.random.default_rng(7)
    model = _tiny_model()

    ct_big = rng.integers(15, 235, size=(24, 24, 24), dtype=np.uint8)
    band, normals, aff18 = predict_volume(ct_big, model=model, tile_size=16, stride=8, amp=False)
    assert band.shape == (24, 24, 24) and normals.shape == (3, 24, 24, 24) and aff18.shape == (18, 24, 24, 24)
    assert float(band.min()) >= 0.0 and float(band.max()) <= 1.0
    assert float(aff18.min()) >= 0.0 and float(aff18.max()) <= 1.0
    assert np.allclose(np.linalg.norm(normals, axis=0), 1.0, atol=1e-4)

    # uint16 auto-scales cleanly; normalized [0..1] and [-1..1] floats raise ValueError
    ct_u16 = rng.integers(0, 65535, size=(8, 8, 8), dtype=np.uint16)
    b16, n16, a16 = predict_crop(ct_u16, model=model, amp=False)
    assert b16.shape == (8, 8, 8) and n16.shape == (3, 8, 8, 8) and a16.shape == (18, 8, 8, 8)

    with pytest.raises(ValueError, match="normalized float"):
        predict_crop(np.linspace(0.0, 1.0, 512, dtype=np.float32).reshape(8, 8, 8), model=model, amp=False)
    with pytest.raises(ValueError, match="normalized float"):
        predict_crop(np.linspace(-0.5, 0.5, 512, dtype=np.float32).reshape(8, 8, 8), model=model, amp=False)
    with pytest.raises(ValueError, match="Expected 3D"):
        predict_crop(np.zeros((16, 16), dtype=np.uint8), model=model, amp=False)
    with pytest.raises(ValueError, match="non-empty"):
        predict_crop(np.zeros((0, 8, 8), dtype=np.uint8), model=model, amp=False)
    with pytest.raises(ValueError, match="does not match model device"):
        predict_crop(np.full((8, 8, 8), 100, dtype=np.uint8), model=model, device="meta", amp=False)


def test_safetensors_offline_roundtrip_and_hf_autodownload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify strict=True safetensors roundtrip, HF_HUB_OFFLINE=1 load, and default HF auto-download wiring."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("CLEAN_AFF18_OPEN_CKPT", raising=False)
    cao._MODEL_CACHE.clear()

    # Build a full-size architecture state_dict on meta/CPU? Use small helper monkeypatch to keep CPU test <1s!
    # Verify exact default CleanAff18OpenNet construction & parameter count without allocating huge inputs
    full_model = CleanAff18OpenNet()
    n_params = sum(p.numel() for p in full_model.parameters())
    n_state_elems = sum(t.numel() for t in full_model.state_dict().values())
    assert n_params == 26_760_951
    assert n_state_elems == 26_761_031
    st_path = tmp_path / CLEAN_AFF18_OPEN_FILENAME
    save_file({k: v.detach().cpu().contiguous() for k, v in full_model.state_dict().items()}, str(st_path))

    # Offline strict=True load + bit-exact forward parity on 8^3 crop
    loaded = load_clean_aff18_open(st_path, device="cpu", strict=True)
    ct = np.full((8, 8, 8), 120, dtype=np.uint8)
    ct[2:6, 2:6, 2:6] = 200
    x = normalize_ct_for_clean_aff18(torch.from_numpy(ct))[None, None]
    full_model.eval()
    with torch.inference_mode():
        o1 = full_model(x)
        o2 = loaded(x)
    for k in ("band_logits", "gap_logits", "normal_raw", "aff_logits"):
        assert float((o1[k] - o2[k]).abs().max().item()) == 0.0

    # Verify CLEAN_AFF18_OPEN_CKPT env resolution
    monkeypatch.setenv("CLEAN_AFF18_OPEN_CKPT", str(st_path))
    assert resolve_clean_aff18_checkpoint() == st_path.resolve()
    monkeypatch.delenv("CLEAN_AFF18_OPEN_CKPT", raising=False)

    # Verify default HF auto-download targets larlyssa/vesuvius-clean-aff18-open + clean_aff18_open_v1_1.safetensors
    calls: list[tuple[str, str]] = []
    fake_hf = types.ModuleType("huggingface_hub")

    def _fake_download(*, repo_id: str, filename: str) -> str:
        calls.append((repo_id, filename))
        return str(st_path)

    fake_hf.hf_hub_download = _fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    resolved = resolve_clean_aff18_checkpoint()
    assert resolved == st_path.resolve()
    assert calls == [(CLEAN_AFF18_OPEN_HF_REPO, CLEAN_AFF18_OPEN_FILENAME)]
    assert CLEAN_AFF18_OPEN_HF_REPO == "larlyssa/vesuvius-clean-aff18-open"
    assert CLEAN_AFF18_OPEN_FILENAME == "clean_aff18_open_v1_1.safetensors"


def test_clean_aff18_open_zero_private_or_external_imports() -> None:
    """Enforce standalone MIT hygiene via strict import allowlist and zero stale dataset/path refs."""
    src_path = Path(cao.__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    allowed_imports = {
        "__future__",
        "argparse",
        "hashlib",
        "json",
        "math",
        "os",
        "pathlib",
        "typing",
        "numpy",
        "torch",
        "safetensors",
        "huggingface_hub",
        "matplotlib",
    }
    unexpected = imported - allowed_imports
    assert not unexpected, f"Unexpected external/private imports in clean_aff18_open.py: {unexpected}"

    # Verify zero stale legacy dataset docstrings/comments or absolute filesystem paths in source
    src_low = src_text.lower()
    cleaned = src_low.replace("provenance_atlas15k_pct", "")
    for forbidden_tok in ("atlas-15k", "atlas15k", "atlasminih", "c:\\", "/mnt/"):
        assert forbidden_tok not in cleaned, f"Forbidden token found in clean_aff18_open.py: {forbidden_tok}"


def test_save_preview_png_cpu(tmp_path: Path) -> None:
    """Verify 1-line save_preview_png sanity helper on CPU (3D volume and 2D slice) with lazy matplotlib import."""
    from vesuvius_surface_toolkit import save_preview_png

    rng = np.random.default_rng(11)
    ct = rng.integers(20, 220, size=(8, 32, 32), dtype=np.uint8)
    band = np.zeros((8, 32, 32), dtype=np.float32)
    band[:, 10:22, 6:26] = 0.9
    normals = np.zeros((3, 8, 32, 32), dtype=np.float32)
    normals[1] = 1.0

    out_png = tmp_path / "preview.png"
    res = save_preview_png(ct, band, normals, out_png, quiver_stride=6)
    assert res == out_png and out_png.is_file() and out_png.stat().st_size > 2000
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Also supports direct 2D slice input and validates out-of-range z_idx
    out_2d = tmp_path / "preview_2d.png"
    assert save_preview_png(ct[4], band[4], normals[:, 4], out_2d).is_file()
    with pytest.raises(ValueError, match="out of bounds"):
        save_preview_png(ct, band, normals, tmp_path / "bad.png", z_idx=99)


def test_clean_aff18_open_cli_self_test() -> None:
    assert cao.main(["--self-test"]) == 0


def test_builder_exclusion_guards() -> None:
    """Verify normalized scroll exclusions block GP2027 aliases, held-out scrolls, and forbidden lineages."""
    from vesuvius_surface_toolkit.training.build_clean_aff18_open import assert_cube_allowed, normalize_scroll_id

    assert normalize_scroll_id("PHerc172") == "PHerc0172"
    assert normalize_scroll_id("PHerc0172") == "PHerc0172"
    box = [0, 128, 0, 128, 0, 128]
    for blocked in ("PHerc172", "PHerc0172", "PHerc1667_GP2027", "PHerc0813", "PHerc0332", "PHercMAN5"):
        with pytest.raises(ValueError, match="BLOCKED"):
            assert_cube_allowed(blocked, box, [])
    assert_cube_allowed("PHerc1667", box, [], segment_id="pherc1667_two_faced")
    assert_cube_allowed("PHerc0009B", box, [], segment_id="20250510_pre_gp27")
