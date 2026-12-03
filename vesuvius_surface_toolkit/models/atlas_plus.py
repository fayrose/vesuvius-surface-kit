"""AtlasMiniHPlus: Pretrained AtlasMiniH + 18-ch 3D Same-Sheet Affinities & 3D Sheet-Center Offsets (MIT code).

Note on Weights Licensing:
  - This model architecture and loss code is MIT-licensed.
  - Pretrained weights fine-tuned on Qualzz20/ATLAS-15k (`atlas_aff18_flagship`) are released separately under
    CC BY-NC 4.0 with full attribution to Qualzz20/ATLAS-15k, Qualzz20/atlas-mini-h, and Vesuvius DINOvol.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# 18 Multi-Scale 3D Same-Sheet Affinity Offsets (dz, dy, dx):
# Short-range (r=1,2), Medium-range (r=4), and Crease/Inter-Sheet Pitch Long-Range (r=8).
AFF_OFFSETS: list[tuple[int, int, int]] = [
    # Short-range 3D (6)
    (0, 0, 1), (0, 1, 0), (1, 0, 0),
    (0, 0, 2), (0, 2, 0), (2, 0, 0),
    # Medium-range XY + diagonals + Z (6)
    (0, 0, 4), (0, 4, 0), (0, 3, 3), (0, 3, -3), (4, 0, 0), (2, 0, 3),
    # Crease / inter-sheet spanning long-range (6)
    (0, 0, 8), (0, 8, 0), (0, 6, 6), (0, 6, -6), (8, 0, 0), (0, 4, -7),
]


def load_atlas_mini_h_module(atlas_dir: Path):
    """Load Qualzz20/atlas-mini-h/model.py cleanly without polluting sys.modules['model']."""
    atlas_dir = Path(atlas_dir).expanduser().resolve()
    dinovol_dir = atlas_dir / "villa" / "dinovol"
    if dinovol_dir.is_dir() and str(dinovol_dir) not in sys.path:
        sys.path.insert(0, str(dinovol_dir))
    model_py = atlas_dir / "model.py"
    if not model_py.is_file():
        raise FileNotFoundError(
            f"atlas-mini-h/model.py not found at {model_py}. Pass atlas_dir=... (or --atlas-dir) or set ATLAS_MINI_H_DIR."
        )
    spec = importlib.util.spec_from_file_location("_atlas_mini_h_model", str(model_py))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AtlasMiniHPlus(nn.Module):
    """AtlasMiniH backbone/decoder + lightweight 18-ch 3D Same-Sheet Affinity & 3D Center-Offset heads."""

    def __init__(
        self,
        atlas_dir: Path,
        *,
        use_aff: bool = True,
        use_off: bool = True,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self._atlas_mod = load_atlas_mini_h_module(atlas_dir)
        self.base = self._atlas_mod.AtlasMiniH(grad_checkpointing=grad_checkpointing)
        self.use_aff = bool(use_aff)
        self.use_off = bool(use_off)
        c0 = 32
        if self.use_aff:
            self.aff_head = nn.Sequential(
                nn.Conv3d(c0, c0, 3, padding=1, bias=False),
                nn.GroupNorm(8, c0),
                nn.SiLU(),
                nn.Conv3d(c0, len(AFF_OFFSETS), 1),
            )
        if self.use_off:
            self.off_head = nn.Sequential(
                nn.Conv3d(c0, c0, 3, padding=1, bias=False),
                nn.GroupNorm(8, c0),
                nn.SiLU(),
                nn.Conv3d(c0, 3, 1),
            )

    def forward(self, ct: torch.Tensor):
        """Expects raw uint8/float32 CT in [0..255] (standardise() clamps std >= 1.0)."""
        if ct.is_floating_point() and ct.numel() > 0:
            mx = float(ct.max().item())
            mn = float(ct.min().item())
            if 0.0 <= mn and mx <= 1.0001 and mx > 0.0:
                raise ValueError(
                    f"Detected [0..1] float CT input (max={mx:.4f})! Pass raw uint8 [0..255] or float in [0..255] "
                    "because atlas-mini-h standardise() clamps std >= 1.0."
                )
        x_in = self._atlas_mod.standardise(ct)
        b, _, d, h, w = x_in.shape
        tuned = any(p.requires_grad for p in self.base.backbone.parameters())
        with torch.set_grad_enabled(tuned and torch.is_grad_enabled()):
            features = self.base.backbone.forward_features(x_in)
        tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
        skips = features["embed_skips"][:3]
        dec = self.base.decoder
        x = dec.bottom(dec.tokens(tokens))
        x = dec.block2(torch.cat((dec.up2(x), dec.skip2(skips[2])), 1))
        x = dec.block1(torch.cat((dec.up1(x), dec.skip1(skips[1])), 1))
        x = dec.block0(torch.cat((dec.up0(x), dec.skip0(skips[0]), x_in.to(x.dtype)), 1))
        x = dec.refine(x)
        band = dec.band(x).float()
        norm = F.normalize(dec.normal(x).float(), dim=1, eps=1e-6)
        aff = self.aff_head(x).float() if self.use_aff else None
        off = self.off_head(x).float() if self.use_off else None
        return band, norm, aff, off


def compute_affinity_loss(aff_logits: torch.Tensor, nid: torch.Tensor, neg_weight: float = 3.0) -> torch.Tensor:
    """Translation-invariant 18-ch 3D same-sheet affinity BCE loss directly from instance labels `nid`."""
    _, _, Z, Y, X = aff_logits.shape
    total_loss = aff_logits.sum() * 0.0
    n_active = 0
    for ch, (dz, dy, dx) in enumerate(AFF_OFFSETS):
        z0a, z1a = max(0, -dz), min(Z, Z - dz)
        y0a, y1a = max(0, -dy), min(Y, Y - dy)
        x0a, x1a = max(0, -dx), min(X, X - dx)
        if z1a <= z0a or y1a <= y0a or x1a <= x0a:
            continue
        na = nid[:, z0a:z1a, y0a:y1a, x0a:x1a]
        nb = nid[:, z0a + dz : z1a + dz, y0a + dy : y1a + dy, x0a + dx : x1a + dx]
        valid = (na >= 0) & (nb >= 0)
        if not valid.any():
            continue
        same = (na == nb).float()
        logits = aff_logits[:, ch, z0a:z1a, y0a:y1a, x0a:x1a]
        w = torch.where(same > 0.5, torch.ones_like(same), torch.full_like(same, neg_weight)) * valid.float()
        bce = F.binary_cross_entropy_with_logits(logits, same, reduction="none")
        total_loss = total_loss + (bce * w).sum() / w.sum().clamp(min=1.0)
        n_active += 1
    return total_loss / max(n_active, 1)


def _is_safetensors_file(raw_path: Path, resolved_path: Path) -> bool:
    """Detect safetensors checkpoints even when hf_hub_download returns a symlink to an extensionless blob."""
    if raw_path.suffix.lower() == ".safetensors" or resolved_path.suffix.lower() == ".safetensors":
        return True
    try:
        with open(resolved_path, "rb") as f:
            hdr = f.read(10)
        if len(hdr) >= 10:
            n = int.from_bytes(hdr[:8], "little")
            if 2 <= n <= 100_000_000 and hdr[8:9] == b"{":
                return True
    except OSError:
        pass
    return False


def load_atlas_aff18(
    checkpoint_path: str | Path,
    atlas_dir: str | Path | None = None,
    *,
    device: str | torch.device | None = None,
    use_aff: bool = True,
    use_off: bool = True,
    strict: bool = True,
) -> AtlasMiniHPlus:
    """Load `AtlasMiniHPlus` weights from a `.safetensors` or `.pt` checkpoint in eval mode.

    Args:
        checkpoint_path: Path to `atlas_aff18_flagship.safetensors` (recommended) or a PyTorch `.pt` checkpoint.
        atlas_dir: Path to a local clone of `Qualzz20/atlas-mini-h` (falls back to `ATLAS_MINI_H_DIR` env var).
        device: Target torch device (`None` auto-selects `"cuda"` if available else `"cpu"`).
        use_aff: Enable 18-channel 3D affinity head (default True).
        use_off: Enable 3-channel 3D sheet-center offset head (default True).
        strict: Enforce exact key match (`strict=True` verified with 0 missing / 0 unexpected keys).
    """
    raw_p = Path(checkpoint_path).expanduser()
    ckpt_p = raw_p.resolve()
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Atlas-Aff18 checkpoint not found at {ckpt_p}")

    if atlas_dir is None:
        env_dir = os.environ.get("ATLAS_MINI_H_DIR", "").strip()
        if not env_dir:
            raise FileNotFoundError(
                "atlas_dir not provided and ATLAS_MINI_H_DIR is unset. "
                "Clone https://huggingface.co/Qualzz20/atlas-mini-h and pass atlas_dir=... or set ATLAS_MINI_H_DIR."
            )
        atlas_p = Path(env_dir)
    else:
        atlas_p = Path(atlas_dir)

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if _is_safetensors_file(raw_p, ckpt_p):
        from safetensors.torch import load_file as load_safetensors

        sd = load_safetensors(str(ckpt_p), device="cpu")
    else:
        raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
        if isinstance(raw, dict):
            sd = raw.get("ema") or raw.get("model") or raw.get("state_dict") or raw
        else:
            raise ValueError(f"Unsupported checkpoint payload type {type(raw).__name__} at {ckpt_p}")

    # Auto-detect optional heads from checkpoint weights so checkpoints without off_head/aff_head load cleanly
    has_aff_keys = any(k.startswith("aff_head.") for k in sd)
    has_off_keys = any(k.startswith("off_head.") for k in sd)
    eff_use_aff = bool(use_aff) and has_aff_keys if strict else bool(use_aff)
    eff_use_off = bool(use_off) and has_off_keys if strict else bool(use_off)
    model = AtlasMiniHPlus(atlas_p, use_aff=eff_use_aff, use_off=eff_use_off)
    model.load_state_dict(sd, strict=bool(strict))
    model.to(dev)
    model.eval()
    return model


def predict_cube(
    model: AtlasMiniHPlus,
    ct_u8: np.ndarray,
    *,
    device: str | torch.device | None = None,
    amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Run `Atlas-Aff18` inference on a single `(Z, H, W)` raw `uint8 [0..255]` (or `uint16`, auto-scaled) CT cube.

    Returns:
        `(band_prob, norm_3d, aff18_prob, off_3d)` as float32 NumPy arrays with shapes
        `(Z, H, W)`, `(3, Z, H, W)`, `(18, Z, H, W)`, and `(3, Z, H, W)`.
    """
    arr = np.asarray(ct_u8)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (Z, H, W) CT volume, got shape {arr.shape}")
    Z, H, W = arr.shape
    if Z <= 0 or H <= 0 or W <= 0:
        raise ValueError(f"CT volume shape {(Z, H, W)} must be non-empty along all axes.")
    if (Z % 8 != 0) or (H % 8 != 0) or (W % 8 != 0):
        raise ValueError(
            f"CT volume shape {(Z, H, W)} must be divisible by 8 along all axes (e.g. 128x128x128)."
        )
    if arr.dtype.kind == "u" and arr.dtype.itemsize == 2:
        arr = np.clip(np.rint(arr.astype(np.float32) * (255.0 / 65535.0)), 0.0, 255.0).astype(np.uint8)
    elif arr.dtype.kind == "i" and arr.dtype.itemsize == 2:
        arr_f = arr.astype(np.float32)
        if float(arr_f.min()) < 0.0:
            arr_f = (arr_f + 32768.0) * (255.0 / 65535.0)
        elif float(arr_f.max()) > 255.0:
            arr_f = arr_f * (255.0 / 32767.0)
        arr = np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("CT volume contains NaN or Inf values.")
        mx = float(arr.max())
        mn = float(arr.min())
        if -1.0001 <= mn and mx <= 1.0001 and (mx - mn) > 0.0:
            raise ValueError(
                f"Detected normalized float CT input (range=[{mn:.4f}, {mx:.4f}])! Pass raw uint8 [0..255] or float in [0..255] "
                "because atlas-mini-h standardise() clamps std >= 1.0."
            )
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    try:
        model_dev = next(model.parameters()).device
    except StopIteration:
        model_dev = torch.device("cpu")

    if device is None:
        dev = model_dev
    else:
        dev = torch.device(device)
        if dev.type != model_dev.type or (dev.index is not None and model_dev.index is not None and dev.index != model_dev.index):
            raise ValueError(
                f"Requested device={dev} does not match model device={model_dev}. Move the model first via `model.to({str(dev)!r})`."
            )
        if dev.index is None and model_dev.index is not None:
            dev = model_dev

    x_np = np.ascontiguousarray(arr) if arr.dtype == np.uint8 else np.ascontiguousarray(arr, dtype=np.float32)
    x_t = torch.from_numpy(x_np)[None, None].to(dev)
    use_amp = bool(amp) and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    was_training = bool(model.training)
    model.eval()
    try:
        with torch.inference_mode():
            if use_amp:
                with torch.autocast("cuda", dtype=amp_dtype):
                    band_l, norm_t, aff_l, off_t = model(x_t)
            else:
                band_l, norm_t, aff_l, off_t = model(x_t)

            band_prob = torch.sigmoid(band_l)[0, 0].float().cpu().numpy()
            norm_3d = norm_t[0].float().cpu().numpy()
            aff18_prob = torch.sigmoid(aff_l)[0].float().cpu().numpy() if aff_l is not None else None
            off_3d = off_t[0].float().cpu().numpy() if off_t is not None else None
    finally:
        if was_training:
            model.train()
    return band_prob, norm_3d, aff18_prob, off_3d
