"""Clean-Aff18-Open v1.1: Pure-MIT, GP2027-Free 3D Sheet Geometry Network.

Zero-external-clone PyTorch implementation of Clean-Aff18-Open v1.1:
  - 3D deeper-stem ViT backbone (patch size 8^3, embed_dim=288, depth=10, 6 heads, mixed 3D RoPE, SwiGLU)
    initialized from official ScrollPrize DINOvol (`scrollprize/dinovol_ps8_9.6um_101626`, 305k)
  - 3D FPN decoder predicting 4 voxel-aligned local sheet-geometry outputs on any <=256^3 CT crop:
      1. `band_prob`  : (D, H, W)     papyrus sheet core probability in [0, 1]
      2. `normals`    : (3, D, H, W)  unit-norm unsigned 3D sheet surface normals (nx, ny, nz)
      3. `aff18`      : (18, D, H, W) multi-scale 3D same-sheet affinities in [0, 1]
      4. `gap_prob`   : (D, H, W)     inter-sheet gap / crack probability in [0, 1] (optional)

Drop-in 5-line inference:
    >>> from vesuvius_surface_toolkit import predict_crop
    >>> band_prob, normals, aff18 = predict_crop(ct_u8)

All code in this module is MIT-licensed and has zero external repository dependencies.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLEAN_AFF18_OPEN_HF_REPO: str = "larlyssa/vesuvius-clean-aff18-open"
CLEAN_AFF18_OPEN_FILENAME: str = "clean_aff18_open_v1_1.safetensors"

# 18 Multi-Scale 3D Same-Sheet Affinity Offsets (dz, dy, dx):
# Short-range 3D (r=1,2), medium-range XY/diag/Z (r=4), and crease/inter-sheet long-range (r=8).
AFF_OFFSETS: tuple[tuple[int, int, int], ...] = (
    # Short-range 3D (6)
    (0, 0, 1), (0, 1, 0), (1, 0, 0),
    (0, 0, 2), (0, 2, 0), (2, 0, 0),
    # Medium-range XY + diagonals + Z (6)
    (0, 0, 4), (0, 4, 0), (0, 3, 3), (0, 3, -3), (4, 0, 0), (2, 0, 3),
    # Crease / inter-sheet spanning long-range (6)
    (0, 0, 8), (0, 8, 0), (0, 6, 6), (0, 6, -6), (8, 0, 0), (0, 4, -7),
)

_MODEL_CACHE: dict[tuple[str, str], "CleanAff18OpenNet"] = {}


def normalize_ct_for_clean_aff18(ct: torch.Tensor) -> torch.Tensor:
    """Nonzero-voxel CT standardization matching DINOvol pretraining scale (clamped to [-5, 5])."""
    x = ct.float()
    nz = x > 0
    if int(nz.sum().item()) > 1024:
        vals = x[nz]
        mean = vals.mean()
        std = vals.std().clamp_min(1.0)
    else:
        mean = x.mean()
        std = x.std().clamp_min(1.0)
    return ((x - mean) / std).clamp(-5.0, 5.0)


def _validate_and_prepare_ct(ct_u8: np.ndarray, *, check_float_range: bool = True) -> np.ndarray:
    """Validate 3D `(D, H, W)` CT input and guard against accidentally normalized [0..1] floats."""
    arr = np.asarray(ct_u8)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) CT volume, got shape {arr.shape}")
    D, H, W = arr.shape
    if D <= 0 or H <= 0 or W <= 0:
        raise ValueError(f"CT volume shape {(D, H, W)} must be non-empty along all axes.")
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if arr.dtype.kind == "u" and arr.dtype.itemsize == 2:
        return np.ascontiguousarray(
            np.clip(np.rint(arr.astype(np.float32) * (255.0 / 65535.0)), 0.0, 255.0).astype(np.uint8)
        )
    if arr.dtype.kind == "i" and arr.dtype.itemsize == 2:
        arr_f = arr.astype(np.float32)
        mn, mx = float(arr_f.min()), float(arr_f.max())
        if mn < 0.0:
            arr_f = (arr_f + 32768.0) * (255.0 / 65535.0)
            return np.ascontiguousarray(np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8))
        if mx <= 255.0:
            return np.ascontiguousarray(np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8))
        return np.ascontiguousarray(arr_f, dtype=np.float32)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("CT volume contains NaN or Inf values.")
        if check_float_range:
            mn, mx = float(arr.min()), float(arr.max())
            if -1.0001 <= mn and mx <= 1.0001 and (mx - mn) > 0.0:
                raise ValueError(
                    f"Detected normalized float CT input (range=[{mn:.4f}, {mx:.4f}]). "
                    "Pass raw uint8 [0..255] (or float in [0..255]) because Clean-Aff18-Open "
                    "standardizes nonzero CT intensities with std >= 1.0."
                )
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.dtype.kind in ("i", "u"):
        mn, mx = int(arr.min()), int(arr.max())
        if 0 <= mn and mx <= 255:
            return np.ascontiguousarray(arr.astype(np.uint8))
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


class _LayerNorm3d(nn.Module):
    """Channel-wise LayerNorm over 5D `(B, C, D, H, W)` tensors in FP32 statistics."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        centered = xf - xf.mean(dim=1, keepdim=True)
        normed = centered / torch.sqrt(centered.square().mean(dim=1, keepdim=True) + self.eps)
        w = self.weight.view(1, -1, 1, 1, 1)
        b = self.bias.view(1, -1, 1, 1, 1)
        return (w * normed + b).to(dtype)


class _ConvNormAct3d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        *,
        bias: bool = False,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=bias,
        )
        self.norm = _LayerNorm3d(out_ch, eps=1e-5)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _Stem3d(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 16) -> None:
        super().__init__()
        self.convs = nn.Sequential(_ConvNormAct3d(in_ch, out_ch, kernel_size=3, stride=1, bias=True, act=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _BasicResBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _ConvNormAct3d(in_ch, out_ch, kernel_size=3, stride=stride, bias=False, act=True)
        self.conv2 = _ConvNormAct3d(out_ch, out_ch, kernel_size=3, stride=1, bias=False, act=False)
        if stride != 1 or in_ch != out_ch:
            ops: list[nn.Module] = []
            if stride != 1:
                ops.append(nn.AvgPool3d(stride, stride))
            if in_ch != out_ch:
                ops.append(_ConvNormAct3d(in_ch, out_ch, kernel_size=1, stride=1, bias=False, act=False))
            self.skip: nn.Module = nn.Sequential(*ops)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv2(self.conv1(x)) + self.skip(x), inplace=True)


class _ResStage3d(nn.Module):
    def __init__(self, n_blocks: int, in_ch: int, out_ch: int, initial_stride: int) -> None:
        super().__init__()
        blocks = [_BasicResBlock3d(in_ch, out_ch, stride=initial_stride)]
        for _ in range(1, n_blocks):
            blocks.append(_BasicResBlock3d(out_ch, out_ch, stride=1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class _DeeperPatchEmbed3d(nn.Module):
    """4-stage 3D residual stem with total stride 8^3 returning multi-scale skips (s0, s1, s2)."""

    def __init__(
        self,
        in_ch: int = 1,
        stem_ch: int = 16,
        stage_channels: tuple[int, ...] = (16, 48, 128, 192),
        stage_strides: tuple[int, ...] = (1, 2, 2, 2),
        stage_depths: tuple[int, ...] = (1, 2, 2, 1),
        embed_dim: int = 288,
    ) -> None:
        super().__init__()
        self.stem = _Stem3d(in_ch, stem_ch)
        self.stages = nn.ModuleList()
        ch_in = stem_ch
        for depth, stride, ch_out in zip(stage_depths, stage_strides, stage_channels):
            self.stages.append(_ResStage3d(depth, ch_in, ch_out, initial_stride=stride))
            ch_in = ch_out
        self.final_proj = nn.Conv3d(ch_in, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if idx < 3:
                skips.append(x)
        tokens_3d = self.final_proj(x)
        return tokens_3d, (skips[0], skips[1], skips[2])


class _MixedRope3d(nn.Module):
    """Per-block learnable 3D Mixed Rotary Position Embedding."""

    def __init__(self, head_dim: int = 48, num_heads: int = 6, base: float = 100.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.freqs_per_axis = self.head_dim // 6
        self.num_pairs = self.head_dim // 2
        periods = base ** (2.0 * torch.arange(self.freqs_per_axis, dtype=torch.float32) / (self.head_dim // 3))
        self.register_buffer("periods", periods, persistent=True)
        self.mix_frequencies = nn.Parameter(torch.zeros(self.num_heads, self.num_pairs, 3, dtype=torch.float32))

    def get_coords(self, grid_shape: tuple[int, int, int]) -> torch.Tensor:
        dev = self.periods.device
        dtype = self.periods.dtype
        axes = [torch.arange(0.5, size, device=dev, dtype=dtype) / float(size) for size in grid_shape]
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        return (2.0 * coords) - 1.0

    def get_embed_from_coords(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=coords.device.type, enabled=False):
            angles = (2.0 * math.pi) * torch.einsum("td,hpd->htp", coords.float(), self.mix_frequencies.float())
        angles = angles.tile(2)
        return torch.sin(angles), torch.cos(angles)


def _apply_rope(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], prefix_tokens: int) -> torch.Tensor:
    sin, cos = rope
    if prefix_tokens > 0:
        sin = F.pad(sin, (0, 0, prefix_tokens, 0), value=0.0)
        cos = F.pad(cos, (0, 0, prefix_tokens, 0), value=1.0)
    x_rope = x.to(dtype=sin.dtype)
    x1, x2 = x_rope.chunk(2, dim=-1)
    rot = torch.cat((-x2, x1), dim=-1)
    return ((x_rope * cos) + (rot * sin)).to(dtype=x.dtype)


class _ViTAttention(nn.Module):
    def __init__(self, dim: int = 288, num_heads: int = 6, num_prefix_tokens: int = 5) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(dim) // int(num_heads)
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = _apply_rope(q, rope, self.num_prefix_tokens).type_as(v)
        k = _apply_rope(k, rope, self.num_prefix_tokens).type_as(v)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class _SwiGLUMlp(nn.Module):
    def __init__(self, dim: int = 288, hidden_dim: int = 2048) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim * 2, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(x1) * x2)


class _ViTBlock3d(nn.Module):
    def __init__(self, dim: int = 288, num_heads: int = 6, mlp_hidden: int = 2048, num_prefix_tokens: int = 5) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _ViTAttention(dim=dim, num_heads=num_heads, num_prefix_tokens=num_prefix_tokens)
        self.rope_embed = _MixedRope3d(head_dim=dim // num_heads, num_heads=num_heads)
        self.gamma_1 = nn.Parameter(torch.full((dim,), 1e-5))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _SwiGLUMlp(dim=dim, hidden_dim=mlp_hidden)
        self.gamma_2 = nn.Parameter(torch.full((dim,), 1e-5))

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        rope = self.rope_embed.get_embed_from_coords(coords)
        x = x + self.gamma_1 * self.attn(self.norm1(x), rope=rope)
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x


class _DeeperViT3dBackbone(nn.Module):
    """Standalone pure-PyTorch DINOvol 305k backbone (`embed_dim=288`, `depth=10`, `num_heads=6`)."""

    def __init__(
        self,
        *,
        embed_dim: int = 288,
        depth: int = 10,
        num_heads: int = 6,
        mlp_hidden: int = 2048,
        num_reg_tokens: int = 4,
        stage_channels: tuple[int, ...] = (16, 48, 128, 192),
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.stage_channels = tuple(int(c) for c in stage_channels)
        self.num_prefix_tokens = 1 + int(num_reg_tokens)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim))
        self.down_projection = _DeeperPatchEmbed3d(
            in_ch=1,
            stem_ch=stage_channels[0],
            stage_channels=stage_channels,
            stage_strides=(1, 2, 2, 2),
            stage_depths=(1, 2, 2, 1),
            embed_dim=embed_dim,
        )
        self.blocks = nn.ModuleList(
            [
                _ViTBlock3d(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_hidden=mlp_hidden,
                    num_prefix_tokens=self.num_prefix_tokens,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        B, _, D, H, W = x.shape
        if (D % 8 != 0) or (H % 8 != 0) or (W % 8 != 0):
            raise ValueError(f"Input spatial dimensions must be multiples of 8, got {(D, H, W)}")
        feat, (s0, s1, s2) = self.down_projection(x)
        gd, gh, gw = D // 8, H // 8, W // 8
        tokens = feat.flatten(2).transpose(1, 2).contiguous()
        prefix = torch.cat(
            [self.cls_token.expand(B, -1, -1), self.reg_token.expand(B, -1, -1)],
            dim=1,
        )
        h = torch.cat([prefix, tokens], dim=1)
        coords = self.blocks[0].rope_embed.get_coords((gd, gh, gw))
        for blk in self.blocks:
            h = blk(h, coords=coords)
        patches = self.norm(h[:, self.num_prefix_tokens :])
        vit_3d = patches.transpose(1, 2).contiguous().view(B, self.embed_dim, gd, gh, gw)
        return {"s0": s0, "s1": s1, "s2": s2, "vit": vit_3d}


class _ConvBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CleanAff18OpenNet(nn.Module):
    """Pure-MIT Clean-Aff18-Open v1.1 3D sheet-geometry model (Band + Gap + Normals + 18-ch Affinities)."""

    def __init__(
        self,
        *,
        decoder_dims: tuple[int, int, int, int] = (128, 64, 32, 32),
        embed_dim: int = 288,
        depth: int = 10,
        num_heads: int = 6,
        mlp_hidden: int = 2048,
    ) -> None:
        super().__init__()
        self.backbone = _DeeperViT3dBackbone(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_hidden=mlp_hidden,
        )
        d8, d4, d2, d1 = decoder_dims
        c0, c1, c2 = self.backbone.stage_channels[:3]

        self.proj_vit = _ConvBlock3d(self.backbone.embed_dim, d8)
        self.up4 = _ConvBlock3d(d8 + c2, d4)
        self.up2 = _ConvBlock3d(d4 + c1, d2)
        self.up1 = _ConvBlock3d(d2 + c0 + 1, d1)

        self.band_head = nn.Conv3d(d1, 1, kernel_size=1)
        self.gap_head = nn.Conv3d(d1, 1, kernel_size=1)
        self.normal_head = nn.Conv3d(d1, 3, kernel_size=1)
        self.aff_head = nn.Sequential(
            nn.Conv3d(d1, d1, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, d1),
            nn.GELU(),
            nn.Conv3d(d1, len(AFF_OFFSETS), kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run on standardized CT `(B, 1, D, H, W)` where `(D, H, W)` are multiples of 8."""
        feats = self.backbone(x)
        h = self.proj_vit(feats["vit"])

        h = F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False)
        h = self.up4(torch.cat([h, feats["s2"]], dim=1))

        h = F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False)
        h = self.up2(torch.cat([h, feats["s1"]], dim=1))

        h = F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False)
        h = self.up1(torch.cat([h, feats["s0"], x.to(h.dtype)], dim=1))

        return {
            "band_logits": self.band_head(h),
            "gap_logits": self.gap_head(h),
            "normal_raw": self.normal_head(h),
            "aff_logits": self.aff_head(h),
        }


def _normalize_clean_aff18_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize raw training checkpoint keys to clean deduplicated `CleanAff18OpenNet` keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if ".all_modules." in k:
            continue
        nk = k[len("backbone.") :] if k.startswith("backbone.backbone.") else k
        if nk in ("backbone.mask_token", "backbone.local_cls_norm.weight", "backbone.local_cls_norm.bias"):
            continue
        out[nk] = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return out


def export_clean_aff18_safetensors(
    pt_path: str | Path,
    out_path: str | Path,
    *,
    metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Export a clean, zero-pickle, zero-local-path FP32 `safetensors` checkpoint."""
    from safetensors.torch import save_file

    raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd_in = raw.get("ema") or raw.get("model") or raw
    clean_sd = _normalize_clean_aff18_state_dict(sd_in)

    # Verify strict architecture compatibility before writing
    probe = CleanAff18OpenNet()
    probe.load_state_dict(clean_sd, strict=True)

    meta: dict[str, str] = {
        "format": "pt",
        "model_name": "Clean-Aff18-Open",
        "version": "1.1",
        "license": "MIT",
        "architecture": "CleanAff18OpenNet(DeeperViT3d-288d-10L-6H-MixedRoPE3D-SwiGLU + 3D-FPN-128-64-32-32)",
        "upstream_backbone": "scrollprize/dinovol_ps8_9.6um_101626 (teacher_305k)",
        "input_convention": "raw uint8 [0..255] CT (D, H, W), nonzero-voxel standardized and clamped to [-5, 5]",
        "outputs": "band_logits(1), gap_logits(1), normal_raw(3: nx,ny,nz), aff_logits(18)",
        "aff_offsets": json.dumps([list(o) for o in AFF_OFFSETS]),
        "provenance_gp2027_pct": "0",
        "provenance_atlas15k_pct": "0",
        "provenance_learned_tracer_pct": "0",
        "provenance_branch_a": "scrollprize/datasets/pherc1667-two-faced (MIT, L2 9.6um) + pre-GP2027 PHerc0009B (2025-05-10/11, 8.64um 116keV); 1342 train / 120 val (50/50 scroll-balanced)",
        "provenance_branch_b": "Unlabeled non-GP2027 native 113/116keV CT (PHerc0009B/0139/0500P2/0814/0841, zero .tifxyz) supervised by classical 3D Structure Tensor; 1152 train / 45 val",
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(clean_sd, str(out_p), metadata=meta)

    sha256 = hashlib.sha256(out_p.read_bytes()).hexdigest()
    return {
        "path": str(out_p),
        "n_tensors": len(clean_sd),
        "n_params": int(sum(t.numel() for t in clean_sd.values())),
        "size_bytes": out_p.stat().st_size,
        "sha256": sha256,
    }


def resolve_clean_aff18_checkpoint(
    checkpoint_path: str | Path | None = None,
    *,
    repo_id: str = CLEAN_AFF18_OPEN_HF_REPO,
    filename: str = CLEAN_AFF18_OPEN_FILENAME,
) -> Path:
    """Resolve local checkpoint path or auto-download `clean_aff18_open_v1_1.safetensors` from Hugging Face."""
    if checkpoint_path is not None:
        p = Path(checkpoint_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Clean-Aff18-Open checkpoint not found at {p}")
        return p

    env_p = os.environ.get("CLEAN_AFF18_OPEN_CKPT", "").strip()
    if env_p:
        p = Path(env_p).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"CLEAN_AFF18_OPEN_CKPT does not exist: {p}")
        return p

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required for auto-downloading Clean-Aff18-Open weights. "
            "Install with `pip install huggingface-hub` or pass `checkpoint_path=...`."
        ) from exc

    local = hf_hub_download(repo_id=repo_id, filename=filename)
    return Path(local).resolve()


def load_clean_aff18_open(
    checkpoint_path: str | Path | None = None,
    *,
    repo_id: str = CLEAN_AFF18_OPEN_HF_REPO,
    filename: str = CLEAN_AFF18_OPEN_FILENAME,
    device: str | torch.device | None = None,
    strict: bool = True,
) -> CleanAff18OpenNet:
    """Load `CleanAff18OpenNet` from pure `safetensors` weights (auto-downloads from HF when omitted)."""
    from safetensors.torch import load_file as load_safetensors

    ckpt_p = resolve_clean_aff18_checkpoint(checkpoint_path, repo_id=repo_id, filename=filename)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sd = load_safetensors(str(ckpt_p), device="cpu")
    model = CleanAff18OpenNet()
    model.load_state_dict(sd, strict=bool(strict))
    model.to(dev)
    model.eval()
    return model


def _get_cached_model(
    *,
    model: CleanAff18OpenNet | None,
    checkpoint_path: str | Path | None,
    repo_id: str,
    filename: str,
    device: str | torch.device | None,
) -> tuple[CleanAff18OpenNet, torch.device]:
    if model is not None:
        try:
            model_dev = next(model.parameters()).device
        except StopIteration:
            model_dev = torch.device("cpu")
        if device is not None:
            req_dev = torch.device(device)
            if req_dev.type != model_dev.type or (
                req_dev.index is not None and model_dev.index is not None and req_dev.index != model_dev.index
            ):
                raise ValueError(
                    f"Requested device={req_dev} does not match model device={model_dev}. "
                    f"Move the model first via `model.to({str(req_dev)!r})`."
                )
        return model, model_dev

    ckpt_p = resolve_clean_aff18_checkpoint(checkpoint_path, repo_id=repo_id, filename=filename)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(ckpt_p), str(dev))
    cached = _MODEL_CACHE.get(key)
    if cached is None:
        cached = load_clean_aff18_open(ckpt_p, device=dev)
        _MODEL_CACHE[key] = cached
    return cached, dev


def _tile_starts(dim: int, tile: int, stride: int) -> list[int]:
    if dim <= tile:
        return [0]
    starts = list(range(0, dim - tile + 1, stride))
    if starts[-1] != dim - tile:
        starts.append(dim - tile)
    return starts


def _run_single_crop(
    model: CleanAff18OpenNet,
    arr: np.ndarray,
    dev: torch.device,
    *,
    amp: bool = True,
    return_gap: bool = False,
) -> tuple[np.ndarray, ...]:
    D, H, W = arr.shape
    pad_d = (-D) % 8
    pad_h = (-H) % 8
    pad_w = (-W) % 8
    if pad_d or pad_h or pad_w:
        arr_pad = np.pad(arr, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="edge")
    else:
        arr_pad = arr

    x_t = torch.from_numpy(np.ascontiguousarray(arr_pad)).to(dev)
    x_norm = normalize_ct_for_clean_aff18(x_t)[None, None]
    use_amp = bool(amp) and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    was_training = bool(model.training)
    model.eval()
    try:
        with torch.inference_mode():
            if use_amp:
                with torch.autocast("cuda", dtype=amp_dtype):
                    out = model(x_norm)
            else:
                out = model(x_norm)
            band_prob = torch.sigmoid(out["band_logits"][0, 0].float())[:D, :H, :W].cpu().numpy()
            normals = F.normalize(out["normal_raw"][0].float(), p=2, dim=0, eps=1e-6)[:, :D, :H, :W].cpu().numpy()
            aff18 = torch.sigmoid(out["aff_logits"][0].float())[:, :D, :H, :W].cpu().numpy()
            if return_gap:
                gap_prob = torch.sigmoid(out["gap_logits"][0, 0].float())[:D, :H, :W].cpu().numpy()
                return band_prob, normals, aff18, gap_prob
            return band_prob, normals, aff18
    finally:
        if was_training:
            model.train()


def predict_volume(
    ct_u8: np.ndarray,
    *,
    model: CleanAff18OpenNet | None = None,
    checkpoint_path: str | Path | None = None,
    repo_id: str = CLEAN_AFF18_OPEN_HF_REPO,
    filename: str = CLEAN_AFF18_OPEN_FILENAME,
    tile_size: int = 128,
    stride: int = 96,
    device: str | torch.device | None = None,
    amp: bool = True,
    return_gap: bool = False,
) -> tuple[np.ndarray, ...]:
    """Hann-blended sliding-window inference over arbitrarily large `(D, H, W)` uint8 CT volumes.

    Blends overlapping unsigned 3D normals with hemisphere sign alignment so opposing signs
    never cancel across tile boundaries.
    """
    arr = _validate_and_prepare_ct(ct_u8)
    D, H, W = arr.shape
    ts = int(tile_size)
    st = int(stride)
    if ts <= 0 or (ts % 8 != 0):
        raise ValueError(f"tile_size must be a positive multiple of 8, got {tile_size}")
    if st <= 0 or st > ts:
        raise ValueError(f"stride must be in [1, tile_size={ts}], got {stride}")

    mdl, dev = _get_cached_model(
        model=model,
        checkpoint_path=checkpoint_path,
        repo_id=repo_id,
        filename=filename,
        device=device,
    )
    if D <= ts and H <= ts and W <= ts:
        return _run_single_crop(mdl, arr, dev, amp=amp, return_gap=return_gap)

    pad_d = max(0, ts - D) if D < ts else ((-D) % 8)
    pad_h = max(0, ts - H) if H < ts else ((-H) % 8)
    pad_w = max(0, ts - W) if W < ts else ((-W) % 8)
    vol = np.pad(arr, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="edge") if (pad_d or pad_h or pad_w) else arr
    Dp, Hp, Wp = vol.shape
    td, th, tw = min(ts, Dp), min(ts, Hp), min(ts, Wp)

    wd = np.maximum(np.hanning(td), 0.05).astype(np.float32) if td > 1 else np.ones(1, dtype=np.float32)
    wh = np.maximum(np.hanning(th), 0.05).astype(np.float32) if th > 1 else np.ones(1, dtype=np.float32)
    ww = np.maximum(np.hanning(tw), 0.05).astype(np.float32) if tw > 1 else np.ones(1, dtype=np.float32)
    w3 = wd[:, None, None] * wh[None, :, None] * ww[None, None, :]

    band_acc = np.zeros((Dp, Hp, Wp), dtype=np.float32)
    norm_acc = np.zeros((3, Dp, Hp, Wp), dtype=np.float32)
    aff_acc = np.zeros((len(AFF_OFFSETS), Dp, Hp, Wp), dtype=np.float32)
    gap_acc = np.zeros((Dp, Hp, Wp), dtype=np.float32) if return_gap else None
    w_acc = np.zeros((Dp, Hp, Wp), dtype=np.float32)

    for z0 in _tile_starts(Dp, td, st):
        for y0 in _tile_starts(Hp, th, st):
            for x0 in _tile_starts(Wp, tw, st):
                tile = vol[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw]
                res = _run_single_crop(mdl, tile, dev, amp=amp, return_gap=return_gap)
                bp, nm, af = res[0], res[1], res[2]
                sl = (slice(z0, z0 + td), slice(y0, y0 + th), slice(x0, x0 + tw))
                band_acc[sl] += bp * w3
                # Hemisphere-align unsigned normals before weighted accumulation
                cur_n = norm_acc[(slice(None), *sl)]
                has_prev = w_acc[sl] > 0.0
                if has_prev.any():
                    dot = cur_n[0] * nm[0] + cur_n[1] * nm[1] + cur_n[2] * nm[2]
                    sign = np.where(has_prev & (dot < 0.0), -1.0, 1.0).astype(np.float32)
                    nm = nm * sign[None]
                norm_acc[(slice(None), *sl)] += nm * w3[None]
                aff_acc[(slice(None), *sl)] += af * w3[None]
                if gap_acc is not None:
                    gap_acc[sl] += res[3] * w3
                w_acc[sl] += w3

    inv_w = 1.0 / np.maximum(w_acc, 1e-6)
    band_out = (band_acc * inv_w)[:D, :H, :W].astype(np.float32)
    norm_raw = (norm_acc * inv_w[None])[:, :D, :H, :W]
    n_len = np.maximum(np.sqrt((norm_raw**2).sum(axis=0, keepdims=True)), 1e-6)
    norm_out = (norm_raw / n_len).astype(np.float32)
    aff_out = (aff_acc * inv_w[None])[:, :D, :H, :W].astype(np.float32)
    if gap_acc is not None:
        gap_out = (gap_acc * inv_w)[:D, :H, :W].astype(np.float32)
        return band_out, norm_out, aff_out, gap_out
    return band_out, norm_out, aff_out


def predict_crop(
    ct_u8: np.ndarray,
    *,
    model: CleanAff18OpenNet | None = None,
    checkpoint_path: str | Path | None = None,
    repo_id: str = CLEAN_AFF18_OPEN_HF_REPO,
    filename: str = CLEAN_AFF18_OPEN_FILENAME,
    device: str | torch.device | None = None,
    amp: bool = True,
    return_gap: bool = False,
    tile_size: int = 128,
    stride: int = 96,
) -> tuple[np.ndarray, ...]:
    """Predict `(band_prob, normals, aff18)` on any `(D, H, W)` uint8 CT crop (`<=256^3` single-pass).

    For volumes larger than `256` along any axis, automatically switches to Hann-blended
    sliding-window inference via `predict_volume(...)`.

    Args:
        ct_u8: 3D `(D, H, W)` raw `uint8 [0..255]` CT crop (`uint16` auto-scaled).
        model: Optional pre-loaded `CleanAff18OpenNet`. If omitted, auto-downloads and caches
            `clean_aff18_open_v1_1.safetensors` from `larlyssa/vesuvius-clean-aff18-open`.
        checkpoint_path: Optional local `.safetensors` path (overrides HF download).
        device: Optional torch device (`"cuda"`, `"cpu"`, etc.); defaults to CUDA if available.
        amp: Enable BF16/FP16 autocast on CUDA (default `True`).
        return_gap: If `True`, returns 4-tuple `(band_prob, normals, aff18, gap_prob)`.

    Returns:
        `(band_prob, normals, aff18)` with shapes `(D, H, W)`, `(3, D, H, W)` (unit-norm `(nx, ny, nz)`),
        and `(18, D, H, W)` in `[0, 1]`.
    """
    arr = _validate_and_prepare_ct(ct_u8)
    D, H, W = arr.shape
    if max(D, H, W) > 256:
        return predict_volume(
            arr,
            model=model,
            checkpoint_path=checkpoint_path,
            repo_id=repo_id,
            filename=filename,
            tile_size=tile_size,
            stride=stride,
            device=device,
            amp=amp,
            return_gap=return_gap,
        )
    mdl, dev = _get_cached_model(
        model=model,
        checkpoint_path=checkpoint_path,
        repo_id=repo_id,
        filename=filename,
        device=device,
    )
    return _run_single_crop(mdl, arr, dev, amp=amp, return_gap=return_gap)


def save_preview_png(
    ct_u8: np.ndarray,
    band_prob: np.ndarray,
    normals: np.ndarray,
    out_path: str | Path,
    *,
    z_idx: int | None = None,
    quiver_stride: int = 10,
    band_thr: float = 0.50,
    title: str = "Clean-Aff18-Open v1.1 — 3D Sheet Geometry Preview",
) -> Path:
    """Render a clean, zero-rainbow 2-panel `Raw CT | Clean Sheet Overlay + White 3D Normal Arrows` PNG.

    Uses a lazy `matplotlib` import so core inference has zero plotting dependencies.

    Args:
        ct_u8: 3D `(D, H, W)` CT crop (or 2D `(H, W)` slice).
        band_prob: 3D `(D, H, W)` or 2D `(H, W)` sheet core probability in `[0, 1]`.
        normals: 4D `(3, D, H, W)` or 3D `(3, H, W)` unit-norm `(nx, ny, nz)` array.
        out_path: Destination PNG file path (parent dirs created automatically).
        z_idx: Optional Z slice index (defaults to middle slice `D // 2`).
        quiver_stride: Pixel stride for white perpendicular normal arrows (default `10`).
        band_thr: Minimum `band_prob` for sheet mask and quiver arrows (default `0.50`).
        title: Optional top figure title.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ct_arr = np.asarray(ct_u8)
    b_arr = np.asarray(band_prob, dtype=np.float32)
    n_arr = np.asarray(normals, dtype=np.float32)

    if ct_arr.ndim == 3:
        zi = ct_arr.shape[0] // 2 if z_idx is None else int(z_idx)
        if not (0 <= zi < ct_arr.shape[0]):
            raise ValueError(f"z_idx={zi} out of bounds for D={ct_arr.shape[0]}")
        ct_2d = ct_arr[zi]
        b_2d = b_arr[zi]
        n_2d = n_arr[:, zi]
    elif ct_arr.ndim == 2:
        ct_2d, b_2d, n_2d = ct_arr, b_arr, n_arr
    else:
        raise ValueError(f"Expected 2D or 3D ct_u8, got shape {ct_arr.shape}")

    if b_2d.shape != ct_2d.shape or n_2d.shape != (3, *ct_2d.shape):
        raise ValueError(
            f"Shape mismatch: ct={ct_2d.shape}, band_prob={b_2d.shape}, normals={n_2d.shape}"
        )

    lo, hi = np.percentile(ct_2d, [2.0, 99.0])
    ct_disp = np.clip((ct_2d.astype(np.float32) - lo) / max(float(hi - lo), 1.0), 0.0, 1.0)
    ct_rgb = np.stack([ct_disp, ct_disp, ct_disp], axis=-1)

    # Clean pastel mint-teal papyrus overlay on dark grayscale CT (air voids stay naturally dark CT)
    n_len = np.linalg.norm(n_2d, axis=0, keepdims=True).clip(min=1e-6)
    n_u = n_2d / n_len
    sheet_alpha = (np.clip((b_2d - float(band_thr) * 0.5) / max(1.0 - float(band_thr) * 0.5, 0.2), 0.0, 1.0) * 0.52)[:, :, None]
    mint_tint = np.array([0.35, 0.88, 0.69], dtype=np.float32)[None, None, :]
    overlay = np.clip(ct_rgb * (1.0 - sheet_alpha) + mint_tint * sheet_alpha, 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), dpi=140, facecolor="#121318")
    fig.suptitle(title, color="#F5F8FC", fontsize=12.5, fontweight="bold", y=0.97)

    axes[0].imshow(ct_disp, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title("1. Raw CT", color="#E5ECF4", fontsize=10.8, fontweight="bold")

    axes[1].imshow(overlay, interpolation="nearest")
    axes[1].set_title("2. Clean Sheet Overlay + White 3D Normal Arrows", color="#5AE1AF", fontsize=10.8, fontweight="bold")

    step = max(2, int(quiver_stride))
    H, W = ct_2d.shape
    ys, xs = np.mgrid[step // 2 : H : step, step // 2 : W : step]
    mask = b_2d[ys, xs] >= float(band_thr)
    if mask.any():
        qx = xs[mask].astype(np.float32)
        qy = ys[mask].astype(np.float32)
        nx = n_u[0, ys[mask], xs[mask]]
        ny = n_u[1, ys[mask], xs[mask]]
        flip = (nx < 0.0) | ((np.abs(nx) < 1e-4) & (ny < 0.0))
        nx = np.where(flip, -nx, nx)
        ny = np.where(flip, -ny, ny)
        arrow_len = max(step * 1.10, 6.5)
        axes[1].quiver(
            qx, qy, nx, ny,
            angles="xy", scale_units="xy", scale=1.0 / arrow_len,
            color="#090C12", width=0.0072, headwidth=3.6, headlength=4.2, headaxislength=3.8, pivot="mid", zorder=3,
        )
        axes[1].quiver(
            qx, qy, nx, ny,
            angles="xy", scale_units="xy", scale=1.0 / arrow_len,
            color="#FFFFFF", width=0.0042, headwidth=3.3, headlength=3.9, headaxislength=3.5, pivot="mid", zorder=4,
        )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#37414E")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_p


def _self_test() -> int:
    rng = np.random.default_rng(7)
    ct = rng.integers(10, 240, size=(16, 16, 16), dtype=np.uint8)
    model = CleanAff18OpenNet(decoder_dims=(16, 16, 16, 16), embed_dim=48, depth=1, num_heads=2, mlp_hidden=64)
    band, normals, aff18 = predict_crop(ct, model=model, amp=False)
    assert band.shape == (16, 16, 16) and float(band.min()) >= 0.0 and float(band.max()) <= 1.0
    assert normals.shape == (3, 16, 16, 16)
    norms = np.linalg.norm(normals, axis=0)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert aff18.shape == (18, 16, 16, 16) and float(aff18.min()) >= 0.0 and float(aff18.max()) <= 1.0
    print("clean_aff18_open self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Clean-Aff18-Open v1.1 utility CLI.")
    parser.add_argument("--self-test", action="store_true", help="Run pure-CPU architecture & API self-test.")
    parser.add_argument("--export-pt", type=Path, default=None, help="Export a .pt checkpoint to clean safetensors.")
    parser.add_argument("--out", type=Path, default=None, help="Output .safetensors path when using --export-pt.")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.export_pt is not None:
        if args.out is None:
            parser.error("--out is required with --export-pt")
        info = export_clean_aff18_safetensors(args.export_pt, args.out)
        print(json.dumps(info, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
