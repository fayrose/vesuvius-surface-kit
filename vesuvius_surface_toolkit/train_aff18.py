"""Reproducible MIT Training Script for Atlas-Aff18 (`AtlasMiniHPlus`: Band + Normals + 18-ch 3D Affinities + 3D Offsets).

Supports both single-GPU training and multi-GPU `torchrun` DDP out of the box, with zero hardcoded paths.

Expected `.npz` cube format (e.g. converted from public `Qualzz20/ATLAS-15k` windows):
  - `ct`: `(Z, Y, X)` uint8 `[0..255]` CT volume (e.g. `128x128x128`)
  - `target`: `(Z, Y, X)` uint8 `[0..255]` recto surface band target
  - `code`: `(Z, Y, X)` uint8 supervision code (`0=ignore`, `1=band`, `2=tight inter-sheet gap`, `3=background`)
  - `normal`: `(3, Z, Y, X)` int8 `[-127..127]` or float32 unit surface normal `(nx, ny, nz)`
  - `nid`: `(Z, Y, X)` int16/int32 per-sheet instance ID (`-1` = background/ignore, `>= 0` = sheet instance ID)
  - `center_off` *(optional)*: `(3, Z, Y, X)` int16 (scaled by 16) or float32 3D offset to sheet center in voxels

If `<cache-dir>/manifest.json` exists with `[{"path": ..., "part": "train"|"validation", "curv": ..., "gap": ...}]`,
4x hard-cube oversampling automatically boosts the top 30% hardest (`curv + 10 * gap`) training cubes.
Otherwise, cubes are auto-discovered from `<cache-dir>/train/*.npz` and `<cache-dir>/validation/*.npz` (or `<cache-dir>/*.npz`).

License: MIT (training code). Pretrained weights fine-tuned on `ATLAS-15k` inherit `ATLAS-15k`'s `CC BY-NC 4.0` license.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .models.atlas_plus import AFF_OFFSETS, AtlasMiniHPlus, compute_affinity_loss


def discover_cube_records(cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load train/val records from `manifest.json` if present, else auto-discover `.npz` cubes."""
    root = Path(cache_dir).expanduser().resolve()
    manifest_p = root / "manifest.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        tr = [r for r in manifest if r.get("part") == "train"]
        va = [r for r in manifest if r.get("part") in ("validation", "val")]
        return tr, va

    tr_dir = root / "train"
    va_dir = root / "validation"
    if tr_dir.is_dir():
        tr = [{"path": str(p), "part": "train", "curv": 0.0, "gap": 0.0} for p in sorted(tr_dir.glob("*.npz"))]
        va = (
            [{"path": str(p), "part": "validation", "curv": 0.0, "gap": 0.0} for p in sorted(va_dir.glob("*.npz"))]
            if va_dir.is_dir()
            else []
        )
        return tr, va

    all_npz = sorted(root.glob("*.npz"))
    if not all_npz:
        raise FileNotFoundError(f"No .npz training cubes found under {root}")
    n_val = max(1, len(all_npz) // 10) if len(all_npz) >= 2 else 0
    tr = [{"path": str(p), "part": "train", "curv": 0.0, "gap": 0.0} for p in all_npz[n_val:]]
    va = [{"path": str(p), "part": "validation", "curv": 0.0, "gap": 0.0} for p in all_npz[:n_val]]
    return tr, va


class AtlasAff18Dataset(Dataset):
    """Multi-sheet 3D CT cube dataset with geometry-preserving flips, XY swap, 3D scale jitter, and LowSNR noise."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        augment: bool = True,
        scale_lowsnr: bool = True,
        seed: int | None = None,
    ) -> None:
        self.records = records
        self.augment = bool(augment)
        self.scale_lowsnr = bool(scale_lowsnr)
        self._seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        p = self.records[idx]["path"]
        with np.load(p) as z:
            ct = z["ct"]
            target = z["target"]
            code = z["code"]
            n_raw = z["normal"]
            normal = n_raw.astype(np.float32) / 127.0 if np.issubdtype(n_raw.dtype, np.integer) else n_raw.astype(np.float32)
            nid = z["nid"].astype(np.int32)
            if "center_off" in z:
                o_raw = z["center_off"]
                center_off = o_raw.astype(np.float32) / 16.0 if np.issubdtype(o_raw.dtype, np.integer) else o_raw.astype(np.float32)
            else:
                center_off = np.zeros((3, *ct.shape), dtype=np.float32)

        if self.augment:
            rng = np.random.default_rng(self._seed + idx if self._seed is not None else None)
            # Vector components follow (ch0=x, ch1=y, ch2=z) while volume axes are (0=z, 1=y, 2=x):
            # flipping volume axis `a` negates vector channel `2 - a`.
            for axis in range(3):
                if rng.random() < 0.5:
                    ct = np.flip(ct, axis)
                    target = np.flip(target, axis)
                    code = np.flip(code, axis)
                    nid = np.flip(nid, axis)
                    normal = np.flip(normal, axis + 1).copy()
                    normal[2 - axis] *= -1.0
                    center_off = np.flip(center_off, axis + 1).copy()
                    center_off[2 - axis] *= -1.0
            if rng.random() < 0.5:
                ct = ct.swapaxes(1, 2)
                target = target.swapaxes(1, 2)
                code = code.swapaxes(1, 2)
                nid = nid.swapaxes(1, 2)
                normal = normal.swapaxes(2, 3)[[1, 0, 2]]
                center_off = center_off.swapaxes(2, 3)[[1, 0, 2]]

            ct_f = ct.astype(np.float32)
            if rng.random() < 0.5:
                gamma = float(rng.uniform(0.8, 1.25))
                gain = float(rng.uniform(0.85, 1.15))
                noise_std = float(rng.uniform(0.0, 6.0))
                ct_f = 255.0 * np.power(np.clip(ct_f / 255.0, 0.0, 1.0), gamma) * gain
                ct_f = np.clip(ct_f + rng.normal(0.0, noise_std, ct_f.shape), 0.0, 255.0).astype(np.float32)

            if self.scale_lowsnr and ct.shape[0] == ct.shape[1] == ct.shape[2] and ct.shape[0] >= 32:
                side = int(ct.shape[0])
                if rng.random() < 0.45:
                    sc = float(rng.uniform(0.88, 1.14))
                    crop = max(int(round(side * 0.75)), min(side, int(round(side / sc))))
                    if crop < side:
                        s0 = int(rng.integers(0, side - crop + 1))
                        s1 = int(rng.integers(0, side - crop + 1))
                        s2 = int(rng.integers(0, side - crop + 1))
                        sl = (slice(s0, s0 + crop), slice(s1, s1 + crop), slice(s2, s2 + crop))

                        def _zoom(a: np.ndarray, mode: str) -> np.ndarray:
                            t = torch.from_numpy(np.ascontiguousarray(a)).float()
                            ac = False if mode == "trilinear" else None
                            if t.ndim == 3:
                                return F.interpolate(t[None, None], size=(side, side, side), mode=mode, align_corners=ac)[0, 0].numpy()
                            return F.interpolate(t[None], size=(side, side, side), mode=mode, align_corners=ac)[0].numpy()

                        ct_f = _zoom(ct_f[sl], "trilinear")
                        target = np.clip(np.rint(_zoom(target[sl], "trilinear")), 0.0, 255.0).astype(np.uint8)
                        code = _zoom(code[sl], "nearest").astype(np.uint8)
                        nid = _zoom(nid[sl], "nearest").astype(np.int32)
                        normal = _zoom(normal[:, sl[0], sl[1], sl[2]], "trilinear")
                        center_off = _zoom(center_off[:, sl[0], sl[1], sl[2]], "trilinear") * (float(side) / float(crop))
                if rng.random() < 0.35:
                    ct_f = np.clip(ct_f + rng.normal(0.0, float(rng.uniform(4.0, 12.0)), ct_f.shape), 0.0, 255.0).astype(np.float32)
        else:
            ct_f = ct.astype(np.float32)

        return (
            torch.from_numpy(np.ascontiguousarray(ct_f)),
            torch.from_numpy(np.ascontiguousarray(target)),
            torch.from_numpy(np.ascontiguousarray(code)),
            torch.from_numpy(np.ascontiguousarray(normal)),
            torch.from_numpy(np.ascontiguousarray(nid)),
            torch.from_numpy(np.ascontiguousarray(center_off)),
        )


def compute_multitask_loss(
    b_log: torch.Tensor,
    n_pr: torch.Tensor,
    aff_log: torch.Tensor | None,
    off_pr: torch.Tensor | None,
    tgt: torch.Tensor,
    code: torch.Tensor,
    n_gt: torch.Tensor,
    nid: torch.Tensor,
    off_gt: torch.Tensor,
    *,
    separation: float = 20.0,
    aff_weight: float = 0.65,
    aff_neg_weight: float = 3.0,
    off_weight: float = 0.25,
    norm_weight: float = 0.25,
) -> torch.Tensor:
    """Flagship multi-task training objective (band BCE + unsigned normal + 18-ch affinity + 3D center offset)."""
    code_w = torch.tensor([0.0, 1.0, float(separation), 0.05], device=b_log.device, dtype=b_log.dtype)
    w = code_w[code.long().clamp(0, 3)]
    tgt_f = tgt.float() / 255.0 if (not tgt.is_floating_point() or float(tgt.max().item()) > 1.01) else tgt.float()
    loss = (F.binary_cross_entropy_with_logits(b_log[:, 0], tgt_f, reduction="none") * w).sum() / w.sum().clamp(min=1.0)

    known = (n_gt**2).sum(1) > 0.25
    if known.any() and norm_weight > 0.0:
        loss = loss + float(norm_weight) * (1.0 - (n_pr * n_gt).sum(1).abs().clamp(0.0, 1.0)[known]).mean()

    if aff_log is not None and aff_weight > 0.0:
        loss = loss + float(aff_weight) * compute_affinity_loss(aff_log, nid, neg_weight=float(aff_neg_weight))

    if off_pr is not None and off_weight > 0.0:
        om = (code == 1) | (code == 2)
        if om.any():
            loss = loss + float(off_weight) * F.smooth_l1_loss(
                off_pr.permute(0, 2, 3, 4, 1)[om],
                off_gt.permute(0, 2, 3, 4, 1)[om],
            )
    return loss


@torch.inference_mode()
def evaluate_validation_cubes(
    model: torch.nn.Module,
    val_records: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate Band Dice, Inter-Sheet Gap-Sep F1 (`code==2`), and Medium/Long-Range Affinity Margin (`ch 6..17`)."""
    model.eval()
    if not val_records:
        return {"all": {"dice": 0.0, "gap_sep_f1": 0.0, "aff_margin": 0.0}}

    inter = pred_n = true_n = 0.0
    gap_tp = gap_fp = gap_fn = 0.0
    aff_same_s = aff_same_n = aff_diff_s = aff_diff_n = 0.0
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for r in val_records:
        with np.load(r["path"]) as z:
            ct = torch.from_numpy(z["ct"].astype(np.float32))[None, None].to(device)
            tgt = torch.from_numpy(z["target"].astype(np.float32) / 255.0).to(device)
            code = torch.from_numpy(z["code"]).to(device)
            nid = torch.from_numpy(z["nid"].astype(np.int32)).to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                b_log, _, aff_log, _ = model(ct)
        else:
            b_log, _, aff_log, _ = model(ct)

        b_bin = torch.sigmoid(b_log[0, 0]) >= 0.5
        sup = code > 0
        truth = (tgt >= 0.5) & sup
        inter += float((b_bin & truth).sum().item())
        pred_n += float((b_bin & sup).sum().item())
        true_n += float(truth.sum().item())

        gap_mask = code == 2
        gap_true = gap_mask & (tgt < 0.5)
        gap_pred = gap_mask & (~b_bin)
        gap_tp += float((gap_pred & gap_true).sum().item())
        gap_fp += float((gap_pred & (~gap_true) & gap_mask).sum().item())
        gap_fn += float(((~gap_pred) & gap_true).sum().item())

        if aff_log is not None:
            ap = torch.sigmoid(aff_log[0])
            Z, Y, X = nid.shape
            for ch in range(6, len(AFF_OFFSETS)):
                dz, dy, dx = AFF_OFFSETS[ch]
                z0a, z1a = max(0, -dz), min(Z, Z - dz)
                y0a, y1a = max(0, -dy), min(Y, Y - dy)
                x0a, x1a = max(0, -dx), min(X, X - dx)
                if z1a <= z0a or y1a <= y0a or x1a <= x0a:
                    continue
                na = nid[z0a:z1a, y0a:y1a, x0a:x1a]
                nb = nid[z0a + dz : z1a + dz, y0a + dy : y1a + dy, x0a + dx : x1a + dx]
                v = (na >= 0) & (nb >= 0)
                if not v.any():
                    continue
                pv = ap[ch, z0a:z1a, y0a:y1a, x0a:x1a]
                sm = v & (na == nb)
                df = v & (na != nb)
                if sm.any():
                    aff_same_s += float(pv[sm].sum().item())
                    aff_same_n += float(sm.sum().item())
                if df.any():
                    aff_diff_s += float(pv[df].sum().item())
                    aff_diff_n += float(df.sum().item())

    dice = 2.0 * inter / max(pred_n + true_n, 1.0)
    gap_f1 = 2.0 * gap_tp / max(2.0 * gap_tp + gap_fp + gap_fn, 1.0)
    same_m = aff_same_s / max(aff_same_n, 1.0)
    diff_m = aff_diff_s / max(aff_diff_n, 1.0)
    return {
        "all": {
            "dice": round(dice, 4),
            "gap_sep_f1": round(gap_f1, 4),
            "aff_same": round(same_m, 4),
            "aff_diff": round(diff_m, 4),
            "aff_margin": round(same_m - diff_m, 4),
        }
    }


def save_safetensors_state(state_dict: dict[str, torch.Tensor], out_path: Path) -> None:
    """Save a model/EMA state dict cleanly to `.safetensors` (fp32 CPU contiguous tensors)."""
    from safetensors.torch import save_file

    clean = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in state_dict.items()}
    save_file(clean, str(out_path))


def _run_self_test() -> int:
    """Pure-CPU smoke test verifying dataset augmentation invariants, multi-task loss backward, and safetensors export."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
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
        normal[1, :, 4:13, :] = 127  # unit +Y normal
        off = np.zeros((3, Z, Y, X), dtype=np.int16)
        np.savez_compressed(root / "cube_000.npz", ct=ct, target=tgt, code=code, normal=normal, nid=nid, center_off=off)
        np.savez_compressed(root / "cube_001.npz", ct=ct, target=tgt, code=code, normal=normal, nid=nid, center_off=off)

        tr, va = discover_cube_records(root)
        assert len(tr) == 1 and len(va) == 1
        ds = AtlasAff18Dataset(tr, augment=True, scale_lowsnr=False, seed=42)
        c_t, t_t, cd_t, n_t, nid_t, o_t = ds[0]
        assert c_t.shape == (Z, Y, X) and n_t.shape == (3, Z, Y, X)

        b_log = torch.randn(1, 1, Z, Y, X, requires_grad=True)
        n_pr = F.normalize(torch.randn(1, 3, Z, Y, X), dim=1).requires_grad_(True)
        aff_log = torch.randn(1, len(AFF_OFFSETS), Z, Y, X, requires_grad=True)
        off_pr = torch.randn(1, 3, Z, Y, X, requires_grad=True)
        loss = compute_multitask_loss(
            b_log, n_pr, aff_log, off_pr, t_t[None], cd_t[None], n_t[None], nid_t[None], o_t[None]
        )
        loss.backward()
        assert torch.isfinite(loss) and aff_log.grad is not None and float(aff_log.grad.abs().sum().item()) > 0.0

        st_out = root / "smoke.safetensors"
        save_safetensors_state({"w": torch.ones(2, 2)}, st_out)
        assert st_out.is_file() and st_out.stat().st_size > 16

    print("[vesuvius-train-aff18 --self-test] PASS (dataset aug + multi-task loss backward + safetensors export OK)")
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Train Atlas-Aff18 (AtlasMiniH + 18-ch 3D same-sheet affinities & offsets) on single GPU or torchrun DDP."
    )
    ap.add_argument("--cache-dir", type=Path, default=None, help="Directory with manifest.json or train/validation .npz cubes")
    ap.add_argument(
        "--atlas-dir",
        type=Path,
        default=Path(os.environ.get("ATLAS_MINI_H_DIR", "atlas-mini-h")),
        help="Path to Qualzz/atlas-mini-h GitHub checkout (plus ScrollPrize/villa dinovol)",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("runs/atlas_aff18"), help="Output directory for checkpoints & metrics")
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Optional local AtlasMiniH / AtlasMiniHPlus init weights")
    ap.add_argument("--steps", type=int, default=2500, help="Optimizer steps (flagship default: 2500 on 8x A100)")
    ap.add_argument("--eval-every", type=int, default=500, help="Validation cadence in optimizer steps")
    ap.add_argument("--unfreeze-blocks", type=int, default=4, help="Number of last DINOvol blocks to unfreeze (default 4)")
    ap.add_argument("--separation", type=float, default=20.0, help="Loss weight on inter-sheet gap voxels code==2 (default 20.0)")
    ap.add_argument("--batch-size", type=int, default=2, help="Per-GPU batch size (default 2)")
    ap.add_argument("--accum", type=int, default=1, help="Gradient accumulation steps (default 1)")
    ap.add_argument("--lr", type=float, default=6e-4, help="Decoder + affinity/offset heads LR (default 6e-4)")
    ap.add_argument("--bb-lr", type=float, default=5e-5, help="Unfrozen backbone LR (default 5e-5)")
    ap.add_argument("--max-val", type=int, default=250, help="Max validation cubes evaluated per checkpoint (default 250)")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (default 4)")
    ap.add_argument("--seed", type=int, default=970528, help="Random seed (default 970528)")
    ap.add_argument("--no-off-head", action="store_true", help="Disable 3D center-offset head")
    ap.add_argument("--self-test", action="store_true", help="Run fast pure-CPU training pipeline self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        raise SystemExit(_run_self_test())
    if args.cache_dir is None:
        ap.error("--cache-dir is required unless --self-test is set.")

    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if is_ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world, local_rank = 0, 1, 0

    if torch.cuda.is_available():
        dev = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(dev)
    else:
        dev = torch.device("cpu")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    out_dir = args.out_dir.expanduser().resolve()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    tr_rec, va_rec = discover_cube_records(args.cache_dir)
    va_rec = va_rec[: max(0, int(args.max_val))]
    if rank == 0:
        print(
            f"[Atlas-Aff18 Train | world={world}] train={len(tr_rec)}, val={len(va_rec)}, "
            f"steps={args.steps}, eff_bs={world * args.batch_size * args.accum}, dev={dev}",
            flush=True,
        )

    use_off = not bool(args.no_off_head)
    init_sd: dict[str, torch.Tensor] | None = None
    has_full_bb = False
    if args.init_ckpt is not None:
        from safetensors.torch import load_file as load_st

        ckp = args.init_ckpt.expanduser().resolve()
        raw = load_st(str(ckp), device="cpu") if ckp.suffix.lower() == ".safetensors" else torch.load(str(ckp), map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and any(k in raw for k in ("ema", "model", "state_dict")):
            init_sd = raw.get("ema") or raw.get("model") or raw.get("state_dict")
        else:
            init_sd = raw
        assert isinstance(init_sd, dict)
        has_full_bb = any(k.startswith("base.backbone.blocks.0.") for k in init_sd)

    base_model = AtlasMiniHPlus(
        args.atlas_dir,
        use_aff=True,
        use_off=use_off,
        grad_checkpointing=True,
        load_base_weights=not has_full_bb,
    )
    if init_sd is not None:
        if any(k.startswith("base.") for k in init_sd):
            base_model.load_state_dict(init_sd, strict=False)
        else:
            base_model.base.load_state_dict(init_sd, strict=False)
    else:
        # Initialize decoder + last backbone blocks from pretrained Qualzz20/atlas-mini-h weights on HF Hub
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file as load_st

        st_p = hf_hub_download("Qualzz20/atlas-mini-h", "atlas-mini-h.safetensors")
        base_model.base.load_state_dict(load_st(st_p, device="cpu"), strict=False)

    if hasattr(base_model.base, "set_trainable_blocks"):
        base_model.base.set_trainable_blocks(int(args.unfreeze_blocks))
    base_model = base_model.to(dev)
    model: torch.nn.Module = DDP(base_model, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else base_model

    dec_params = list(base_model.base.decoder.parameters()) + list(base_model.aff_head.parameters())
    if use_off:
        dec_params += list(base_model.off_head.parameters())
    bb_params = [p for p in base_model.base.backbone.parameters() if p.requires_grad]
    param_groups = [{"params": dec_params, "lr": float(args.lr)}]
    if bb_params:
        param_groups.append({"params": bb_params, "lr": float(args.bb_lr)})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=2e-4)
    warmup = min(200, max(1, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / float(warmup)) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(args.steps, 1))))),
    )
    ema = {k: v.detach().clone() for k, v in base_model.state_dict().items() if v.is_floating_point()} if rank == 0 else None

    ds = AtlasAff18Dataset(tr_rec, augment=True, scale_lowsnr=True)
    hs = np.array([float(r.get("curv", 0.0)) + 10.0 * float(r.get("gap", 0.0)) for r in tr_rec], dtype=np.float64)
    weights = np.where(hs >= np.percentile(hs, 70), 4.0, 1.0) if float(hs.max() - hs.min()) > 1e-8 else np.ones(len(tr_rec), dtype=np.float64)
    gen = torch.Generator()
    gen.manual_seed(args.seed + rank * 1000)
    sampler = WeightedRandomSampler(weights.tolist(), num_samples=max(len(tr_rec) * 20, args.steps * args.batch_size * args.accum), replacement=True, generator=gen)
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=(dev.type == "cuda"), drop_last=True)

    def _stream():
        while True:
            yield from dl

    it = _stream()
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    best_score = -1.0
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        model.train()
        if hasattr(base_model.base, "backbone"):
            base_model.base.backbone.eval()  # match atlas-mini-h: disable drop_path / RoPE jitter during fine-tuning
        optimizer.zero_grad(set_to_none=True)
        loss_val = 0.0
        for ai in range(args.accum):
            ct, tgt, code, n_gt, nid, off_gt = [v.to(dev, non_blocking=True) for v in next(it)]
            sync_ctx = model.no_sync() if (is_ddp and ai < args.accum - 1) else torch.enable_grad()
            with sync_ctx:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        b_log, n_pr, aff_log, off_pr = model(ct[:, None])
                else:
                    b_log, n_pr, aff_log, off_pr = model(ct[:, None])
                loss = compute_multitask_loss(
                    b_log, n_pr, aff_log, off_pr, tgt, code, n_gt, nid, off_gt, separation=args.separation
                )
                (loss / float(args.accum)).backward()
                loss_val += float(loss.item()) / float(args.accum)
        torch.nn.utils.clip_grad_norm_(dec_params + bb_params, 1.0)
        optimizer.step()
        sched.step()

        if rank == 0 and ema is not None:
            decay = min(0.996, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                sd = base_model.state_dict()
                for k in ema:
                    ema[k].lerp_(sd[k], 1.0 - decay)
            if step % 100 == 0 or step == 1:
                print(f"[train_aff18] step {step:4d}/{args.steps} loss={loss_val:.4f} ({(time.time() - t0) / step:.2f}s/step)", flush=True)

        if step % max(1, int(args.eval_every)) == 0 or step == args.steps:
            if is_ddp:
                dist.barrier()
            if rank == 0 and ema is not None:
                cur_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
                full_ema = {**cur_sd, **ema}
                base_model.load_state_dict(full_ema, strict=False)
                ev = evaluate_validation_cubes(base_model, va_rec, dev)
                ev["step"] = step
                history.append(ev)
                sc = 0.5 * ev["all"]["dice"] + 0.5 * ev["all"]["gap_sep_f1"] + 0.15 * ev["all"]["aff_margin"]
                print(f"[train_aff18] VAL@{step}: {ev['all']} (score={sc:.4f})", flush=True)
                if sc >= best_score:
                    best_score = sc
                    save_safetensors_state(full_ema, out_dir / "atlas_aff18_best.safetensors")
                base_model.load_state_dict(cur_sd, strict=False)
            if is_ddp:
                dist.barrier()

    if rank == 0:
        (out_dir / "metrics.json").write_text(
            json.dumps({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "best_score": best_score, "history": history}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[train_aff18] DONE in {time.time() - t0:.1f}s -> {out_dir / 'atlas_aff18_best.safetensors'}", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
