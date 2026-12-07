"""Standalone MIT Multi-GPU DDP Trainer for Clean-Aff18-Open v1.1.

Cleaned standalone pure-MIT re-implementation of the two-branch DDP training loop for
`CleanAff18OpenNet` initialized from official ScrollPrize DINOvol
(`scrollprize/dinovol_ps8_9.6um_101626`, `teacher_305k.pt`) strictly on the two-branch
clean-lineage manifest built by `build_clean_aff18_open.py`:
  - Branch A (50/50 scroll-balanced `PHerc1667` + pre-GP2027 `PHerc0009B`):
    band BCE+Dice + inter-sheet gap BCE + sign-invariant normal cosine + 18-ch same-sheet affinity BCE.
  - Branch B (unlabeled non-GP2027 native `113/116 keV` CT, zero `.tifxyz`):
    classical 3D Structure Tensor normal supervision (`w_norm_st=0.5`, `w_aff_same_st=0.0`).

Note: This standalone release script omits the internal held-out validation/selection harness used
during internal training (which selected the released EMA step-600 checkpoint) and exports periodic
EMA checkpoints directly to pure `safetensors` (zero pickle, zero optimizer state, zero local paths).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from vesuvius_surface_toolkit.models.clean_aff18_open import (
    AFF_OFFSETS,
    CleanAff18OpenNet,
    _normalize_clean_aff18_state_dict,
    export_clean_aff18_safetensors,
    normalize_ct_for_clean_aff18,
)
from vesuvius_surface_toolkit.training.build_clean_aff18_open import (
    EXCLUDED_SCROLLS,
    GP2027_RESERVED_SCROLLS,
    normalize_scroll_id,
)


def compute_affinity_loss(
    aff_logits: torch.Tensor,
    nid: torch.Tensor,
    neg_weight: float = 4.0,
) -> torch.Tensor:
    """18-channel multi-scale 3D same-sheet affinity BCE loss directly from instance IDs `nid`."""
    _, _, D, H, W = aff_logits.shape
    total_loss = aff_logits.sum() * 0.0
    n_valid_ch = 0
    for ch, (dz, dy, dx) in enumerate(AFF_OFFSETS):
        z0, z1 = max(0, -dz), min(D, D - dz)
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        na = nid[:, z0:z1, y0:y1, x0:x1]
        nb = nid[:, z0 + dz : z1 + dz, y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        valid = (na >= 0) & (nb >= 0)
        if not valid.any():
            continue
        logits_c = aff_logits[:, ch, z0:z1, y0:y1, x0:x1][valid].float()
        same = (na == nb)[valid]
        y = same.float()
        w = torch.where(same, torch.ones_like(y), torch.full_like(y, float(neg_weight)))
        bce = F.binary_cross_entropy_with_logits(logits_c, y, reduction="none")
        total_loss = total_loss + (bce * w).sum() / w.sum().clamp_min(1.0)
        n_valid_ch += 1
    return total_loss / float(n_valid_ch) if n_valid_ch > 0 else total_loss


def compute_branch_a_loss(
    out: dict[str, torch.Tensor],
    target_band: torch.Tensor,
    code: torch.Tensor,
    normal_gt: torch.Tensor,
    nid: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Combined 4-head Branch A loss with untraced bright papyrus (`code == 3`) masked out of band/gap."""
    band_log = out["band_logits"].squeeze(1).float()
    gap_log = out["gap_logits"].squeeze(1).float()

    valid_mask = (code != 3).float()
    valid_denom = valid_mask.sum().clamp_min(1.0)

    y_band = torch.where(code == 2, torch.zeros_like(target_band), target_band).float()
    band_bce = (F.binary_cross_entropy_with_logits(band_log, y_band, reduction="none") * valid_mask).sum() / valid_denom
    p_band = torch.sigmoid(band_log) * valid_mask
    y_band_m = y_band * valid_mask
    inter = (p_band * y_band_m).sum()
    band_dice = 1.0 - (2.0 * inter + 1.0) / (p_band.sum() + y_band_m.sum() + 1.0)
    loss_band = band_bce + 0.5 * band_dice

    y_gap = (code == 2).float()
    gap_pw = torch.tensor(6.0, device=gap_log.device, dtype=torch.float32)
    loss_gap = (
        F.binary_cross_entropy_with_logits(gap_log, y_gap, pos_weight=gap_pw, reduction="none") * valid_mask
    ).sum() / valid_denom

    n_mag = normal_gt.norm(dim=1)
    n_mask = (n_mag > 0.5) & (code == 1)
    if n_mask.any():
        n_pred = F.normalize(out["normal_raw"].float(), p=2, dim=1, eps=1e-5)
        n_gt_u = F.normalize(normal_gt.float(), p=2, dim=1, eps=1e-5)
        loss_norm = (1.0 - (n_pred * n_gt_u).sum(dim=1)[n_mask].abs()).mean()
    else:
        loss_norm = band_log.sum() * 0.0

    loss_aff = compute_affinity_loss(out["aff_logits"], nid, neg_weight=4.0)
    total = loss_band + 0.5 * loss_gap + 0.5 * loss_norm + 1.5 * loss_aff
    return {
        "loss": total,
        "band": loss_band.detach(),
        "gap": loss_gap.detach(),
        "norm": loss_norm.detach(),
        "aff": loss_aff.detach(),
    }


def compute_branch_b_st_loss(
    out: dict[str, torch.Tensor],
    ct_u8: torch.Tensor,
    st_norm: torch.Tensor,
    st_cplane: torch.Tensor,
    st_otsu: torch.Tensor,
    *,
    w_norm_st: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Branch B classical 3D Structure-Tensor normal supervision (`n_unit` only)."""
    zero = out["normal_raw"].sum() * 0.0
    otsu_b = st_otsu.view(-1, 1, 1, 1).to(ct_u8.device)
    st_mask = (st_cplane >= 0.70) & (ct_u8.to(torch.int32) >= (otsu_b + 6)) & (st_norm.norm(dim=1) > 0.5)
    if st_mask.any():
        n_pred = F.normalize(out["normal_raw"].float(), p=2, dim=1, eps=1e-5)
        n_st = F.normalize(st_norm.float(), p=2, dim=1, eps=1e-5)
        loss_norm_st = (1.0 - (n_pred * n_st).sum(dim=1)[st_mask].abs()).mean()
    else:
        loss_norm_st = zero
    return {"loss": float(w_norm_st) * loss_norm_st, "norm_st": loss_norm_st.detach()}


def validate_manifest_and_split(
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fail-closed verification blocking excluded scrolls and legacy non-open manifests."""
    m_low = str(manifest_path).replace("\\", "/").lower()
    if "atlas" in m_low:
        raise ValueError(f"BLOCKED manifest '{manifest_path}': legacy non-open datasets are forbidden.")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr_a, va_a, tr_b, va_b = [], [], [], []
    counts: Counter[str] = Counter()
    for rec in raw:
        sc = normalize_scroll_id(str(rec.get("scroll", "")))
        if sc in EXCLUDED_SCROLLS or "gp2027" in sc.lower():
            raise ValueError(f"BLOCKED excluded scroll '{sc}' in manifest: {rec}")
        branch = str(rec.get("branch", "A"))
        part = str(rec.get("part", "train"))
        counts[f"{branch}:{sc}:{part}"] += 1
        if branch == "B_native_st":
            (tr_b if part == "train" else va_b).append(rec)
        else:
            (tr_a if part == "train" else va_a).append(rec)
    zero_gp2027 = all(
        normalize_scroll_id(str(r.get("scroll", ""))) not in GP2027_RESERVED_SCROLLS
        and "gp2027" not in normalize_scroll_id(str(r.get("scroll", ""))).lower()
        for r in raw
    )
    prov = {
        "zero_gp2027_scrolls": zero_gp2027,
        "train_branch_a": len(tr_a),
        "val_branch_a": len(va_a),
        "train_branch_b": len(tr_b),
        "val_branch_b": len(va_b),
        "counts": dict(sorted(counts.items())),
    }
    return tr_a, va_a, tr_b, va_b, prov


class BranchADataset(Dataset):
    """Scroll-balanced Branch A dataset with hard-gap oversampling and 3D flip/transpose/intensity augmentation."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        n_samples: int,
        augment: bool = True,
        seed: int = 970528,
        balance_scrolls: bool = True,
        base_dir: Path | None = None,
    ) -> None:
        self.records = records
        self.n_samples = int(n_samples)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.base_dir = base_dir
        self.probs: np.ndarray | None = None
        if augment and len(records) > 0:
            if balance_scrolls:
                groups: dict[str, list[int]] = {}
                for i, r in enumerate(records):
                    groups.setdefault(normalize_scroll_id(str(r.get("scroll", "unknown"))), []).append(i)
                probs = np.zeros(len(records), dtype=np.float64)
                per_mass = 1.0 / float(len(groups))
                for _, idxs in sorted(groups.items()):
                    hs = np.array([float(records[i].get("curv", 0.0)) + 10.0 * float(records[i].get("gap", 0.0)) for i in idxs])
                    w = np.where(hs >= np.percentile(hs, 70), 3.0, 1.0)
                    w = w / w.sum()
                    for k, rec_i in enumerate(idxs):
                        probs[rec_i] = per_mass * float(w[k])
                self.probs = probs / probs.sum()
            else:
                hs = np.array([float(r.get("curv", 0.0)) + 10.0 * float(r.get("gap", 0.0)) for r in records])
                w = np.where(hs >= np.percentile(hs, 70), 3.0, 1.0)
                self.probs = w / w.sum()

    def __len__(self) -> int:
        return self.n_samples if self.augment else len(self.records)

    def __getitem__(self, idx: int):
        if self.augment:
            rng = np.random.default_rng(self.seed + idx * 1009)
            ri = int(rng.choice(len(self.records), p=self.probs))
        else:
            rng = None
            ri = idx
        rec_path = Path(self.records[ri]["path"])
        if not rec_path.is_absolute() and self.base_dir is not None:
            rec_path = self.base_dir / rec_path
        with np.load(rec_path) as d:
            ct = d["ct"].astype(np.float32)
            tgt = d["target"].astype(np.float32) / 255.0
            code = d["code"].astype(np.uint8)
            norm = d["normal"].astype(np.float32) / 127.0
            nid = d["nid"].astype(np.int32)

        if self.augment and rng is not None:
            if rng.random() < 0.5:
                ct, tgt, code, nid = ct[::-1].copy(), tgt[::-1].copy(), code[::-1].copy(), nid[::-1].copy()
                norm = norm[:, ::-1].copy()
                norm[2] = -norm[2]
            if rng.random() < 0.5:
                ct, tgt, code, nid = ct[:, ::-1].copy(), tgt[:, ::-1].copy(), code[:, ::-1].copy(), nid[:, ::-1].copy()
                norm = norm[:, :, ::-1].copy()
                norm[1] = -norm[1]
            if rng.random() < 0.5:
                ct, tgt, code, nid = ct[:, :, ::-1].copy(), tgt[:, :, ::-1].copy(), code[:, :, ::-1].copy(), nid[:, :, ::-1].copy()
                norm = norm[:, :, :, ::-1].copy()
                norm[0] = -norm[0]
            if rng.random() < 0.5:
                ct, tgt, code, nid = ct.transpose(0, 2, 1).copy(), tgt.transpose(0, 2, 1).copy(), code.transpose(0, 2, 1).copy(), nid.transpose(0, 2, 1).copy()
                norm = norm.transpose(0, 1, 3, 2).copy()[[1, 0, 2]].copy()
            if rng.random() < 0.75:
                gain = float(rng.uniform(0.75, 1.25))
                bias = float(rng.uniform(-15.0, 15.0))
                noise = rng.normal(0.0, float(rng.uniform(1.0, 7.0)), size=ct.shape).astype(np.float32)
                ct = np.clip(ct * gain + bias + noise, 0.0, 255.0)

        ct_t = normalize_ct_for_clean_aff18(torch.from_numpy(ct)).unsqueeze(0)
        return ct_t, torch.from_numpy(tgt), torch.from_numpy(code), torch.from_numpy(norm), torch.from_numpy(nid)


class BranchBStructureTensorDataset(Dataset):
    """Unlabeled native `113/116 keV` CT + classical 3D Structure Tensor dataset (zero `.tifxyz`)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        n_samples: int,
        augment: bool = True,
        seed: int = 970528,
        base_dir: Path | None = None,
    ) -> None:
        self.records = records
        self.n_samples = int(n_samples)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.base_dir = base_dir

    def __len__(self) -> int:
        return self.n_samples if self.augment else len(self.records)

    def __getitem__(self, idx: int):
        if self.augment:
            rng = np.random.default_rng(self.seed + idx * 1013 + 17)
            ri = int(rng.integers(0, len(self.records)))
        else:
            rng = None
            ri = idx
        rec_path = Path(self.records[ri]["path"])
        if not rec_path.is_absolute() and self.base_dir is not None:
            rec_path = self.base_dir / rec_path
        with np.load(rec_path) as d:
            ct_u8 = d["ct"].astype(np.uint8)
            st_norm = d["st_normal"].astype(np.float32) / 127.0
            st_cp = d["st_cplane"].astype(np.float32) / 255.0
            st_otsu = int(d["st_otsu"])
        ct = ct_u8.astype(np.float32)
        if self.augment and rng is not None:
            if rng.random() < 0.5:
                ct, ct_u8, st_cp = ct[::-1].copy(), ct_u8[::-1].copy(), st_cp[::-1].copy()
                st_norm = st_norm[:, ::-1].copy()
                st_norm[2] = -st_norm[2]
            if rng.random() < 0.5:
                ct, ct_u8, st_cp = ct[:, ::-1].copy(), ct_u8[:, ::-1].copy(), st_cp[:, ::-1].copy()
                st_norm = st_norm[:, :, ::-1].copy()
                st_norm[1] = -st_norm[1]
            if rng.random() < 0.5:
                ct, ct_u8, st_cp = ct[:, :, ::-1].copy(), ct_u8[:, :, ::-1].copy(), st_cp[:, :, ::-1].copy()
                st_norm = st_norm[:, :, :, ::-1].copy()
                st_norm[0] = -st_norm[0]
            if rng.random() < 0.5:
                ct, ct_u8, st_cp = ct.transpose(0, 2, 1).copy(), ct_u8.transpose(0, 2, 1).copy(), st_cp.transpose(0, 2, 1).copy()
                st_norm = st_norm.transpose(0, 1, 3, 2).copy()[[1, 0, 2]].copy()
            if rng.random() < 0.65:
                gain = float(rng.uniform(0.82, 1.18))
                bias = float(rng.uniform(-12.0, 12.0))
                noise = rng.normal(0.0, float(rng.uniform(1.0, 5.0)), size=ct.shape).astype(np.float32)
                ct = np.clip(ct * gain + bias + noise, 0.0, 255.0)
        ct_t = normalize_ct_for_clean_aff18(torch.from_numpy(ct)).unsqueeze(0)
        return ct_t, torch.from_numpy(ct_u8), torch.from_numpy(st_norm), torch.from_numpy(st_cp), torch.tensor(st_otsu, dtype=torch.int32)


def load_dinovol_305k_backbone_weights(model: CleanAff18OpenNet, ckpt_path: Path) -> None:
    """Initialize `model.backbone` strictly from official `scrollprize/dinovol_ps8_9.6um_101626` (`teacher_305k.pt`)."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if "evaluation_backbone" in raw:
        src = raw["evaluation_backbone"]
    elif "teacher" in raw:
        t = raw["teacher"]
        src = {k[len("backbone.") :] : v for k, v in t.items() if k.startswith("backbone.")} or t
    else:
        src = raw
    prefixed = {f"backbone.{k}": v for k, v in src.items()}
    normed = _normalize_clean_aff18_state_dict(prefixed)
    bb_sd = {k[len("backbone.") :] : v for k, v in normed.items() if k.startswith("backbone.")}
    model.backbone.load_state_dict(bb_sd, strict=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Clean-Aff18-Open v1.1 on multi-GPU DDP.")
    ap.add_argument("--manifest", type=Path, required=True, help="Path to clean-lineage manifest JSON.")
    ap.add_argument("--dinovol-ckpt", type=Path, required=True, help="Path to scrollprize/dinovol_ps8_9.6um_101626 teacher_305k.pt.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints & metrics.")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-per-gpu", type=int, default=6)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--backbone-lr", type=float, default=1e-4)
    ap.add_argument("--w-norm-st", type=float, default=0.5)
    ap.add_argument("--balance-branch-a-scrolls", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=970528)
    args = ap.parse_args(argv)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    tr_a, va_a, tr_b, va_b, prov = validate_manifest_and_split(args.manifest)
    use_branch_b = len(tr_b) > 0 and args.w_norm_st > 0.0

    base_model = CleanAff18OpenNet()
    load_dinovol_305k_backbone_weights(base_model, args.dinovol_ckpt)
    base_model = base_model.to(device)
    model = DDP(base_model, device_ids=[local_rank], find_unused_parameters=True)

    bb_params = [p for n, p in base_model.named_parameters() if n.startswith("backbone.")]
    head_params = [p for n, p in base_model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.backbone_lr, "weight_decay": 1e-4}, {"params": head_params, "lr": args.lr, "weight_decay": 1e-4}]
    )
    warmup = min(80, max(10, args.steps // 12))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / float(max(1, args.steps - warmup))))),
    )
    ema = {k: v.detach().clone() for k, v in base_model.state_dict().items() if v.is_floating_point()} if rank == 0 else None

    bs_a = max(1, args.batch_per_gpu // 2) if use_branch_b else args.batch_per_gpu
    bs_b = max(1, args.batch_per_gpu - bs_a) if use_branch_b else 0
    manifest_dir = args.manifest.resolve().parent
    it_a = iter(
        DataLoader(
            BranchADataset(tr_a, n_samples=args.steps * bs_a + 64, augment=True, seed=args.seed + rank * 10000, balance_scrolls=args.balance_branch_a_scrolls, base_dir=manifest_dir),
            batch_size=bs_a, shuffle=False, num_workers=4, pin_memory=True, drop_last=True,
        )
    )
    it_b = (
        iter(
            DataLoader(
                BranchBStructureTensorDataset(tr_b, n_samples=args.steps * bs_b + 64, augment=True, seed=args.seed + rank * 10000 + 777, base_dir=manifest_dir),
                batch_size=bs_b, shuffle=False, num_workers=4, pin_memory=True, drop_last=True,
            )
        )
        if use_branch_b
        else None
    )

    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ct_a, tgt_a, code_a, norm_a, nid_a = [v.to(device, non_blocking=True) for v in next(it_a)]
        if it_b is not None:
            ct_b, ct_u8_b, st_n_b, st_cp_b, st_o_b = [v.to(device, non_blocking=True) for v in next(it_b)]
            ct_cat = torch.cat([ct_a, ct_b], dim=0)
        else:
            ct_cat = ct_a
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_cat = model(ct_cat)
            if it_b is not None:
                out_a = {k: v[: ct_a.shape[0]] for k, v in out_cat.items()}
                out_b = {k: v[ct_a.shape[0] :] for k, v in out_cat.items()}
                loss = compute_branch_a_loss(out_a, tgt_a, code_a, norm_a, nid_a)["loss"] + compute_branch_b_st_loss(
                    out_b, ct_u8_b, st_n_b, st_cp_b, st_o_b, w_norm_st=args.w_norm_st
                )["loss"]
            else:
                loss = compute_branch_a_loss(out_cat, tgt_a, code_a, norm_a, nid_a)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if rank == 0 and ema is not None:
            decay = min(0.992, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                sd = base_model.state_dict()
                for k in ema:
                    ema[k].lerp_(sd[k], 1.0 - decay)
            if step % args.eval_every == 0 or step == args.steps:
                pt_out = args.out_dir / f"ema_step{step}.pt"
                torch.save({"ema": ema, "step": step, "provenance": prov}, pt_out)
                st_out = args.out_dir / f"clean_aff18_open_step{step}.safetensors"
                export_clean_aff18_safetensors(pt_out, st_out)
                print(f"[CLEAN-AFF18-OPEN | world={world}] step={step}/{args.steps} loss={float(loss):.4f} elapsed={time.time()-t0:.1f}s -> {st_out.name}", flush=True)

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
