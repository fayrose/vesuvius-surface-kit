"""Clean parameterized ATLAS-15k NPZ dataset & P2-Bench evaluator (MIT License, zero hardcoded paths)."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from vesuvius_surface_toolkit.models.atlas_plus import AFF_OFFSETS


class P2Dataset(Dataset):
    """ATLAS-15k 128^3 training dataset returning raw float32 [0..255] CT + band/normal/nid/offset targets."""

    def __init__(self, records: list[dict], augment: bool = True, scale_lowsnr: bool = False) -> None:
        self.records = records
        self.augment = augment
        self.scale_lowsnr = scale_lowsnr

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        p = self.records[idx]["path"]
        with np.load(p) as z:
            ct = z["ct"]
            target = z["target"]
            code = z["code"]
            normal = z["normal"].astype(np.float32) / 127.0
            nid = z["nid"]
            center_off = z["center_off"].astype(np.float32) / 16.0

        if self.augment:
            rng = np.random.default_rng()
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
                ct_f = 255.0 * np.power(np.clip(ct_f / 255.0, 0, 1), rng.uniform(0.8, 1.25)) * rng.uniform(0.85, 1.15)
                ct_f = np.clip(ct_f + rng.normal(0, rng.uniform(0, 6), ct_f.shape), 0, 255).astype(np.float32)
            if self.scale_lowsnr and rng.random() < 0.35:
                ct_f = np.clip(ct_f + rng.normal(0, rng.uniform(4.0, 12.0), ct_f.shape), 0, 255).astype(np.float32)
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


@torch.inference_mode()
def evaluate_p2_bench(model: torch.nn.Module, val_records: list[dict], device: torch.device) -> dict:
    """Locked P2-Bench evaluation stratified into ALL vs HARD (top-30% curvature + tight-gap)."""
    model.eval()
    hard_scores = [r["curv"] + 10.0 * r["gap"] for r in val_records]
    hard_thr = float(np.percentile(hard_scores, 70)) if hard_scores else 0.0
    stats = {
        k: dict(inter=0.0, pred=0.0, true=0.0, gap_tp=0.0, gap_fp=0.0, gap_fn=0.0, aff_same_s=0.0, aff_same_n=0.0, aff_diff_s=0.0, aff_diff_n=0.0)
        for k in ("all", "hard")
    }
    for r, hs in zip(val_records, hard_scores):
        with np.load(r["path"]) as z:
            ct = torch.from_numpy(z["ct"].astype(np.float32))[None].to(device)
            tgt = torch.from_numpy(z["target"].astype(np.float32) / 255.0).to(device)
            code = torch.from_numpy(z["code"]).to(device)
            nid = torch.from_numpy(z["nid"]).to(device)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=(device.type == "cuda")):
            b_log, _, aff_log, _ = model(ct)
        b_bin = torch.sigmoid(b_log[0, 0]) >= 0.5
        sup = code > 0
        truth = (tgt >= 0.5) & sup
        gap_mask = code == 2
        gap_true = gap_mask & (tgt < 0.5)
        gap_pred = gap_mask & (~b_bin)

        as_s = as_n = ad_s = ad_n = 0.0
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
                val = (na >= 0) & (nb >= 0)
                if not val.any():
                    continue
                pch = ap[ch, z0a:z1a, y0a:y1a, x0a:x1a]
                sm, dm = val & (na == nb), val & (na != nb)
                if sm.any():
                    as_s += float(pch[sm].sum()); as_n += float(sm.sum())
                if dm.any():
                    ad_s += float(pch[dm].sum()); ad_n += float(dm.sum())

        keys = ("all", "hard") if hs >= hard_thr else ("all",)
        for k in keys:
            s = stats[k]
            s["inter"] += float((b_bin & truth).sum())
            s["pred"] += float((b_bin & sup).sum())
            s["true"] += float(truth.sum())
            s["gap_tp"] += float((gap_pred & gap_true).sum())
            s["gap_fp"] += float((gap_pred & (~gap_true)).sum())
            s["gap_fn"] += float(((~gap_pred) & gap_true).sum())
            s["aff_same_s"] += as_s; s["aff_same_n"] += as_n
            s["aff_diff_s"] += ad_s; s["aff_diff_n"] += ad_n

    out = {}
    for k, s in stats.items():
        dice = 2.0 * s["inter"] / max(s["pred"] + s["true"], 1.0)
        gf1 = 2.0 * s["gap_tp"] / max(2.0 * s["gap_tp"] + s["gap_fp"] + s["gap_fn"], 1.0)
        same_m = s["aff_same_s"] / max(s["aff_same_n"], 1.0)
        diff_m = s["aff_diff_s"] / max(s["aff_diff_n"], 1.0)
        out[k] = dict(dice=round(dice, 4), gap_sep_f1=round(gf1, 4), aff_margin=round(same_m - diff_m, 4))
    return out
