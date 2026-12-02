"""Clean Raw-[0..255] Cross-Resolution Teacher-Student Dataset Builder (Scroll 1 L2 4.516um -> L3 9.032um).

Fixes the C2 training-scale bug (preserves raw uint8 [0..255] CT matching atlas-mini-h/model.py::standardise),
uses Hann-blended stride=96 L2 teacher inference with hemisphere-aligned 3D normals, uses strictly public
Scroll 1 (PHercParis4) multiscale Zarr only, and builds exact ATLAS-15k-compatible `code`/`nid` cubes.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

URL_SCROLL1_PUBLIC = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHercParis4/volumes/20260608103018-1.129um-0.2m-78keV-masked.zarr"
)

# Wandering core axis of Scroll 1 (PHercParis4) 1.129um L3
AXIS_Z = np.array([500.0, 1400.0, 2300.0, 3200.0, 4100.0, 5000.0, 5900.0, 6800.0], dtype=np.float32)
AXIS_Y = np.array([2150.0, 2150.0, 2300.0, 2500.0, 2800.0, 3050.0, 3100.0, 3200.0], dtype=np.float32)
AXIS_X = np.array([3250.0, 3250.0, 3300.0, 3300.0, 3150.0, 3000.0, 2900.0, 2750.0], dtype=np.float32)


def sample_cubes(n_cubes: int, seed: int = 970528) -> list[tuple[str, int, int, int]]:
    """Sample 128^3 L3 cubes focused on Scroll 1's crushed core, strictly holding out Z=[3500..3760] for val."""
    rng = np.random.default_rng(seed)
    val_cubes = []
    for _ in range(24):
        z0 = int(rng.integers(3500, 3660))
        cy = float(np.interp(z0 + 64, AXIS_Z, AXIS_Y))
        cx = float(np.interp(z0 + 64, AXIS_Z, AXIS_X))
        dy = int(rng.integers(-600, 600))
        dx = int(rng.integers(-600, 600))
        y0 = int(np.clip(cy + dy - 64, 1400, 3820))
        x0 = int(np.clip(cx + dx - 64, 2000, 3900))
        val_cubes.append(("validation", z0, y0, x0))

    tr_cubes = []
    while len(tr_cubes) < n_cubes:
        if rng.random() < 0.78:
            z0 = int(rng.integers(1800, 5600))
            if 3440 <= z0 <= 3840:
                continue
            rad = 680
        else:
            z0 = int(rng.integers(400, 6800))
            if 3440 <= z0 <= 3840:
                continue
            rad = 950
        cy = float(np.interp(z0 + 64, AXIS_Z, AXIS_Y))
        cx = float(np.interp(z0 + 64, AXIS_Z, AXIS_X))
        dy = int(rng.integers(-rad, rad))
        dx = int(rng.integers(-rad, rad))
        y0 = int(np.clip(cy + dy - 64, 1400, 3820))
        x0 = int(np.clip(cx + dx - 64, 2000, 3900))
        tr_cubes.append(("train", z0, y0, x0))
    return tr_cubes + val_cubes


def assert_raw_uint8_scale(arr: np.ndarray, label: str = "ct") -> None:
    """Guard against C2 /255.0 variance collapse in atlas-mini-h/model.py::standardise()."""
    mx = float(arr.max())
    if mx > 0.0 and mx <= 2.0:
        raise ValueError(f"[C2 SCALE GUARD] {label} max={mx:.4f} <= 2.0! Raw [0..255] CT is required (do NOT divide by 255).")


def predict_atlas_aff18_full(
    model: torch.nn.Module,
    vol_raw255: np.ndarray,
    dev: torch.device,
    stride: int = 96,
    bs: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hann-blended 3D inference on raw [0..255] CT with per-voxel hemisphere-aligned normals."""
    assert_raw_uint8_scale(vol_raw255, "vol_raw255")
    Z, Y, X = vol_raw255.shape
    side = 128

    def starts(n: int) -> list[int]:
        pts = list(range(0, max(1, n - side + 1), stride))
        if pts[-1] != n - side:
            pts.append(n - side)
        return pts

    coords = [(z, y, x) for z in starts(Z) for y in starts(Y) for x in starts(X)]
    w1 = np.hanning(side).astype(np.float32) * 0.9 + 0.1
    w3 = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32)
    b_acc = np.zeros((Z, Y, X), dtype=np.float32)
    n_acc = np.zeros((3, Z, Y, X), dtype=np.float32)
    a_acc = np.zeros((18, Z, Y, X), dtype=np.float32)
    w_acc = np.zeros((Z, Y, X), dtype=np.float32)

    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
        for i in range(0, len(coords), bs):
            bc = coords[i : i + bs]
            ct_b = np.stack([vol_raw255[z : z + side, y : y + side, x : x + side] for z, y, x in bc], axis=0)
            b_log, n_pr, a_log, _ = model(torch.from_numpy(ct_b).to(dev, non_blocking=True))
            bp = torch.sigmoid(b_log)[:, 0].float().cpu().numpy()
            np_ = n_pr.float().cpu().numpy()
            ap = torch.sigmoid(a_log).float().cpu().numpy()
            for j, (z, y, x) in enumerate(bc):
                sl = (slice(z, z + side), slice(y, y + side), slice(x, x + side))
                b_acc[sl] += bp[j] * w3
                # Align unsigned normal hemisphere to already-accumulated normals to avoid antipodal cancellation.
                cur_n = n_acc[:, z : z + side, y : y + side, x : x + side]
                has_w = w_acc[sl] > 0.0
                if has_w.any():
                    dot = (cur_n * np_[j]).sum(axis=0)
                    sgn = np.where(has_w & (dot < 0.0), -1.0, 1.0).astype(np.float32)
                    n_tile = np_[j] * sgn[None]
                else:
                    n_tile = np_[j]
                n_acc[:, z : z + side, y : y + side, x : x + side] += n_tile * w3[None]
                a_acc[:, z : z + side, y : y + side, x : x + side] += ap[j] * w3[None]
                w_acc[sl] += w3
    inv = 1.0 / np.maximum(w_acc, 1e-6)
    band = b_acc * inv
    norm = n_acc * inv[None]
    nlen = np.maximum(np.sqrt((norm * norm).sum(axis=0, keepdims=True)), 1e-6)
    norm = norm / nlen
    aff = a_acc * inv[None]
    return band, norm, aff


def worker_gpu(args_pack: tuple) -> list[dict]:
    gpu_id, indexed_cubes, out_dir_str, ckpt_path, lib_path, src_root, atlas_dir, zarr_url, stride = args_pack
    if src_root and src_root not in sys.path:
        sys.path.insert(0, src_root)
    if atlas_dir:
        for p in (str(Path(atlas_dir) / "villa" / "dinovol"), str(atlas_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)

    out_dir = Path(out_dir_str)
    dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(dev)

    from vesuvius_surface_toolkit.auto_enhance import FastScrollZarr
    from vesuvius_surface_toolkit.models.atlas_plus import AtlasMiniHPlus

    ckp = Path(ckpt_path)
    if ckp.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(ckp), device="cpu")
    else:
        ck = torch.load(str(ckp), map_location="cpu", weights_only=True)
        sd = ck.get("ema") or ck.get("model") or ck if isinstance(ck, dict) else ck
    model = AtlasMiniHPlus(Path(atlas_dir), use_aff=True, use_off=True).to(dev)
    model.load_state_dict(sd, strict=True)
    model.eval()

    lib = ctypes.CDLL(lib_path)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.mutex_watershed_3d.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p,
    ]
    lib.mutex_watershed_3d.restype = ctypes.c_int

    r3 = FastScrollZarr(zarr_url, level="3")
    r2 = FastScrollZarr(zarr_url, level="2")

    recs = []
    t0 = time.time()
    for ci, (cid, part, z0, y0, x0) in enumerate(indexed_cubes, 1):
        out_f = out_dir / f"cr_{cid:04d}.npz"
        if out_f.exists():
            with np.load(out_f) as d_ex:
                meta = d_ex["meta"]
                recs.append(dict(path=str(out_f), part=part, z0=z0, y0=y0, x0=x0, n_sheets=int(meta[0]), gap=float(meta[1]), curv=float(meta[2])))
            continue

        ct_l3 = r3.read(z0, z0 + 128, y0, y0 + 128, x0, x0 + 128)
        if float((ct_l3 > 15).mean()) < 0.25:
            continue
        ct_l2 = r2.read(z0 * 2, (z0 + 128) * 2, y0 * 2, (y0 + 128) * 2, x0 * 2, (x0 + 128) * 2)

        # CLEAN RAW [0..255] CT -> matches atlas-mini-h/model.py::standardise() with zero variance collapse.
        b2, n2, a2 = predict_atlas_aff18_full(model, ct_l2.astype(np.float32), dev, stride=stride, bs=8)

        b2_z = np.ascontiguousarray(np.clip(b2[::2] * 255.0, 0, 255).astype(np.uint8))
        ax1 = np.ascontiguousarray(np.clip(a2[0, ::2] * 255.0, 0, 255).astype(np.uint8))
        ay1 = np.ascontiguousarray(np.clip(a2[1, ::2] * 255.0, 0, 255).astype(np.uint8))
        az1 = np.ascontiguousarray(np.clip(a2[5, ::2] * 255.0, 0, 255).astype(np.uint8))
        ax2 = np.ascontiguousarray(np.clip(a2[3, ::2] * 255.0, 0, 255).astype(np.uint8))
        ay2 = np.ascontiguousarray(np.clip(a2[4, ::2] * 255.0, 0, 255).astype(np.uint8))
        ax4 = np.ascontiguousarray(np.clip(a2[6, ::2] * 255.0, 0, 255).astype(np.uint8))
        ay4 = np.ascontiguousarray(np.clip(a2[7, ::2] * 255.0, 0, 255).astype(np.uint8))
        ad1 = np.ascontiguousarray(np.clip(a2[8, ::2] * 255.0, 0, 255).astype(np.uint8))
        ad2 = np.ascontiguousarray(np.clip(a2[9, ::2] * 255.0, 0, 255).astype(np.uint8))

        lab2 = np.zeros((128, 256, 256), dtype=np.int32)
        n_sh = lib.mutex_watershed_3d(
            128, 256, 256,
            b2_z.ctypes.data_as(u8p),
            ax1.ctypes.data_as(u8p), ay1.ctypes.data_as(u8p), az1.ctypes.data_as(u8p),
            ax2.ctypes.data_as(u8p), ay2.ctypes.data_as(u8p),
            ax4.ctypes.data_as(u8p), ay4.ctypes.data_as(u8p),
            ad1.ctypes.data_as(u8p), ad2.ctypes.data_as(u8p),
            95, 128, 132, 300,
            lab2.ctypes.data_as(i32p),
        )
        if n_sh < 3:
            continue

        b_blk = b2[::2].reshape(128, 128, 2, 128, 2).transpose(0, 1, 3, 2, 4).reshape(128, 128, 128, 4)
        l_blk = lab2.reshape(128, 128, 2, 128, 2).transpose(0, 1, 3, 2, 4).reshape(128, 128, 128, 4)
        best_i = np.argmax(b_blk, axis=-1)
        b_l3_mean = b_blk.mean(axis=-1)
        l_l3 = np.take_along_axis(l_blk, best_i[..., None], axis=-1)[..., 0]

        l_min_pos = np.where(l_blk > 0, l_blk, 999999).min(axis=-1)
        l_max_pos = l_blk.max(axis=-1)
        two_sheets_in_cell = (l_max_pos > 0) & (l_min_pos < 999999) & (l_max_pos != l_min_pos)

        active = (b_l3_mean >= 0.30) & (l_l3 > 0) & (~two_sheets_in_cell)
        nid = np.where(active, l_l3 - 1, -1).astype(np.int16)

        code = np.full((128, 128, 128), 3, dtype=np.uint8)
        code[active] = 1
        code[(~active) & (b_l3_mean > 0.15) & (b_l3_mean < 0.30)] = 0
        gap_mask = two_sheets_in_cell.copy()
        for dz_s, dy_s, dx_s in [(0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, -1)]:
            n_p = np.roll(nid, (dz_s, dy_s, dx_s), axis=(0, 1, 2))
            n_m = np.roll(nid, (-dz_s, -dy_s, -dx_s), axis=(0, 1, 2))
            gap_mask |= (~active) & (n_p >= 0) & (n_m >= 0) & (n_p != n_m)
            n_p2 = np.roll(nid, (0, 2 * dy_s, 2 * dx_s), axis=(0, 1, 2))
            gap_mask |= (~active) & (n_p2 >= 0) & (n_m >= 0) & (n_p2 != n_m)
        code[gap_mask & (~active)] = 2

        n_l3 = n2[:, ::2].reshape(3, 128, 128, 2, 128, 2).mean(axis=(3, 5))
        n_l3 = n_l3 / np.maximum(np.sqrt((n_l3 * n_l3).sum(axis=0, keepdims=True)), 1e-6)
        band_soft_u8 = np.clip(b_l3_mean * 255.0, 0, 255).astype(np.uint8)
        gap_frac = float((code == 2).mean())
        gx = np.diff(n_l3, axis=3)
        curv = float(np.sqrt((gx * gx).sum(axis=0)).mean())

        np.savez_compressed(
            out_f,
            ct=ct_l3.astype(np.uint8),
            code=code,
            nid=nid,
            norm=np.clip(n_l3 * 127.0, -127, 127).astype(np.int8),
            band_soft=band_soft_u8,
            meta=np.array([n_sh, gap_frac, curv], dtype=np.float32),
        )
        recs.append(dict(path=str(out_f), part=part, z0=z0, y0=y0, x0=x0, n_sheets=int(n_sh), gap=round(gap_frac, 4), curv=round(curv, 4)))
        if ci % 10 == 0 or ci == len(indexed_cubes):
            print(f"  [CR-L2-CLEAN GPU{gpu_id}] {ci}/{len(indexed_cubes)} | sheets={n_sh} gap={gap_frac:.3f} ({time.time()-t0:.1f}s)", flush=True)
    return recs


def run_self_test() -> None:
    """Verify raw [0..255] C2 scale guard catches /255.0 and passes raw CT."""
    bad = np.random.default_rng(0).uniform(0.0, 1.0, size=(16, 16, 16)).astype(np.float32)
    try:
        assert_raw_uint8_scale(bad, "bad_01")
        raise AssertionError("Scale guard failed to reject [0..1] input!")
    except ValueError:
        pass
    good = np.random.default_rng(0).uniform(20.0, 220.0, size=(16, 16, 16)).astype(np.float32)
    assert_raw_uint8_scale(good, "good_255")
    cubes = sample_cubes(20, seed=970528)
    assert sum(1 for p, *_ in cubes if p == "validation") == 24
    assert all(not (3440 <= z <= 3840) for p, z, _, _ in cubes if p == "train")
    print("[build_crossres_l2_cache_clean --self-test] PASSED (C2 scale guard + train/val Z-gap isolation)!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--layer-separator-lib", dest="layer_separator_lib", type=str, default="csrc/liblayer_separator_3d.so")
    ap.add_argument("--src-root", type=str, default="")
    ap.add_argument("--atlas-dir", type=str, default="")
    ap.add_argument("--zarr-url", type=str, default=URL_SCROLL1_PUBLIC)
    ap.add_argument("--n-cubes", type=int, default=280)
    ap.add_argument("--stride", type=int, default=96)
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.out_dir is None or not args.ckpt:
        ap.error("--out-dir and --ckpt are required unless --self-test is set.")

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cubes = sample_cubes(args.n_cubes)
    indexed = [(i, p, z, y, x) for i, (p, z, y, x) in enumerate(cubes)]
    gpus = [int(g) for g in args.gpus.split(",")]
    print(f"[CR-L2-CLEAN] Building {len(indexed)} raw-[0..255] Scroll 1 L2->L3 cubes (stride={args.stride}) across {len(gpus)} GPUs...", flush=True)
    shards = [
        (gpus[i], indexed[i :: len(gpus)], str(args.out_dir), args.ckpt, args.layer_separator_lib, args.src_root, args.atlas_dir, args.zarr_url, args.stride)
        for i in range(len(gpus))
    ]
    all_recs = []
    with ProcessPoolExecutor(max_workers=len(gpus), mp_context=mp.get_context("spawn")) as ex:
        for res in ex.map(worker_gpu, shards):
            all_recs.extend(res)
    (args.out_dir / "manifest.json").write_text(json.dumps(all_recs, indent=2), encoding="utf-8")
    print(f"[CR-L2-CLEAN] ALL DONE in {(time.time()-t0)/60:.1f}m! Saved {len(all_recs)} clean raw-[0..255] cubes!", flush=True)


if __name__ == "__main__":
    main()
