"""Auto-Surface-Enhancer & Same-Sheet Verification CLI (Open-Source Release — MIT License).

Solves the Vesuvius Challenge same-sheet verification bottleneck with zero manual clicks:
  1. PR #2686 Scale Guard: verifies meta.json scale against actual 3D tifxyz mesh spacing.
  2. Sparse Surface-Intersecting 3D Inference: runs AtlasMiniH or AtlasMiniHPlus (Atlas-Aff18,
     band + 18-ch 3D Same-Sheet Affinities + 3D Sheet-Center Offset) ONLY on 128^3 tiles
     touching the mesh (with dual tile-origin boundary coverage so zero vertices drop at seams).
  3. Native-Resolution Surface Sampling: upsamples coarse (16-20 vx/px) tifxyz UV grids to
     native voxel spacing without hole-bleed before G3 H/V, 2D FFT tilt, or ink scoring.
  4. Same-Sheet Verification Report (`same_sheet_report.json`):
       - Single-sheet continuity %, sheet-jump rate (|dz| > 4.5 vx),
       - On-sheet valley-crossing check along repair paths,
       - SO(2) structure-tensor coherence span & full [-90, +90] deg 2D FFT fiber tilt.
  5. Automated Single-Sheet Repair (`--fix`):
       - Single-lobe off-sheet Z-drift recovery + non-valley-crossing corridor,
       - Exports a brand-new VC3D-compatible tifxyz (never modifying the original).

Usage:
  python -m vesuvius_surface_toolkit.auto_enhance --self-test
  vesuvius-fix-airgaps /path/to/mesh.tifxyz --check-only
  vesuvius-fix-airgaps /path/to/PHerc0211_mesh.tifxyz \\
      --zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr \\
      --ckpt /path/to/atlas_aff18_flagship.safetensors \\
      --atlas-dir third_party/atlas-mini-h \\
      --out-dir ./verified_0211 --fix
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait as _wait_futures
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import tifffile
import torch
from scipy.ndimage import distance_transform_edt, map_coordinates
from torch import nn
from torch.nn import functional as F

# 18 Multi-Scale 3D Same-Sheet Affinity Offsets (dz, dy, dx) matching Atlas-Aff18 checkpoints.
AFF_OFFSETS: list[tuple[int, int, int]] = [
    # Short-range 3D (6)
    (0, 0, 1), (0, 1, 0), (1, 0, 0),
    (0, 0, 2), (0, 2, 0), (2, 0, 0),
    # Medium-range XY + diagonals + Z (6)
    (0, 0, 4), (0, 4, 0), (0, 3, 3), (0, 3, -3), (4, 0, 0), (2, 0, 3),
    # Crease / inter-sheet spanning long-range (6)
    (0, 0, 8), (0, 8, 0), (0, 6, 6), (0, 6, -6), (8, 0, 0), (0, 4, -7),
]


def _s3_to_https(url: str) -> str:
    """Convert s3://<bucket>/<prefix> to HTTPS S3 URL."""
    parsed = urlparse(url)
    bucket = parsed.netloc
    prefix = parsed.path.lstrip("/")
    if not bucket:
        raise ValueError(f"Malformed s3:// URL: {url}")
    host = f"{bucket}.s3.us-east-1.amazonaws.com" if bucket == "vesuvius-challenge-open-data" else f"{bucket}.s3.amazonaws.com"
    return f"https://{host}/{prefix}" if prefix else f"https://{host}"


def _to_uint8_ct(sub: np.ndarray) -> np.ndarray:
    """Convert raw Zarr chunk (uint8/uint16/int16, any endianness) to uint8 [0..255]."""
    if sub.dtype.kind == "u" and sub.dtype.itemsize == 1:
        return np.ascontiguousarray(sub, dtype=np.uint8)
    if sub.dtype.kind == "u" and sub.dtype.itemsize == 2:
        return np.rint(sub.astype(np.float32) * (255.0 / 65535.0)).clip(0.0, 255.0).astype(np.uint8)
    if sub.dtype.kind == "i" and sub.dtype.itemsize == 2:
        sf = sub.astype(np.float32)
        if float(sf.min()) < 0.0:
            sf = (sf + 32768.0) * (255.0 / 65535.0)
            return np.rint(sf).clip(0.0, 255.0).astype(np.uint8)
        if float(sf.max()) <= 255.0:
            return np.rint(sf).clip(0.0, 255.0).astype(np.uint8)
        return sf
    return sub.astype(np.float32)


# cv2.remap rejects any source or destination side >= SHRT_MAX (32767).
_CV_REMAP_MAX_SIDE = 32766


def valid_tifxyz_mask(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """VC3D-compatible valid vertex mask: finite, non-negative, and excluding (0, 0, 0) unpopulated holes."""
    return (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= 0.0)
        & (y >= 0.0)
        & (z >= 0.0)
        & ~((x == 0.0) & (y == 0.0) & (z == 0.0))
    )


def _fill_invalid_nearest(arr: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Replace invalid (~ok) cells with nearest valid cell value so interpolation/gradients never bleed holes."""
    if ok.all() or not ok.any():
        return np.where(ok, arr, 0.0).astype(np.float32)
    _, idx = distance_transform_edt(~ok, return_indices=True)
    return arr[idx[0], idx[1]].astype(np.float32)


def compute_masked_normals(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, ok: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute hole-safe unit surface normals using valid-only finite differences (never bleeds holes)."""
    H, W = x.shape
    if not ok.any():
        return np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), np.ones((H, W), np.float32)

    xf = _fill_invalid_nearest(x, ok)
    yf = _fill_invalid_nearest(y, ok)
    zf = _fill_invalid_nearest(z, ok)

    def _masked_diff_u(a: np.ndarray) -> np.ndarray:
        out = np.zeros_like(a, dtype=np.float32)
        if W < 2:
            return out
        has_l = np.zeros_like(ok)
        has_r = np.zeros_like(ok)
        has_l[:, 1:] = ok[:, :-1] & ok[:, 1:]
        has_r[:, :-1] = ok[:, :-1] & ok[:, 1:]
        both = has_l & has_r
        out[:, 1:-1] = np.where(both[:, 1:-1], 0.5 * (a[:, 2:] - a[:, :-2]), out[:, 1:-1])
        only_r = has_r & (~both)
        out[:, :-1] = np.where(only_r[:, :-1], a[:, 1:] - a[:, :-1], out[:, :-1])
        only_l = has_l & (~both) & (~only_r)
        out[:, 1:] = np.where(only_l[:, 1:], a[:, 1:] - a[:, :-1], out[:, 1:])
        return out

    def _masked_diff_v(a: np.ndarray) -> np.ndarray:
        out = np.zeros_like(a, dtype=np.float32)
        if H < 2:
            return out
        has_u = np.zeros_like(ok)
        has_d = np.zeros_like(ok)
        has_u[1:, :] = ok[:-1, :] & ok[1:, :]
        has_d[:-1, :] = ok[:-1, :] & ok[1:, :]
        both = has_u & has_d
        out[1:-1, :] = np.where(both[1:-1, :], 0.5 * (a[2:, :] - a[:-2, :]), out[1:-1, :])
        only_d = has_d & (~both)
        out[:-1, :] = np.where(only_d[:-1, :], a[1:, :] - a[:-1, :], out[:-1, :])
        only_u = has_u & (~both) & (~only_d)
        out[1:, :] = np.where(only_u[1:, :], a[1:, :] - a[:-1, :], out[1:, :])
        return out

    dxu, dyu, dzu = _masked_diff_u(xf), _masked_diff_u(yf), _masked_diff_u(zf)
    dxv, dyv, dzv = _masked_diff_v(xf), _masked_diff_v(yf), _masked_diff_v(zf)
    nx = dyu * dzv - dzu * dyv
    ny = dzu * dxv - dxu * dzv
    nz = dxu * dyv - dyu * dxv
    nlen = np.sqrt(nx**2 + ny**2 + nz**2)
    good_n = ok & (nlen > 1e-6)
    nx = np.where(good_n, nx / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)
    ny = np.where(good_n, ny / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)
    nz = np.where(good_n, nz / np.maximum(nlen, 1e-6), 1.0).astype(np.float32)
    if good_n.any() and (~good_n & ok).any():
        nx = _fill_invalid_nearest(nx, good_n)
        ny = _fill_invalid_nearest(ny, good_n)
        nz = _fill_invalid_nearest(nz, good_n)
        nl2 = np.maximum(np.sqrt(nx**2 + ny**2 + nz**2), 1e-6)
        nx, ny, nz = (nx / nl2).astype(np.float32), (ny / nl2).astype(np.float32), (nz / nl2).astype(np.float32)
    return (
        np.where(ok, nx, 0.0).astype(np.float32),
        np.where(ok, ny, 0.0).astype(np.float32),
        np.where(ok, nz, 0.0).astype(np.float32),
    )


class FastScrollZarr:
    """Self-contained thread-safe Zarr v2 reader supporting local dirs, https://, and generic s3:// URLs."""

    def __init__(
        self,
        zarr_location: str,
        level: str = "0",
        cache_root: Path | None = None,
        max_workers: int = 24,
        ram_cache_limit: int = 2048,
    ) -> None:
        self.max_workers = max(1, int(max_workers))
        self.ram_cache_limit = max(0, int(ram_cache_limit))
        is_url = zarr_location.startswith(("http://", "https://", "s3://"))
        if not is_url:
            local_p = Path(zarr_location)
            if not local_p.exists():
                raise FileNotFoundError(f"Local Zarr directory not found: {local_p}")
            self.is_local = True
            self.local_arr_dir = local_p / level
            zarray_p = self.local_arr_dir / ".zarray"
            if not zarray_p.is_file():
                raise FileNotFoundError(f"Zarr array metadata not found: {zarray_p}")
            spec = json.loads(zarray_p.read_text(encoding="utf-8"))
            self.cache_dir = None
            self.arr_url = ""
        else:
            self.is_local = False
            base_url = _s3_to_https(zarr_location) if zarr_location.startswith("s3://") else zarr_location
            if "?" in base_url:
                url_path, url_query = base_url.split("?", 1)
                self._url_query = f"?{url_query}"
                base_url = url_path
            else:
                self._url_query = ""
            base_url = base_url.rstrip("/")
            self.arr_url = f"{base_url}/{level}"
            c_root = (
                Path(cache_root)
                if cache_root is not None
                else Path(os.environ.get("VESUVIUS_ZARR_CACHE", str(Path.home() / ".cache" / "vesuvius_zarr")))
            )
            tag = (
                base_url.replace("https://", "")
                .replace("http://", "")
                .replace("/", "_")
                .replace(":", "_")
                .replace("?", "_")
                .replace("&", "_")
                .replace("=", "_")
            )
            if len(tag) > 120:
                tag = f"{tag[:80]}_{hashlib.sha1(base_url.encode('utf-8')).hexdigest()[:16]}"
            self.cache_dir = c_root / (tag if level == "0" else f"{tag}_L{level}")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            meta_p = self.cache_dir / f".zarray_L{level}"
            spec = None
            if meta_p.exists():
                try:
                    spec = json.loads(meta_p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    spec = None
            if spec is None:
                with urllib.request.urlopen(f"{self.arr_url}/.zarray{self._url_query}", timeout=30) as r:
                    raw_meta = r.read()
                spec = json.loads(raw_meta.decode("utf-8"))
                tmp_m = meta_p.with_name(f"{meta_p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                try:
                    tmp_m.write_bytes(raw_meta)
                    tmp_m.replace(meta_p)
                except OSError:
                    try:
                        tmp_m.unlink(missing_ok=True)
                    except OSError:
                        pass
            self.local_arr_dir = None

        self.shape = tuple(int(v) for v in spec["shape"])
        self.chunks = tuple(int(v) for v in spec["chunks"])
        if len(self.shape) != 3 or len(self.chunks) != 3:
            raise ValueError(f"Expected 3D Zarr array, got shape={self.shape}, chunks={self.chunks}")
        self.dtype = np.dtype(spec["dtype"])
        self.order = str(spec.get("order", "C"))
        if spec.get("filters"):
            raise NotImplementedError(f"Zarr v2 filters are not supported by FastScrollZarr: {spec['filters']}")
        self.sep = spec.get("dimension_separator", ".")
        self.fill = spec.get("fill_value", 0) or 0
        if spec.get("compressor"):
            from numcodecs import get_codec
            self.codec = get_codec(spec["compressor"])
        else:
            self.codec = None
        self.nbytes = int(np.prod(self.chunks)) * self.dtype.itemsize
        self._ram: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self._ram_lock = threading.Lock()
        self._fetch_pool = None

    def _ram_get(self, key: tuple[int, int, int]) -> np.ndarray | None:
        if self.ram_cache_limit <= 0:
            return None
        with self._ram_lock:
            arr = self._ram.get(key)
            if arr is not None:
                self._ram.move_to_end(key)
            return arr

    def _ram_put(self, key: tuple[int, int, int], arr: np.ndarray) -> None:
        if self.ram_cache_limit <= 0:
            return
        with self._ram_lock:
            self._ram[key] = arr
            self._ram.move_to_end(key)
            while len(self._ram) > self.ram_cache_limit:
                self._ram.popitem(last=False)

    def _fetch_chunk(self, cz: int, cy: int, cx: int) -> tuple[tuple[int, int, int], np.ndarray]:
        return (cz, cy, cx), self._get_chunk(cz, cy, cx)

    def sample_coords(
        self,
        z_i: np.ndarray,
        y_i: np.ndarray,
        x_i: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Nearest-integer coordinate lookup using cached chunks (fallback for huge disjoint 3D bboxes)."""
        Z, Y, X = self.shape
        cz_s, cy_s, cx_s = self.chunks
        ok = (z_i >= 0) & (z_i < Z) & (y_i >= 0) & (y_i < Y) & (x_i >= 0) & (x_i < X)
        if valid_mask is not None:
            ok &= valid_mask
        out = np.zeros(z_i.shape, dtype=self.dtype)
        if not ok.any():
            return out
        zv, yv, xv = z_i[ok], y_i[ok], x_i[ok]
        cz, cy, cx = zv // cz_s, yv // cy_s, xv // cx_s
        keys = (cz.astype(np.int64) << 40) | (cy.astype(np.int64) << 20) | cx.astype(np.int64)
        uniq_k, inv = np.unique(keys, return_inverse=True)
        coords = [(int(u >> 40), int((u >> 20) & 0xFFFFF), int(u & 0xFFFFF)) for u in uniq_k.tolist()]
        local_chunks: dict[tuple[int, int, int], np.ndarray] = {}
        missing = []
        for k in coords:
            arr = self._ram_get(k)
            if arr is not None:
                local_chunks[k] = arr
            else:
                missing.append(k)
        if missing:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(missing))) as ex:
                for k, arr in ex.map(lambda c: self._fetch_chunk(*c), missing):
                    local_chunks[k] = arr
        vals = np.empty(zv.size, dtype=self.dtype)
        lz, ly, lx = zv - cz * cz_s, yv - cy * cy_s, xv - cx * cx_s
        for idx_k, k in enumerate(coords):
            m = inv == idx_k
            vals[m] = local_chunks[k][lz[m], ly[m], lx[m]]
        out[ok] = vals
        return out

    def _decode_chunk(self, data: bytes) -> np.ndarray:
        dec = self.codec.decode(data) if self.codec else data
        return np.frombuffer(dec, dtype=self.dtype).reshape(self.chunks, order=self.order)

    def _get_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        ckey = (cz, cy, cx)
        cached = self._ram_get(ckey)
        if cached is not None:
            return cached

        key = self.sep.join((str(cz), str(cy), str(cx)))
        if self.is_local:
            assert self.local_arr_dir is not None
            fp = self.local_arr_dir / key
            arr = np.full(self.chunks, self.fill, dtype=self.dtype) if not fp.exists() else self._decode_chunk(fp.read_bytes())
            self._ram_put(ckey, arr)
            return arr

        assert self.cache_dir is not None
        cp = self.cache_dir / f"{cz}_{cy}_{cx}.raw"
        if cp.exists():
            sz = cp.stat().st_size
            if sz == self.nbytes:
                arr = np.fromfile(cp, dtype=self.dtype).reshape(self.chunks)
                self._ram_put(ckey, arr)
                return arr
            if sz == 0:
                arr = np.full(self.chunks, self.fill, dtype=self.dtype)
                self._ram_put(ckey, arr)
                return arr

        data = None
        last_err: Exception | None = None
        for att in range(5):
            try:
                with urllib.request.urlopen(f"{self.arr_url}/{key}{self._url_query}", timeout=30) as r:
                    data = r.read()
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    tmp404 = cp.with_name(f"{cp.name}.{os.getpid()}.{threading.get_ident()}.404.tmp")
                    try:
                        tmp404.write_bytes(b"")
                        tmp404.replace(cp)
                    except OSError:
                        try:
                            tmp404.unlink(missing_ok=True)
                        except OSError:
                            pass
                    arr = np.full(self.chunks, self.fill, dtype=self.dtype)
                    self._ram_put(ckey, arr)
                    return arr
                last_err = e
                if e.code == 403 or 400 <= e.code < 500:
                    raise RuntimeError(f"HTTP {e.code} fetching Zarr chunk {self.arr_url}/{key} (not cached).") from e
                time.sleep(0.5 * (att + 1))
            except Exception as e:
                last_err = e
                time.sleep(0.5 * (att + 1))

        if data is None:
            raise RuntimeError(f"Failed to fetch Zarr chunk {self.arr_url}/{key} after 5 attempts: {last_err}")
        arr = self._decode_chunk(data)
        tmp = cp.with_name(f"{cp.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(arr.tobytes())
            tmp.replace(cp)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        self._ram_put(ckey, arr)
        return arr

    def read(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill, dtype=self.dtype)
        cz0 = max(0, z0 // self.chunks[0])
        cy0 = max(0, y0 // self.chunks[1])
        cx0 = max(0, x0 // self.chunks[2])
        cz1 = min((self.shape[0] - 1) // self.chunks[0], (z1 - 1) // self.chunks[0])
        cy1 = min((self.shape[1] - 1) // self.chunks[1], (y1 - 1) // self.chunks[1])
        cx1 = min((self.shape[2] - 1) // self.chunks[2], (x1 - 1) // self.chunks[2])
        coords = [
            (cz, cy, cx)
            for cz in range(cz0, cz1 + 1)
            for cy in range(cy0, cy1 + 1)
            for cx in range(cx0, cx1 + 1)
        ]
        if not coords:
            return out
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(coords))) as ex:
            blocks = list(ex.map(lambda c: (c, self._get_chunk(*c)), coords))
        for (cz, cy, cx), blk in blocks:
            bz0, by0, bx0 = cz * self.chunks[0], cy * self.chunks[1], cx * self.chunks[2]
            bz1, by1, bx1 = bz0 + self.chunks[0], by0 + self.chunks[1], bx0 + self.chunks[2]
            iz0, iz1 = max(z0, bz0), min(z1, bz1, self.shape[0])
            iy0, iy1 = max(y0, by0), min(y1, by1, self.shape[1])
            ix0, ix1 = max(x0, bx0), min(x1, bx1, self.shape[2])
            if iz0 < iz1 and iy0 < iy1 and ix0 < ix1:
                out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = blk[
                    iz0 - bz0 : iz1 - bz0, iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0
                ]
        return out


def _load_atlas_module(atlas_dir: Path):
    """Load Qualzz20/atlas-mini-h/model.py via importlib without polluting sys.modules['model']."""
    atlas_dir = atlas_dir.expanduser().resolve()
    dinovol_dir = atlas_dir / "villa" / "dinovol"
    if dinovol_dir.is_dir() and str(dinovol_dir) not in sys.path:
        sys.path.insert(0, str(dinovol_dir))
    model_py = atlas_dir / "model.py"
    if not model_py.is_file():
        raise FileNotFoundError(
            f"atlas-mini-h model.py not found at {model_py}. Pass --atlas-dir or set ATLAS_MINI_H_DIR."
        )
    spec = importlib.util.spec_from_file_location("_atlas_mini_h_model", str(model_py))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _can_build_base_shell(atlas_mod) -> bool:
    return (
        hasattr(atlas_mod, "build_backbone")
        and hasattr(atlas_mod, "BACKBONE")
        and hasattr(atlas_mod, "Decoder")
    )


def _build_atlas_base_shell(atlas_mod) -> nn.Module:
    class _BaseShell(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = atlas_mod.build_backbone(dict(atlas_mod.BACKBONE, grad_checkpointing=False))
            self.backbone.return_embed_skips = True
            self.backbone.embed_skip_grid_start = 0
            self.decoder = atlas_mod.Decoder()

        def forward(self, ct: torch.Tensor):
            x_in = atlas_mod.standardise(ct)
            b, _, d, h, w = x_in.shape
            features = self.backbone.forward_features(x_in)
            tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
            skips = features["embed_skips"][:3]
            dec = self.decoder
            x = dec.bottom(dec.tokens(tokens))
            x = dec.block2(torch.cat((dec.up2(x), dec.skip2(skips[2])), 1))
            x = dec.block1(torch.cat((dec.up1(x), dec.skip1(skips[1])), 1))
            x = dec.block0(torch.cat((dec.up0(x), dec.skip0(skips[0]), x_in.to(x.dtype)), 1))
            x = dec.refine(x)
            band = dec.band(x).float()
            norm = F.normalize(dec.normal(x).float(), dim=1, eps=1e-6)
            return band, norm

    return _BaseShell()


def build_atlas_plus(
    atlas_mod,
    use_aff: bool = True,
    use_off: bool = True,
    load_base_weights: bool = True,
) -> nn.Module:
    """Build AtlasMiniHPlus matching Atlas-Aff18 checkpoint state_dict keys."""

    class AtlasMiniHPlus(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            can_skip_base = (not load_base_weights) and _can_build_base_shell(atlas_mod)
            self.base = _build_atlas_base_shell(atlas_mod) if can_skip_base else atlas_mod.AtlasMiniH(grad_checkpointing=False)
            self.use_aff = use_aff
            self.use_off = use_off
            c0 = 32
            if use_aff:
                self.aff_head = nn.Sequential(
                    nn.Conv3d(c0, c0, 3, padding=1, bias=False),
                    nn.GroupNorm(8, c0),
                    nn.SiLU(),
                    nn.Conv3d(c0, len(AFF_OFFSETS), 1),
                )
            if use_off:
                self.off_head = nn.Sequential(
                    nn.Conv3d(c0, c0, 3, padding=1, bias=False),
                    nn.GroupNorm(8, c0),
                    nn.SiLU(),
                    nn.Conv3d(c0, 3, 1),
                )

        def forward(self, ct: torch.Tensor):
            x_in = atlas_mod.standardise(ct)
            b, _, d, h, w = x_in.shape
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

    return AtlasMiniHPlus()


def _load_atlas_checkpoint(atlas_mod, ckpt_path: str, dev: torch.device) -> tuple[nn.Module, bool, bool]:
    """Load an AtlasMiniH / AtlasMiniHPlus checkpoint (full-backbone or official partial overlay)."""
    if not ckpt_path:
        return atlas_mod.AtlasMiniH.from_pretrained().to(dev).eval(), False, False

    ckp = Path(ckpt_path).expanduser()
    if not ckp.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckp}")
    with open(ckp, "rb") as fh:
        hdr = fh.read(10)
    is_st = ckp.suffix.lower() == ".safetensors" or (
        len(hdr) >= 10 and 2 <= int.from_bytes(hdr[:8], "little") <= 100_000_000 and hdr[8:9] == b"{"
    )
    if is_st:
        from safetensors.torch import load_file

        sd = load_file(str(ckp), device="cpu")
    else:
        ck = torch.load(str(ckp), map_location="cpu", weights_only=True)
        sd = (ck.get("ema") or ck.get("model") or ck.get("state_dict") or ck) if isinstance(ck, dict) else ck

    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"Checkpoint at {ckp} does not contain a non-empty state_dict.")

    if any(k.startswith("base.") for k in sd):
        has_aff = any(k.startswith("aff_head.") for k in sd)
        has_off = any(k.startswith("off_head.") for k in sd)
        has_full_bb = any(k.startswith("base.backbone.blocks.0.") for k in sd)
        model = build_atlas_plus(
            atlas_mod,
            use_aff=has_aff,
            use_off=has_off,
            load_base_weights=not has_full_bb,
        ).to(dev)
        if has_full_bb:
            model.load_state_dict(sd, strict=True)
        else:
            incompatible = model.load_state_dict(sd, strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Unexpected keys in partial AtlasMiniHPlus checkpoint: {incompatible.unexpected_keys[:8]}"
                )
            bad_missing = [k for k in incompatible.missing_keys if not k.startswith("base.backbone.")]
            if bad_missing:
                raise RuntimeError(
                    f"Missing required non-backbone keys in partial AtlasMiniHPlus checkpoint: {bad_missing[:8]}"
                )
        return model.eval(), True, has_aff

    has_full_bb = any(k.startswith("backbone.blocks.0.") for k in sd)
    if has_full_bb and _can_build_base_shell(atlas_mod):
        model = _build_atlas_base_shell(atlas_mod).to(dev)
        model.load_state_dict(sd, strict=True)
    else:
        model = atlas_mod.AtlasMiniH(grad_checkpointing=False).to(dev)
        incompatible = model.load_state_dict(sd, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys in AtlasMiniH checkpoint: {incompatible.unexpected_keys[:8]}"
            )
        bad_missing = [k for k in incompatible.missing_keys if not k.startswith("backbone.")]
        if bad_missing:
            raise RuntimeError(
                f"Missing required non-backbone keys in AtlasMiniH checkpoint: {bad_missing[:8]}"
            )
    return model.eval(), False, False


def _read_optional_tifxyz_mask(tdir: Path, shape: tuple[int, int]) -> np.ndarray | None:
    """Read optional `mask.tif` (2D or 3D pages, matching or integer-multiple finer grid) as bool."""
    mp = Path(tdir) / "mask.tif"
    if not mp.is_file():
        return None
    m = tifffile.imread(mp)
    if m.ndim == 3:
        m = m[0]
    rows, cols = int(shape[0]), int(shape[1])
    if m.shape == (rows, cols):
        return m != 0
    if m.ndim == 2 and rows > 0 and cols > 0 and m.shape[0] % rows == 0 and m.shape[1] % cols == 0:
        fy, fx = m.shape[0] // rows, m.shape[1] // cols
        return (m.reshape(rows, fy, cols, fx) != 0).all(axis=(1, 3))
    raise ValueError(f"mask.tif shape {m.shape} does not match coordinate grid {(rows, cols)}")


def ensure_uint8_ct_scale(ct):
    """Guard against accidentally feeding [0..1] float32 into atlas-mini-h's standardise().

    Supports both `torch.Tensor` and `np.ndarray`.
    """
    if isinstance(ct, np.ndarray):
        if ct.dtype == np.uint8:
            return ct
        if np.issubdtype(ct.dtype, np.floating) and ct.size > 0:
            fin = ct[np.isfinite(ct)]
            if fin.size > 0:
                mx = float(fin.max())
                mn = float(fin.min())
                if 0.0 <= mn and mx <= 1.0001 and mx > 0.0:
                    raise ValueError(
                        f"Detected [0..1] float CT input (max={mx:.4f})! Pass raw uint8 [0..255] or float in [0..255] "
                        "because atlas-mini-h standardise() clamps std >= 1.0."
                    )
        return ct
    if ct.dtype == torch.uint8:
        return ct
    if ct.is_floating_point():
        fin = ct[torch.isfinite(ct)] if ct.numel() > 0 else ct
        if fin.numel() > 0:
            mx = float(fin.max().item())
            mn = float(fin.min().item())
            if 0.0 <= mn and mx <= 1.0001 and mx > 0.0:
                raise ValueError(
                    f"Detected [0..1] float CT input (max={mx:.4f})! Pass raw uint8 [0..255] or float in [0..255] "
                    "because atlas-mini-h standardise() clamps std >= 1.0."
                )
    return ct


def check_pr2686_scale_guard(tdir: Path, *, tol: float = 0.10) -> dict:
    """PR #2686 Guard: compare meta.json declared scale against actual median 3D mesh edge spacing (default +-10%)."""
    tdir = Path(tdir)
    meta_p = tdir / "meta.json"
    meta: dict = {}
    if meta_p.is_file():
        try:
            parsed = json.loads(meta_p.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                meta = parsed
        except (OSError, json.JSONDecodeError):
            meta = {}
    x = tifffile.imread(tdir / "x.tif").astype(np.float32)
    y = tifffile.imread(tdir / "y.tif").astype(np.float32)
    z = tifffile.imread(tdir / "z.tif").astype(np.float32)
    ok = valid_tifxyz_mask(x, y, z)
    stored_mask = _read_optional_tifxyz_mask(tdir, x.shape)
    if stored_mask is not None:
        ok = ok & stored_mask
    ok_u = ok[:, :-1] & ok[:, 1:]
    ok_v = ok[:-1, :] & ok[1:, :]
    xs = np.where(ok, x, 0.0)
    ys = np.where(ok, y, 0.0)
    zs = np.where(ok, z, 0.0)
    dx_u = np.sqrt(np.where(ok_u, np.diff(xs, axis=1) ** 2 + np.diff(ys, axis=1) ** 2 + np.diff(zs, axis=1) ** 2, 0.0))
    dx_v = np.sqrt(np.where(ok_v, np.diff(xs, axis=0) ** 2 + np.diff(ys, axis=0) ** 2 + np.diff(zs, axis=0) ** 2, 0.0))
    pos_u = ok_u & (dx_u > 0.0)
    pos_v = ok_v & (dx_v > 0.0)
    med_u = float(np.median(dx_u[pos_u])) if pos_u.any() else 0.0
    med_v = float(np.median(dx_v[pos_v])) if pos_v.any() else 0.0

    sc = meta.get("scale")
    if isinstance(sc, (list, tuple)) and len(sc) >= 2 and not isinstance(sc[0], bool) and not isinstance(sc[1], bool):
        try:
            su, sv = float(sc[0]), float(sc[1])
        except (TypeError, ValueError):
            su, sv = 0.0, 0.0
    elif isinstance(sc, (int, float)) and not isinstance(sc, bool):
        su = sv = float(sc)
    else:
        su = sv = 0.0

    if not (math.isfinite(su) and math.isfinite(sv) and su > 0.0 and sv > 0.0):
        return dict(
            declared_step_vx=[None, None],
            actual_median_step_vx=[round(med_u, 2), round(med_v, 2)],
            ratio=[None, None],
            pr2686_pass=False,
            error="missing_or_invalid_meta_scale",
        )
    decl_u, decl_v = 1.0 / su, 1.0 / sv
    ratio_u = med_u / max(decl_u, 1e-6)
    ratio_v = med_v / max(decl_v, 1e-6)
    tol_f = float(tol)
    ok_scale = ((1.0 - tol_f) <= ratio_u <= (1.0 + tol_f)) and ((1.0 - tol_f) <= ratio_v <= (1.0 + tol_f))
    return dict(
        declared_step_vx=[round(decl_u, 2), round(decl_v, 2)],
        actual_median_step_vx=[round(med_u, 2), round(med_v, 2)],
        ratio=[round(ratio_u, 3), round(ratio_v, 3)],
        pr2686_pass=bool(ok_scale),
    )


def upsample_tifxyz_to_native(
    x_g: np.ndarray,
    y_g: np.ndarray,
    z_g: np.ndarray,
    nx_g: np.ndarray,
    ny_g: np.ndarray,
    nz_g: np.ndarray,
    ok_g: np.ndarray,
    *,
    target_vx_per_px: float = 1.0,
    max_native_side: int = 4096,
    uv_step: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Upsample a coarse (16-20 vx/px) tifxyz UV grid cleanly to native voxel spacing without hole bleed."""
    Hg, Wg = x_g.shape
    if Hg == 0 or Wg == 0:
        return x_g, y_g, z_g, nx_g, ny_g, nz_g, ok_g, 1.0
    oku = ok_g[:, :-1] & ok_g[:, 1:] if Wg >= 2 else np.zeros((Hg, 0), dtype=bool)
    okv = ok_g[:-1, :] & ok_g[1:, :] if Hg >= 2 else np.zeros((0, Wg), dtype=bool)
    xs_g = np.where(ok_g, x_g, 0.0)
    ys_g = np.where(ok_g, y_g, 0.0)
    zs_g = np.where(ok_g, z_g, 0.0)
    du = np.sqrt(np.where(oku, np.diff(xs_g, axis=1) ** 2 + np.diff(ys_g, axis=1) ** 2 + np.diff(zs_g, axis=1) ** 2, 0.0))
    dv = np.sqrt(np.where(okv, np.diff(xs_g, axis=0) ** 2 + np.diff(ys_g, axis=0) ** 2 + np.diff(zs_g, axis=0) ** 2, 0.0))
    med_u = float(np.median(du[oku])) if oku.any() else 1.0
    med_v = float(np.median(dv[okv])) if okv.any() else 1.0
    step_u = float(np.clip(med_u, 1.0, 256.0))
    step_v = float(np.clip(med_v, 1.0, 256.0))

    raw_h = max(Hg, int(round((Hg - 1) * step_v / max(target_vx_per_px, 0.5))) + 1)
    raw_w = max(Wg, int(round((Wg - 1) * step_u / max(target_vx_per_px, 0.5))) + 1)
    cap_scale = 1.0
    side_cap = min(int(max_native_side), _CV_REMAP_MAX_SIDE) if max_native_side > 0 else _CV_REMAP_MAX_SIDE
    if max(raw_h, raw_w) > side_cap:
        cap_scale = float(side_cap) / float(max(raw_h, raw_w))
    H_nat = max(Hg, int(round(raw_h * cap_scale)))
    W_nat = max(Wg, int(round(raw_w * cap_scale)))
    if max(H_nat, W_nat) > _CV_REMAP_MAX_SIDE:
        raise ValueError(
            f"Stored grid {Hg}x{Wg} exceeds the {_CV_REMAP_MAX_SIDE}-px evaluation limit per side; "
            f"subsample or split the stored mesh."
        )
    _warn_if_native_grid_floored(
        (Hg, Wg),
        (H_nat, W_nat),
        uv_step_floored=int(uv_step) > 1
        and (
            int(round((Hg - 1) * step_v / max(target_vx_per_px, 0.5))) + 1 < Hg
            or int(round((Wg - 1) * step_u / max(target_vx_per_px, 0.5))) + 1 < Wg
        ),
        uv_step=int(uv_step),
        max_native_side=int(max_native_side),
    )
    eff_u = float((Wg - 1) * med_u / max(W_nat - 1, 1)) if Wg > 1 else med_u
    eff_v = float((Hg - 1) * med_v / max(H_nat - 1, 1)) if Hg > 1 else med_v
    eff_vx_per_px = float(0.5 * (eff_u + eff_v))

    if H_nat == Hg and W_nat == Wg:
        return x_g, y_g, z_g, nx_g, ny_g, nz_g, ok_g, eff_vx_per_px

    # Exact endpoint-aligned (align_corners=True) coordinate grid so boundary pixels never duplicate/clamp
    map_x = np.linspace(0.0, float(max(Wg - 1, 0)), W_nat, dtype=np.float32)[None, :].repeat(H_nat, axis=0)
    map_y = np.linspace(0.0, float(max(Hg - 1, 0)), H_nat, dtype=np.float32)[:, None].repeat(W_nat, axis=1)

    def _up_filled(arr: np.ndarray) -> np.ndarray:
        filled = _fill_invalid_nearest(arr, ok_g)
        return cv2.remap(
            filled.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    ok_n = (
        cv2.remap(
            ok_g.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        > 0.99
    )
    x_n = np.where(ok_n, _up_filled(x_g), -1.0).astype(np.float32)
    y_n = np.where(ok_n, _up_filled(y_g), -1.0).astype(np.float32)
    z_n = np.where(ok_n, _up_filled(z_g), -1.0).astype(np.float32)
    nx_n, ny_n, nz_n = _up_filled(nx_g), _up_filled(ny_g), _up_filled(nz_g)
    nlen = np.maximum(np.sqrt(nx_n**2 + ny_n**2 + nz_n**2), 1e-6)
    nx_n = np.where(ok_n, nx_n / nlen, 0.0).astype(np.float32)
    ny_n = np.where(ok_n, ny_n / nlen, 0.0).astype(np.float32)
    nz_n = np.where(ok_n, nz_n / nlen, 0.0).astype(np.float32)
    return x_n, y_n, z_n, nx_n, ny_n, nz_n, ok_n, eff_vx_per_px


def _subpixel_peak_1d(vals: np.ndarray, in_mask: np.ndarray, max_off: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sub-voxel parabolic peak `(dz, peak_val, has_sig)` strictly inside boolean mask `in_mask`."""
    D, H, W = vals.shape
    masked = np.where(in_mask, vals, -1.0)
    peak_val = masked.max(axis=0)
    has_sig = peak_val > 1e-4
    pk = np.argmax(masked, axis=0)
    rr, cc = np.indices((H, W))
    km1 = np.clip(pk - 1, 0, D - 1)
    kp1 = np.clip(pk + 1, 0, D - 1)
    can_fit = has_sig & (pk > 0) & (pk < D - 1) & in_mask[km1, rr, cc] & in_mask[kp1, rr, cc]
    v0 = vals[pk, rr, cc]
    vm = vals[km1, rr, cc]
    vp = vals[kp1, rr, cc]
    denom = vm - 2.0 * v0 + vp
    concave = can_fit & (denom < -1e-5)
    safe_den = np.where(concave, denom, -1.0)
    sub = np.where(concave, np.clip(0.5 * (vm - vp) / safe_den, -0.5, 0.5), 0.0)
    dz = np.where(has_sig, (pk - max_off).astype(np.float32) + sub.astype(np.float32), 0.0).astype(np.float32)
    return dz, peak_val.astype(np.float32), has_sig


def compute_non_valley_corridor(
    b_stack: np.ndarray,
    max_off: int | None = None,
    valley_thr: float | None = None,
    vx_per_px: float = 1.0,
    *,
    voxel_um: float | None = None,
    rel_rebound_ratio: float | None = None,
    corridor_half_width_vx: float | None = None,
    valid: np.ndarray | None = None,
    config=None,
    return_lobe: bool = False,
) -> tuple[np.ndarray, ...]:
    """Compute single-sheet peak `dz_atlas` and non-valley-crossing corridor [dz_lo, dz_hi].

    On-sheet vertices (`b_bar[mid] >= valley_thr`) stop at the first air gap or relative rebound.
    Off-sheet vertices (`b_bar[mid] < valley_thr`) detect `-` and `+` sheet lobes independently and
    select strictly ONE coherent lobe per air pocket using nearest-sheet geometry and spatial continuity
    from on-sheet rims. In-plane XY kernels scale in physical microns (`voxel_um * vx_per_px`);
    normal-axis voxel bounds (`max_off`, `corridor_half_width_vx`) should be scaled for 4 um scans.
    """
    from scipy.ndimage import distance_transform_edt

    max_off = int(max_off) if max_off is not None else (int(config.max_off) if config is not None else 8)
    valley_thr = float(valley_thr) if valley_thr is not None else (float(config.valley_thr) if config is not None else 0.20)
    rel_rebound_ratio = (
        float(rel_rebound_ratio)
        if rel_rebound_ratio is not None
        else (float(config.rel_rebound_ratio) if config is not None else 0.08)
    )
    corridor_half_width_vx = (
        float(corridor_half_width_vx)
        if corridor_half_width_vx is not None
        else (float(config.corridor_half_width_vx) if config is not None else 1.5)
    )
    voxel_um = float(voxel_um) if voxel_um is not None else (float(config.voxel_um) if config is not None else 9.362)
    if max_off < 1:
        raise ValueError(f"max_off must be >= 1, got {max_off}")
    if not (math.isfinite(valley_thr) and 0.0 < valley_thr < 1.0):
        raise ValueError(f"valley_thr must be finite in (0, 1), got {valley_thr}")
    if not (math.isfinite(rel_rebound_ratio) and rel_rebound_ratio >= 0.0):
        raise ValueError(f"rel_rebound_ratio must be finite >= 0, got {rel_rebound_ratio}")
    if not (math.isfinite(corridor_half_width_vx) and corridor_half_width_vx >= 0.0):
        raise ValueError(f"corridor_half_width_vx must be finite >= 0, got {corridor_half_width_vx}")
    if not (math.isfinite(vx_per_px) and float(vx_per_px) > 0.0):
        raise ValueError(f"vx_per_px must be finite > 0, got {vx_per_px}")
    if b_stack.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) b_stack, got shape {b_stack.shape}")
    D, H, W = b_stack.shape
    if D != 2 * max_off + 1:
        raise ValueError(f"Expected b_stack depth {2 * max_off + 1} for max_off={max_off}, got {D}")
    if not (math.isfinite(voxel_um) and voxel_um > 0.0):
        raise ValueError(f"voxel_um must be finite > 0, got {voxel_um}")
    if H == 0 or W == 0:
        z0 = np.zeros((H, W), dtype=np.float32)
        if return_lobe:
            return z0, z0.copy(), z0.copy(), z0.copy(), z0.copy()
        return z0, z0.copy(), z0.copy()
    if np.issubdtype(b_stack.dtype, np.floating) and not np.isfinite(b_stack).all():
        b_stack = np.nan_to_num(b_stack, nan=0.0, posinf=1.0, neginf=0.0)
    mid = max_off
    um_per_px = max(float(voxel_um), 1e-3) * max(float(vx_per_px), 1e-3)
    sig_band = max(0.5, 28.0 / um_per_px)
    sig_dz = max(1.0, 112.0 / um_per_px)
    if valid is not None:
        v_mask = np.asarray(valid, dtype=bool)
        if v_mask.shape != (H, W):
            raise ValueError(f"Expected valid mask shape {(H, W)}, got {v_mask.shape}")
        v_blur = cv2.GaussianBlur(v_mask.astype(np.float32), (0, 0), sig_band)
        bs = np.stack(
            [
                np.where(
                    v_mask,
                    cv2.GaussianBlur(np.where(v_mask, b_stack[k].astype(np.float32), 0.0), (0, 0), sig_band)
                    / np.maximum(v_blur, 1e-4),
                    0.0,
                )
                for k in range(D)
            ],
            axis=0,
        ).astype(np.float32)
    else:
        v_mask = None
        bs = np.stack([cv2.GaussianBlur(b_stack[k].astype(np.float32), (0, 0), sig_band) for k in range(D)], axis=0)
    b_bar = np.minimum(b_stack, bs)
    on_sheet = (b_bar[mid] >= valley_thr) if v_mask is None else (v_mask & (b_bar[mid] >= valley_thr))

    def _walk_side(step_sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        entered = on_sheet.copy()
        enter_s = np.zeros((H, W), dtype=np.int32)
        far_s = np.where(on_sheet, max_off, 0).astype(np.int32)
        min_v = b_bar[mid].copy()
        local_pk = bs[mid].copy()
        stopped = np.zeros((H, W), dtype=bool)
        for s in range(1, max_off + 1):
            cur = b_bar[mid + step_sign * s]
            cur_bs = bs[mid + step_sign * s]
            newly_entered = (~entered) & (~stopped) & (cur >= valley_thr)
            enter_s = np.where(newly_entered, s, enter_s)
            far_s = np.where(newly_entered, max_off, far_s)
            entered = entered | newly_entered
            min_v = np.where(newly_entered, cur, min_v)
            local_pk = np.where(newly_entered, cur_bs, local_pk)

            hard_gap = (~stopped) & entered & (~newly_entered) & (cur < valley_thr)
            rel_floor = np.minimum(max(valley_thr, 0.35), 0.55 * np.maximum(local_pk, valley_thr))
            rel_rebound = np.maximum(0.02, float(rel_rebound_ratio) * local_pk)
            rel_hit = (
                (~stopped)
                & entered
                & (~newly_entered)
                & (min_v < rel_floor)
                & (cur > min_v + rel_rebound)
                & (s > enter_s + 1)
            )
            hit = hard_gap | rel_hit
            far_s = np.where(hit, s - 1, far_s)
            stopped |= hit
            climbing = entered & (~stopped) & (cur_bs >= local_pk)
            local_pk = np.where(entered & (~stopped), np.maximum(local_pk, cur_bs), local_pk)
            min_v = np.where(climbing, cur, np.where(entered & (~stopped), np.minimum(min_v, cur), min_v))
        return entered, enter_s, far_s

    ent_neg, enter_neg, far_neg = _walk_side(-1)
    ent_pos, enter_pos, far_pos = _walk_side(+1)
    offs = np.arange(-max_off, max_off + 1, dtype=np.int32)[:, None, None]

    lo_on = -far_neg
    hi_on = far_pos
    in_on = on_sheet[None] & (offs >= lo_on[None]) & (offs <= hi_on[None])
    dz_on, val_on, has_on = _subpixel_peak_1d(bs, in_on, max_off)

    off_mask = ~on_sheet
    lobe_neg_ok = off_mask & ent_neg & (enter_neg >= 1) & (far_neg >= enter_neg)
    lobe_pos_ok = off_mask & ent_pos & (enter_pos >= 1) & (far_pos >= enter_pos)
    in_neg = lobe_neg_ok[None] & (offs >= (-far_neg)[None]) & (offs <= (-enter_neg)[None])
    in_pos = lobe_pos_ok[None] & (offs >= enter_pos[None]) & (offs <= far_pos[None])
    dz_neg, val_neg, has_neg = _subpixel_peak_1d(bs, in_neg, max_off)
    dz_pos, val_pos, has_pos = _subpixel_peak_1d(bs, in_pos, max_off)

    both = has_neg & has_pos
    dist_neg = np.abs(dz_neg)
    dist_pos = np.abs(dz_pos)
    denom_off = max(float(max_off), 1.0)
    geom_pref = (dist_neg - dist_pos) / denom_off + 0.15 * (val_pos - val_neg)
    if on_sheet.any() and both.any():
        dist_to_on, idx_on = distance_transform_edt(~on_sheet, return_indices=True)
        dz_near = dz_on[idx_on[0], idx_on[1]]
        cont_pref = (np.abs(dz_neg - dz_near) - np.abs(dz_pos - dz_near)) / denom_off
        r_cont = max(1.0, 450.0 / um_per_px)
        w_cont = np.exp(-((dist_to_on / r_cont) ** 2)).astype(np.float32)
        both_pref = geom_pref + 1.5 * w_cont * cont_pref
    else:
        both_pref = geom_pref

    # Deadzone on benign on-sheet offsets (|dz_on| <= 1.5 vx) so normal papyrus does not veto genuine single-sheet blisters
    on_sign = np.where(
        np.abs(dz_on) > 1.5,
        np.clip((dz_on - np.sign(dz_on) * 1.5) / 2.5, -1.0, 1.0),
        0.0,
    ).astype(np.float32)
    raw_pref = np.where(
        on_sheet,
        on_sign,
        np.where(
            has_pos & (~has_neg),
            1.0,
            np.where(has_neg & (~has_pos), -1.0, np.where(both, both_pref, 0.0)),
        ),
    ).astype(np.float32)
    valid_pref = on_sheet | (off_mask & (has_neg | has_pos))
    if valid_pref.any():
        sig_pref = max(2.0, 350.0 / um_per_px)
        w_p = valid_pref.astype(np.float32)
        den_p = cv2.GaussianBlur(w_p, (0, 0), sig_pref)
        sm_pref = np.where(den_p > 1e-5, cv2.GaussianBlur(raw_pref * w_p, (0, 0), sig_pref) / np.maximum(den_p, 1e-5), raw_pref)
    else:
        sm_pref = raw_pref

    # Reject isolated opposite-wrap teleportation: if surrounding coherent papyrus strongly prefers `+`,
    # do NOT let an off-sheet pixel whose true sheet dipped past +max_off jump > 3.5 vx onto the `-` wrap.
    reject_neg = off_mask & has_neg & (~has_pos) & (sm_pref > 0.25) & (dz_neg < -3.5)
    reject_pos = off_mask & has_pos & (~has_neg) & (sm_pref < -0.25) & (dz_pos > 3.5)
    rejected = reject_neg | reject_pos

    choose_pos = (has_pos & (~has_neg) & (~reject_pos)) | (both & (sm_pref > 0.0))
    choose_neg = (has_neg & (~has_pos) & (~reject_neg)) | (both & (sm_pref <= 0.0))

    lo_idx = np.where(on_sheet, lo_on, np.where(choose_pos, enter_pos, np.where(choose_neg, -far_neg, 0))).astype(np.int32)
    hi_idx = np.where(on_sheet, hi_on, np.where(choose_pos, far_pos, np.where(choose_neg, -enter_neg, 0))).astype(np.int32)
    raw_dz = np.where(on_sheet, dz_on, np.where(choose_pos, dz_pos, np.where(choose_neg, dz_neg, 0.0))).astype(np.float32)
    peak_val = np.where(on_sheet, val_on, np.where(choose_pos, val_pos, np.where(choose_neg, val_neg, 0.0))).astype(np.float32)
    has_sig = np.where(on_sheet, has_on, choose_pos | choose_neg)

    w_sig = has_sig.astype(np.float32)
    num_dz = cv2.GaussianBlur(raw_dz * w_sig, (0, 0), sig_dz)
    den_dz = cv2.GaussianBlur(w_sig, (0, 0), sig_dz)
    dz_coarse = np.where(den_dz > 1e-5, num_dz / np.maximum(den_dz, 1e-5), 0.0).astype(np.float32)
    # Adaptive off-sheet pocket snap: tighter 32 um smoothing strictly localized around off-sheet pockets
    # closes small 20-40 px blisters cleanly while leaving faint on-sheet papyrus at full 112 um continuity.
    if off_mask.any():
        sig_dz_off = max(0.8, 32.0 / um_per_px)
        num_off = cv2.GaussianBlur(raw_dz * w_sig, (0, 0), sig_dz_off)
        den_off = cv2.GaussianBlur(w_sig, (0, 0), sig_dz_off)
        dz_fine = np.where(den_off > 1e-5, num_off / np.maximum(den_off, 1e-5), dz_coarse).astype(np.float32)
        sig_ow = max(0.8, 28.0 / um_per_px)
        if v_mask is not None:
            ow_den = cv2.GaussianBlur(v_mask.astype(np.float32), (0, 0), sig_ow)
            off_w = np.where(
                v_mask,
                cv2.GaussianBlur((off_mask & v_mask).astype(np.float32), (0, 0), sig_ow) / np.maximum(ow_den, 1e-4),
                0.0,
            )
        else:
            off_w = cv2.GaussianBlur(off_mask.astype(np.float32), (0, 0), sig_ow)
        dz_atlas = ((1.0 - off_w) * dz_coarse + off_w * dz_fine).astype(np.float32)
    else:
        dz_atlas = dz_coarse
    dz_atlas = np.where(
        has_sig,
        np.clip(dz_atlas, lo_idx.astype(np.float32), hi_idx.astype(np.float32)),
        np.where(rejected, dz_coarse, 0.0),
    ).astype(np.float32)
    # Papyrus-core corridor guard (evaluated on spatially smoothed bs for low-SNR stability, preserving
    # >= 0.75 vx sub-voxel freedom inside [lo_idx, hi_idx] so thin ~20 um sheets never collapse to width 0).
    core_thr = np.maximum(float(valley_thr), 0.45 * peak_val)
    in_core = (offs >= lo_idx[None]) & (offs <= hi_idx[None]) & (bs >= core_thr[None])
    has_core = has_sig & in_core.any(axis=0)
    core_lo = np.where(has_core, np.where(in_core, offs, max_off + 1).min(axis=0), lo_idx).astype(np.float32)
    core_hi = np.where(has_core, np.where(in_core, offs, -max_off - 1).max(axis=0), hi_idx).astype(np.float32)
    lo_eff = np.maximum(lo_idx.astype(np.float32), np.minimum(core_lo, dz_atlas - 0.75))
    hi_eff = np.minimum(hi_idx.astype(np.float32), np.maximum(core_hi, dz_atlas + 0.75))
    lo_eff = np.minimum(lo_eff, dz_atlas)
    hi_eff = np.maximum(hi_eff, dz_atlas)
    hw = float(corridor_half_width_vx)
    dz_lo = np.where(has_sig, np.maximum(lo_eff, dz_atlas - hw), np.where(rejected, dz_atlas, 0.0)).astype(np.float32)
    dz_hi = np.where(has_sig, np.minimum(hi_eff, dz_atlas + hw), np.where(rejected, dz_atlas, 0.0)).astype(np.float32)
    if return_lobe:
        lobe_lo = np.where(
            on_sheet,
            lo_on,
            np.where(choose_pos, 0, np.where(choose_neg, -far_neg, 0)),
        ).astype(np.float32)
        lobe_hi = np.where(
            on_sheet,
            hi_on,
            np.where(choose_pos, far_pos, np.where(choose_neg, 0, 0)),
        ).astype(np.float32)
        lobe_lo = np.minimum(lobe_lo, np.minimum(dz_lo, 0.0))
        lobe_hi = np.maximum(lobe_hi, np.maximum(dz_hi, 0.0))
        return dz_atlas, dz_lo, dz_hi, lobe_lo, lobe_hi
    return dz_atlas, dz_lo, dz_hi


def g3_hv_corridor_refine(
    vol_stack: np.ndarray,
    dz_atlas: np.ndarray,
    dz_lo: np.ndarray,
    dz_hi: np.ndarray,
    max_off: int | None = None,
    vx_per_px: float = 1.0,
    *,
    voxel_um: float | None = None,
    config=None,
) -> tuple[np.ndarray, float]:
    """Refine surface offset strictly INSIDE [dz_lo, dz_hi] using 100% SO(2) Rotation-Invariant 2D Structure Tensor."""
    max_off = int(max_off) if max_off is not None else (int(config.max_off) if config is not None else 8)
    voxel_um = float(voxel_um) if voxel_um is not None else (float(config.voxel_um) if config is not None else 9.362)
    if max_off < 1:
        raise ValueError(f"max_off must be >= 1, got {max_off}")
    if not (math.isfinite(vx_per_px) and float(vx_per_px) > 0.0):
        raise ValueError(f"vx_per_px must be finite > 0, got {vx_per_px}")
    if vol_stack.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) vol_stack, got shape {vol_stack.shape}")
    D, H, W = vol_stack.shape
    if D != 2 * max_off + 1:
        raise ValueError(f"Expected vol_stack depth {2 * max_off + 1} for max_off={max_off}, got {D}")
    if not (math.isfinite(voxel_um) and voxel_um > 0.0):
        raise ValueError(f"voxel_um must be finite > 0, got {voxel_um}")
    if H == 0 or W == 0:
        return dz_atlas.astype(np.float32).copy(), 1.0
    if np.issubdtype(vol_stack.dtype, np.floating) and not np.isfinite(vol_stack).all():
        vol_stack = np.nan_to_num(vol_stack, nan=0.0, posinf=255.0, neginf=0.0)
    offs = list(range(-max_off, max_off + 1))
    um_per_px = max(float(voxel_um), 1e-3) * max(float(vx_per_px), 1e-3)
    sig_hp = max(0.8, 37.5 / um_per_px)
    sig_st = max(2.0, 375.0 / um_per_px)
    sig_dz = max(1.0, 112.0 / um_per_px)
    coh_maps = []
    tot_maps = []
    medians = []
    for k in range(D):
        sl = vol_stack[k].astype(np.float32)
        hp = sl - cv2.GaussianBlur(sl, (0, 0), sig_hp)
        gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), sig_st)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), sig_st)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), sig_st)
        trace = jxx + jyy
        diff = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * (jxy ** 2), 0.0))
        valid_tr = (sl > 0.0) & (trace > 0.0)
        med_tr = float(np.median(trace[valid_tr])) if valid_tr.any() else float(np.median(trace))
        eps_tr = max(1e-3, 0.05 * med_tr)
        coh = diff / (trace + eps_tr)
        coh_maps.append(coh)
        tot_maps.append(np.sqrt(np.maximum(trace, 0.0) + 1e-6))
        med_coh = float(np.median(coh[valid_tr])) if valid_tr.any() else float(np.median(coh))
        medians.append(med_coh + 1e-4)
    coh_stack = np.stack(coh_maps, axis=0)
    tot_stack = np.stack(tot_maps, axis=0)
    coh_norm = coh_stack / np.maximum(coh_stack.mean(axis=0, keepdims=True), 1e-6)
    tot_norm = tot_stack / np.maximum(tot_stack.mean(axis=0, keepdims=True), 1e-6)
    comb_stack = 0.5 * coh_norm + 0.5 * tot_norm
    off_arr = np.asarray(offs, dtype=np.float32)[:, None, None]
    in_c = (off_arr >= dz_lo[None] - 0.5) & (off_arr <= dz_hi[None] + 0.5)
    # Anchor tightly to dz_atlas (+-1.5 vx) so SO(2) fiber coherence refines sub-voxel depth ON the sheet, never drifting into air/cracks.
    score = np.where(in_c, comb_stack - 0.12 * (off_arr - dz_atlas[None]) ** 2, -1e4)
    w = np.exp((score - score.max(axis=0, keepdims=True)) * 10.0) * in_c
    w_sum = w.sum(axis=0, keepdims=True)
    dz_hv = np.where(w_sum[0] > 1e-6, (off_arr * w).sum(axis=0) / np.maximum(w_sum[0], 1e-6), dz_atlas)
    has_c = (dz_hi - dz_lo) > 1e-4
    off_c = (dz_lo > 0.5) | (dz_hi < -0.5)
    sig_dz_off = max(0.8, 32.0 / um_per_px)
    if has_c.any() and not has_c.all():
        wc = has_c.astype(np.float32)
        sm_c = cv2.GaussianBlur(dz_hv * wc, (0, 0), sig_dz) / np.maximum(cv2.GaussianBlur(wc, (0, 0), sig_dz), 1e-5)
        if off_c.any():
            sm_f = cv2.GaussianBlur(dz_hv * wc, (0, 0), sig_dz_off) / np.maximum(cv2.GaussianBlur(wc, (0, 0), sig_dz_off), 1e-5)
            ow = cv2.GaussianBlur(off_c.astype(np.float32), (0, 0), max(0.8, 28.0 / um_per_px))
            sm = (1.0 - ow) * sm_c + ow * sm_f
        else:
            sm = sm_c
        dz_final = np.where(has_c, np.clip(sm, dz_lo, dz_hi), dz_atlas).astype(np.float32)
    else:
        sm_c = cv2.GaussianBlur(dz_hv, (0, 0), sig_dz)
        if off_c.any():
            sm_f = cv2.GaussianBlur(dz_hv, (0, 0), sig_dz_off)
            ow = cv2.GaussianBlur(off_c.astype(np.float32), (0, 0), max(0.8, 28.0 / um_per_px))
            sm = (1.0 - ow) * sm_c + ow * sm_f
        else:
            sm = sm_c
        dz_final = np.clip(sm, dz_lo, dz_hi).astype(np.float32)
    hv_span = float(max(medians) / max(min(medians), 1e-6))
    return dz_final, hv_span


def _excess_slope_diffuse(
    u: np.ndarray,
    v: np.ndarray,
    thr: float,
    n_iters: int,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
) -> np.ndarray:
    """Explicit 4-neighbor excess-slope diffusion (dt=0.22 <= 0.25 unconditionally stable), optionally projected to [lo, hi]."""
    u = u.astype(np.float32, copy=True)
    mr = v[:, :-1] & v[:, 1:]
    md = v[:-1, :] & v[1:, :]
    for _ in range(int(n_iters)):
        dr = u[:, 1:] - u[:, :-1]
        dd = u[1:, :] - u[:-1, :]
        fr = np.where(mr & (np.abs(dr) > thr), np.sign(dr) * (np.abs(dr) - thr), 0.0)
        fd = np.where(md & (np.abs(dd) > thr), np.sign(dd) * (np.abs(dd) - thr), 0.0)
        div = np.zeros_like(u)
        div[:, :-1] += fr
        div[:, 1:] -= fr
        div[:-1, :] += fd
        div[1:, :] -= fd
        u = u + 0.22 * div
        if lo is not None:
            u = np.maximum(u, lo)
        if hi is not None:
            u = np.minimum(u, hi)
        u = np.where(v, u, 0.0)
    return u.astype(np.float32)


def smooth_dz_slope_limited(
    dz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    max_slope: float | None = None,
    vx_per_px: float = 1.0,
    n_iters: int = 40,
    config=None,
    dz_lo: np.ndarray | None = None,
    dz_hi: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-scale (4x -> 2x -> 1x) soft anisotropic excess-slope diffusion to reduce 3D ink-slab shear.

    Flux is zero where `|grad dz| <= max_slope * vx_per_px`, leaving gentle sheet undulations untouched while
    softening steep crater cliffs for 3D ink detectors. When `dz_lo` and/or `dz_hi` are given, every scale
    update and fine diffusion step is projected back onto `[dz_lo, dz_hi]` so smoothing never pushes a valid
    vertex outside its selected same-sheet corridor. Set `max_slope=0.0` to disable.
    """
    eff_slope = float(max_slope) if max_slope is not None else (float(config.max_slope) if config is not None else 0.10)
    if not (math.isfinite(eff_slope) and eff_slope >= 0.0):
        raise ValueError(f"max_slope must be finite >= 0, got {eff_slope}")
    if not (math.isfinite(vx_per_px) and float(vx_per_px) > 0.0):
        raise ValueError(f"vx_per_px must be finite > 0, got {vx_per_px}")
    if int(n_iters) < 0:
        raise ValueError(f"n_iters must be >= 0, got {n_iters}")
    u = np.nan_to_num(dz.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    if u.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) dz array, got shape {u.shape}")
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape != u.shape:
            raise ValueError(f"valid shape {v.shape} must match dz shape {u.shape}")
        u = np.where(v, u, 0.0)
    else:
        v = np.ones(u.shape, dtype=bool)
    lo_arr: np.ndarray | None = None
    hi_arr: np.ndarray | None = None
    if dz_lo is not None:
        lo_arr = np.nan_to_num(np.asarray(dz_lo, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if lo_arr.shape != u.shape:
            raise ValueError(f"dz_lo shape {lo_arr.shape} must match dz shape {u.shape}")
    if dz_hi is not None:
        hi_arr = np.nan_to_num(np.asarray(dz_hi, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if hi_arr.shape != u.shape:
            raise ValueError(f"dz_hi shape {hi_arr.shape} must match dz shape {u.shape}")
    if lo_arr is not None and hi_arr is not None:
        lo_arr = np.minimum(lo_arr, hi_arr)
    if lo_arr is not None:
        u = np.where(v, np.maximum(u, lo_arr), 0.0).astype(np.float32)
    if hi_arr is not None:
        u = np.where(v, np.minimum(u, hi_arr), 0.0).astype(np.float32)
    H, W = u.shape
    if eff_slope == 0.0 or int(n_iters) == 0 or H < 2 or W < 2:
        return u
    base_thr = eff_slope * float(vx_per_px)
    wf = v.astype(np.float32)
    for scale in (4, 2, 1):
        if scale == 1 or min(H, W) < 4 * scale:
            if scale == 1:
                u = _excess_slope_diffuse(u, v, base_thr, int(n_iters), lo=lo_arr, hi=hi_arr)
            continue
        hs, ws = max(2, H // scale), max(2, W // scale)
        num_c = cv2.resize(u * wf, (ws, hs), interpolation=cv2.INTER_AREA)
        den_c = cv2.resize(wf, (ws, hs), interpolation=cv2.INTER_AREA)
        # Require fully valid coarse cells so thin 1-3 px cracks/holes never bridge across scales
        vc = den_c > 0.99
        uc0 = np.where(vc, num_c / np.maximum(den_c, 1e-6), 0.0).astype(np.float32)
        uc1 = _excess_slope_diffuse(uc0, vc, base_thr * float(scale), int(n_iters))
        delta_c = np.where(vc, uc1 - uc0, 0.0).astype(np.float32)
        delta_f = cv2.resize(delta_c, (W, H), interpolation=cv2.INTER_LINEAR)
        vc_fine = cv2.resize(vc.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
        u = np.where(v & vc_fine, u + delta_f, u).astype(np.float32)
        if lo_arr is not None:
            u = np.maximum(u, lo_arr)
        if hi_arr is not None:
            u = np.minimum(u, hi_arr)
        u = np.where(v, u, 0.0).astype(np.float32)
    return u.astype(np.float32)


def compute_valley_crossing_pct(
    b_stack: np.ndarray,
    dz_final: np.ndarray,
    valid: np.ndarray,
    max_off: int = 8,
    valley_thr: float = 0.20,
) -> float:
    """Fraction (%) of valid on-sheet pixels whose path 0 -> dz_final crosses an air valley (< valley_thr)."""
    if not valid.any():
        return 0.0
    if b_stack.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) b_stack, got shape {b_stack.shape}")
    D, H, W = b_stack.shape
    if D != 2 * max_off + 1:
        raise ValueError(f"Expected b_stack depth {2 * max_off + 1} for max_off={max_off}, got {D}")
    b_clean = np.nan_to_num(b_stack.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    mid = max_off
    k_tgt = np.clip(np.rint(dz_final + max_off).astype(np.int32), 0, D - 1)
    lo = np.minimum(mid, k_tgt)
    hi = np.maximum(mid, k_tgt)
    offs = np.arange(D, dtype=np.int32)[:, None, None]
    on_path = (offs >= lo[None]) & (offs <= hi[None]) & (offs != mid)
    min_on_path = np.where(on_path, b_clean, 1.0).min(axis=0)
    started_on_sheet = b_clean[mid] >= valley_thr
    on_valid = valid & started_on_sheet
    if not on_valid.any():
        return 0.0
    moved = np.abs(k_tgt - mid) >= 2
    crossed = on_valid & moved & (min_on_path < valley_thr)
    return float(crossed.sum() / max(int(on_valid.sum()), 1) * 100.0)


def detect_fiber_tilt_deg(sl: np.ndarray, max_deg: float = 90.0, *, voxel_um: float = 9.362) -> float:
    """2D FFT Dominant-Fiber-Angle detector in image coordinates supporting full [-90, +90] degrees."""
    if sl.ndim != 2 or sl.size < 256:
        return 0.0
    H, W = sl.shape
    cy, cx = H // 2, W // 2
    s = min(H, W, 1024)
    crop = sl[cy - s // 2 : cy - s // 2 + s, cx - s // 2 : cx - s // 2 + s].astype(np.float32)
    if not np.isfinite(crop).all():
        crop = np.nan_to_num(crop, nan=0.0, posinf=0.0, neginf=0.0)
    if crop.size < 256 or float(np.std(crop)) < 1e-5:
        return 0.0
    crop = crop - crop.mean()
    win = np.hanning(crop.shape[0])[:, None] * np.hanning(crop.shape[1])[None, :]
    F_mag = np.abs(np.fft.fftshift(np.fft.fft2(crop * win)))
    ch, cw = crop.shape
    yy, xx = np.indices((ch, cw), dtype=np.float32)
    ky = (yy - (ch // 2)) / float(ch)
    kx = (xx - (cw // 2)) / float(cw)
    freq = np.hypot(kx, ky)
    v_um = float(voxel_um) if (math.isfinite(voxel_um) and voxel_um > 0.0) else 9.362
    p_min = max(2.5, 37.45 / v_um)
    p_max = max(p_min + 2.0, 131.07 / v_um)
    mask = (freq >= 1.0 / p_max) & (freq <= 1.0 / p_min)
    if not mask.any():
        return 0.0
    ang_deg = np.degrees(np.arctan2(-kx[mask], ky[mask]))
    ang_deg = ((ang_deg + 90.0) % 180.0) - 90.0
    w_mag = F_mag[mask] ** 2
    if float(w_mag.sum()) <= 1e-12:
        return 0.0
    hist, edges = np.histogram(ang_deg, bins=180, range=(-90.0, 90.0), weights=w_mag)
    k_sm = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    hist_pad = np.concatenate([hist[-2:], hist, hist[:2]])
    hist_sm = np.convolve(hist_pad, k_sm, mode="valid")
    centers = 0.5 * (edges[:-1] + edges[1:])
    if max_deg < 89.5:
        keep = np.abs(centers) <= max(float(max_deg), 0.5)
        hist_sm = np.where(keep, hist_sm, -1.0)
    best = int(np.argmax(hist_sm))
    return round(float(centers[best]), 2)


def _ray_aabb_dz_bounds(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    x_max: float,
    y_max: float,
    z_max: float,
    max_off: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact [dz_lo, dz_hi] keeping p + dz * n inside [0, x_max] x [0, y_max] x [0, z_max]."""
    in_box = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= 0.0)
        & (x <= float(x_max))
        & (y >= 0.0)
        & (y <= float(y_max))
        & (z >= 0.0)
        & (z <= float(z_max))
    )
    lo = np.full(x.shape, -float(max_off), dtype=np.float32)
    hi = np.full(x.shape, float(max_off), dtype=np.float32)
    feasible = in_box.copy()
    for p, d, hi_b in ((x, nx, float(x_max)), (y, ny, float(y_max)), (z, nz, float(z_max))):
        moving = np.abs(d) > 1e-6
        safe_d = np.where(moving, d, 1.0)
        t0 = (0.0 - p) / safe_d
        t1 = (hi_b - p) / safe_d
        ax_lo = np.minimum(t0, t1)
        ax_hi = np.maximum(t0, t1)
        lo = np.where(moving, np.maximum(lo, ax_lo), lo)
        hi = np.where(moving, np.minimum(hi, ax_hi), hi)
        feasible &= moving | ((p >= 0.0) & (p <= hi_b))
    feasible &= lo <= hi
    lo = np.where(feasible, lo, 0.0).astype(np.float32)
    hi = np.where(feasible, hi, 0.0).astype(np.float32)
    return lo, hi, in_box


def _sample_native_to_stored(dz_native: np.ndarray, H_orig: int, W_orig: int, uv_step: int) -> np.ndarray:
    """Endpoint-aligned (`align_corners=True`) inverse sampling from native `(H, W)` to stored `(H_orig, W_orig)`.

    Any unsampled trailing rows or columns past `((Hg - 1) * uv_step, (Wg - 1) * uv_step)` are frozen at `0.0`
    so `--uv-step > 1` never extrapolates offsets onto unchecked edges.
    """
    dz_f = np.asarray(dz_native, dtype=np.float32)
    H_nat, W_nat = dz_f.shape
    if (H_nat, W_nat) == (H_orig, W_orig) and uv_step == 1:
        return dz_f.copy()
    Hg = len(range(0, H_orig, uv_step))
    Wg = len(range(0, W_orig, uv_step))
    if Wg > 1 and W_nat > 1:
        col_u = np.minimum(np.arange(W_orig, dtype=np.float32) / float(uv_step), float(Wg - 1))
        mx_1d = col_u * (float(W_nat - 1) / float(Wg - 1))
    else:
        mx_1d = np.zeros(W_orig, dtype=np.float32)
    if Hg > 1 and H_nat > 1:
        row_v = np.minimum(np.arange(H_orig, dtype=np.float32) / float(uv_step), float(Hg - 1))
        my_1d = row_v * (float(H_nat - 1) / float(Hg - 1))
    else:
        my_1d = np.zeros(H_orig, dtype=np.float32)
    map_x = np.broadcast_to(mx_1d[None, :], (H_orig, W_orig)).astype(np.float32, copy=True)
    map_y = np.broadcast_to(my_1d[:, None], (H_orig, W_orig)).astype(np.float32, copy=True)
    out = cv2.remap(dz_f, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    max_r = (Hg - 1) * uv_step
    max_c = (Wg - 1) * uv_step
    if max_r + 1 < H_orig:
        out[max_r + 1 :, :] = 0.0
    if max_c + 1 < W_orig:
        out[:, max_c + 1 :] = 0.0
    return out


def _upsample_stored_to_native(
    arr_orig: np.ndarray,
    ok_orig: np.ndarray,
    H_nat: int,
    W_nat: int,
    uv_step: int,
) -> np.ndarray:
    """Exact endpoint-aligned upsampling from stored `(H_orig, W_orig)` matching `upsample_tifxyz_to_native`."""
    arr_g = arr_orig[::uv_step, ::uv_step]
    ok_g = ok_orig[::uv_step, ::uv_step]
    Hg, Wg = arr_g.shape
    if (H_nat, W_nat) == (Hg, Wg):
        return arr_g.astype(np.float32, copy=True)
    filled = _fill_invalid_nearest(arr_g, ok_g)
    map_x = np.linspace(0.0, float(max(Wg - 1, 0)), W_nat, dtype=np.float32)[None, :].repeat(H_nat, axis=0)
    map_y = np.linspace(0.0, float(max(Hg - 1, 0)), H_nat, dtype=np.float32)[:, None].repeat(W_nat, axis=1)
    return cv2.remap(filled.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _finite_diff_valid(arr: np.ndarray, ok: np.ndarray, axis: int) -> np.ndarray:
    """Centered finite differences inside, one-sided at borders/holes, matching `vcr::grid::Derivatives`."""
    out = np.zeros_like(arr, dtype=np.float32)
    n = arr.shape[axis]
    if n < 2:
        return out
    if axis == 1:
        has_l = np.zeros_like(ok)
        has_r = np.zeros_like(ok)
        has_l[:, 1:] = ok[:, :-1] & ok[:, 1:]
        has_r[:, :-1] = ok[:, :-1] & ok[:, 1:]
        both = has_l & has_r
        out[:, 1:-1] = np.where(both[:, 1:-1], 0.5 * (arr[:, 2:] - arr[:, :-2]), out[:, 1:-1])
        only_r = has_r & (~both)
        out[:, :-1] = np.where(only_r[:, :-1], arr[:, 1:] - arr[:, :-1], out[:, :-1])
        only_l = has_l & (~both) & (~only_r)
        out[:, 1:] = np.where(only_l[:, 1:], arr[:, 1:] - arr[:, :-1], out[:, 1:])
    else:
        has_u = np.zeros_like(ok)
        has_d = np.zeros_like(ok)
        has_u[1:, :] = ok[:-1, :] & ok[1:, :]
        has_d[:-1, :] = ok[:-1, :] & ok[1:, :]
        both = has_u & has_d
        out[1:-1, :] = np.where(both[1:-1, :], 0.5 * (arr[2:, :] - arr[:-2, :]), out[1:-1, :])
        only_d = has_d & (~both)
        out[:-1, :] = np.where(only_d[:-1, :], arr[1:, :] - arr[:-1, :], out[:-1, :])
        only_u = has_u & (~both) & (~only_d)
        out[1:, :] = np.where(only_u[1:, :], arr[1:, :] - arr[:-1, :], out[1:, :])
    return out


def _hermite_derivs(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    z_orig: np.ndarray,
    ok_orig: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]:
    """Precompute `(arr, du, dv, duv)` for exact Hermite bicubic evaluation matching VC3D / `vc_reader`."""
    out = []
    for arr in (x_orig, y_orig, z_orig):
        a = arr.astype(np.float32, copy=False)
        du = _finite_diff_valid(a, ok_orig, axis=1)
        dv = _finite_diff_valid(a, ok_orig, axis=0)
        duv = _finite_diff_valid(du, ok_orig, axis=0)
        out.append((a, du, dv, duv))
    return tuple(out)


def _hermite_eval_from_derivs(
    derivs: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...],
    ok_orig: np.ndarray,
    rows_q: np.ndarray,
    cols_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact bicubic Hermite coordinates at `(rows_q, cols_q)` using precomputed derivatives."""
    H_orig, W_orig = ok_orig.shape
    if H_orig < 2 or W_orig < 2:
        z0 = np.zeros_like(rows_q, dtype=np.float32)
        return z0, z0.copy(), z0.copy(), np.zeros_like(rows_q, dtype=bool)
    in_b = (
        np.isfinite(rows_q) & np.isfinite(cols_q)
        & (rows_q >= 0.0) & (rows_q <= float(H_orig - 1))
        & (cols_q >= 0.0) & (cols_q <= float(W_orig - 1))
    )
    r0 = np.clip(np.floor(np.where(in_b, rows_q, 0.0)).astype(np.int32), 0, H_orig - 2)
    c0 = np.clip(np.floor(np.where(in_b, cols_q, 0.0)).astype(np.int32), 0, W_orig - 2)
    w = np.clip(np.where(in_b, rows_q, 0.0) - r0.astype(np.float32), 0.0, 1.0).astype(np.float32)
    u = np.clip(np.where(in_b, cols_q, 0.0) - c0.astype(np.float32), 0.0, 1.0).astype(np.float32)
    r1 = r0 + 1
    c1 = c0 + 1
    ok_out = in_b & ok_orig[r0, c0] & ok_orig[r0, c1] & ok_orig[r1, c0] & ok_orig[r1, c1]

    u2, u3 = u * u, u * u * u
    w2, w3 = w * w, w * w * w
    bx_p0 = 2.0 * u3 - 3.0 * u2 + 1.0
    bx_m0 = u3 - 2.0 * u2 + u
    bx_p1 = -2.0 * u3 + 3.0 * u2
    bx_m1 = u3 - u2
    by_p0 = 2.0 * w3 - 3.0 * w2 + 1.0
    by_m0 = w3 - 2.0 * w2 + w
    by_p1 = -2.0 * w3 + 3.0 * w2
    by_m1 = w3 - w2

    outs = []
    for a, du, dv, duv in derivs:
        q0 = a[r0, c0] * bx_p0 + du[r0, c0] * bx_m0 + a[r0, c1] * bx_p1 + du[r0, c1] * bx_m1
        q1 = a[r1, c0] * bx_p0 + du[r1, c0] * bx_m0 + a[r1, c1] * bx_p1 + du[r1, c1] * bx_m1
        rr0 = dv[r0, c0] * bx_p0 + duv[r0, c0] * bx_m0 + dv[r0, c1] * bx_p1 + duv[r0, c1] * bx_m1
        rr1 = dv[r1, c0] * bx_p0 + duv[r1, c0] * bx_m0 + dv[r1, c1] * bx_p1 + duv[r1, c1] * bx_m1
        pos = q0 * by_p0 + rr0 * by_m0 + q1 * by_p1 + rr1 * by_m1
        outs.append(np.where(ok_out, pos, -1.0).astype(np.float32))
    return outs[0], outs[1], outs[2], ok_out


def _hermite_eval_grid(
    derivs: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...],
    ok_orig: np.ndarray,
    rows_1d: np.ndarray,
    cols_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-identical to `_hermite_eval_from_derivs` on `meshgrid(rows_1d, cols_1d, indexing="ij")`.

    On a product grid the u-direction Hermite blends depend only on (stored row, sample column), so they are
    formed once per stored row instead of once per sample; every float32 operation keeps the per-sample order
    of `_hermite_eval_from_derivs`, which is what makes the result exact rather than approximately equal.
    """
    H_orig, W_orig = ok_orig.shape
    n_r, n_c = int(rows_1d.size), int(cols_1d.size)
    if H_orig < 2 or W_orig < 2 or n_r == 0 or n_c == 0:
        z0 = np.zeros((n_r, n_c), dtype=np.float32)
        return z0, z0.copy(), z0.copy(), np.zeros((n_r, n_c), dtype=bool)
    in_r = np.isfinite(rows_1d) & (rows_1d >= 0.0) & (rows_1d <= float(H_orig - 1))
    in_c = np.isfinite(cols_1d) & (cols_1d >= 0.0) & (cols_1d <= float(W_orig - 1))
    rows_safe = np.where(in_r, rows_1d, 0.0)
    cols_safe = np.where(in_c, cols_1d, 0.0)
    r0 = np.clip(np.floor(rows_safe).astype(np.int32), 0, H_orig - 2)
    c0 = np.clip(np.floor(cols_safe).astype(np.int32), 0, W_orig - 2)
    w = np.clip(rows_safe - r0.astype(np.float32), 0.0, 1.0).astype(np.float32)[:, None]
    u = np.clip(cols_safe - c0.astype(np.float32), 0.0, 1.0).astype(np.float32)
    c1 = c0 + 1
    ra, rb = int(r0.min()), int(r0.max()) + 2
    l0 = r0 - ra
    l1 = l0 + 1
    ok_cols = ok_orig[ra:rb, c0] & ok_orig[ra:rb, c1]
    ok_out = (in_r[:, None] & in_c[None, :]) & ok_cols[l0] & ok_cols[l1]

    u2, u3 = u * u, u * u * u
    w2, w3 = w * w, w * w * w
    bx_p0 = 2.0 * u3 - 3.0 * u2 + 1.0
    bx_m0 = u3 - 2.0 * u2 + u
    bx_p1 = -2.0 * u3 + 3.0 * u2
    bx_m1 = u3 - u2
    by_p0 = 2.0 * w3 - 3.0 * w2 + 1.0
    by_m0 = w3 - 2.0 * w2 + w
    by_p1 = -2.0 * w3 + 3.0 * w2
    by_m1 = w3 - w2

    outs = []
    for a, du, dv, duv in derivs:
        a_r, du_r, dv_r, duv_r = a[ra:rb], du[ra:rb], dv[ra:rb], duv[ra:rb]
        q_rows = a_r[:, c0] * bx_p0 + du_r[:, c0] * bx_m0 + a_r[:, c1] * bx_p1 + du_r[:, c1] * bx_m1
        t_rows = dv_r[:, c0] * bx_p0 + duv_r[:, c0] * bx_m0 + dv_r[:, c1] * bx_p1 + duv_r[:, c1] * bx_m1
        pos = q_rows[l0] * by_p0
        pos += t_rows[l0] * by_m0
        pos += q_rows[l1] * by_p1
        pos += t_rows[l1] * by_m1
        outs.append(np.where(ok_out, pos, -1.0).astype(np.float32))
    return outs[0], outs[1], outs[2], ok_out


def _bicubic_hermite_sample_surface(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    z_orig: np.ndarray,
    ok_orig: np.ndarray,
    rows_q: np.ndarray,
    cols_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact bicubic Hermite surface evaluation matching VC3D / `vc_reader` (`points.hpp:77-138`)."""
    H_orig, W_orig = x_orig.shape
    if H_orig < 2 or W_orig < 2:
        z0 = np.zeros_like(rows_q, dtype=np.float32)
        return z0, z0.copy(), z0.copy(), np.zeros_like(rows_q, dtype=bool)
    return _hermite_eval_from_derivs(_hermite_derivs(x_orig, y_orig, z_orig, ok_orig), ok_orig, rows_q, cols_q)


def _trilinear_u8(cube_u8: np.ndarray, sz: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """Fast 8-corner trilinear interpolation directly on a `uint8` 3D tile (no full-tile float32 copy)."""
    s_max = cube_u8.shape[0] - 1
    sz_c = np.clip(sz, 0.0, float(s_max))
    sy_c = np.clip(sy, 0.0, float(s_max))
    sx_c = np.clip(sx, 0.0, float(s_max))
    z0 = np.floor(sz_c).astype(np.int32)
    y0 = np.floor(sy_c).astype(np.int32)
    x0 = np.floor(sx_c).astype(np.int32)
    z1 = np.minimum(z0 + 1, s_max)
    y1 = np.minimum(y0 + 1, s_max)
    x1 = np.minimum(x0 + 1, s_max)
    wz = (sz_c - z0).astype(np.float32)
    wy = (sy_c - y0).astype(np.float32)
    wx = (sx_c - x0).astype(np.float32)
    iz, iy, ix = 1.0 - wz, 1.0 - wy, 1.0 - wx
    w_00, w_01, w_10, w_11 = iz * iy, iz * wy, wz * iy, wz * wy
    n_y, n_x = cube_u8.shape[1], cube_u8.shape[2]
    if n_y != cube_u8.shape[0] or n_x != cube_u8.shape[0]:
        raise ValueError(f"3D probability tile must be cubic, got shape {cube_u8.shape}")
    flat = cube_u8.reshape(-1)
    z0_row, z1_row = z0.astype(np.int64) * n_y, z1.astype(np.int64) * n_y
    row_00 = (z0_row + y0) * n_x
    row_01 = (z0_row + y1) * n_x
    row_10 = (z1_row + y0) * n_x
    row_11 = (z1_row + y1) * n_x
    v = (
        flat[row_00 + x0] * (w_00 * ix)
        + flat[row_00 + x1] * (w_00 * wx)
        + flat[row_01 + x0] * (w_01 * ix)
        + flat[row_01 + x1] * (w_01 * wx)
        + flat[row_10 + x0] * (w_10 * ix)
        + flat[row_10 + x1] * (w_10 * wx)
        + flat[row_11 + x0] * (w_11 * ix)
        + flat[row_11 + x1] * (w_11 * wx)
    )
    return (v * (1.0 / 255.0)).astype(np.float32)


class _TileProbCache:
    """Spatially indexed bounded-RAM 3D Atlas probability cache (uint8 in RAM + raw memmap disk spill)."""

    def __init__(
        self,
        *,
        ram_limit: int = 256,
        side: int = 128,
        max_open_mmaps: int = 256,
        spill_parent: Path | None = None,
        warn_free_bytes: int = 5 * 1024**3,
        min_free_bytes: int = 1 * 1024**3,
        disk_check_interval: int = 500,
    ) -> None:
        self.ram_limit = max(0, int(ram_limit))
        self.side = int(side)
        self._max_open_mmaps = max(1, int(max_open_mmaps))
        self._spill_parent = Path(spill_parent) if spill_parent is not None else None
        self._warn_free_bytes = max(0, int(warn_free_bytes))
        self._min_free_bytes = max(0, int(min_free_bytes))
        self._disk_check_interval = max(1, int(disk_check_interval))
        self._warned_low_disk = False
        # Each tile entry: (z0, y0, x0, np.ndarray | Path)
        self._tiles: list[tuple[int, int, int, np.ndarray | Path]] = []
        self._n_ram = 0
        self.spilled_tiles = 0
        self.spilled_bytes = 0
        self._bins: dict[int, list[int]] = {}
        self._mmap_lru: OrderedDict[int, np.memmap] = OrderedDict()
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None

    @property
    def spill_dir(self) -> Path | None:
        return Path(self._tmp_dir.name) if self._tmp_dir is not None else None

    def __enter__(self) -> "_TileProbCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        while self._mmap_lru:
            _, mm = self._mmap_lru.popitem(last=False)
            try:
                mm._mmap.close()
            except Exception:
                pass
            del mm
        self._tiles.clear()
        self._bins.clear()
        self._n_ram = 0
        self.spilled_tiles = 0
        self.spilled_bytes = 0
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __bool__(self) -> bool:
        return bool(self._tiles)

    def __len__(self) -> int:
        return len(self._tiles)

    def add(self, z0: int, y0: int, x0: int, b_prob: np.ndarray) -> None:
        iz0, iy0, ix0 = int(z0), int(y0), int(x0)
        arr_u8 = np.ascontiguousarray(np.clip(np.rint(np.asarray(b_prob, dtype=np.float32) * 255.0), 0.0, 255.0), dtype=np.uint8)
        tid = len(self._tiles)
        if self._n_ram < self.ram_limit:
            self._tiles.append((iz0, iy0, ix0, arr_u8))
            self._n_ram += 1
        else:
            if self._tmp_dir is None:
                if self._spill_parent is not None:
                    self._spill_parent.mkdir(parents=True, exist_ok=True)
                self._tmp_dir = tempfile.TemporaryDirectory(
                    prefix=".auto_enhance_tiles_",
                    dir=str(self._spill_parent) if self._spill_parent is not None else None,
                )
            if self.spilled_tiles == 0 or (self.spilled_tiles % self._disk_check_interval == 0):
                check_dir = Path(self._tmp_dir.name)
                free_b = shutil.disk_usage(check_dir).free
                if free_b < self._min_free_bytes:
                    raise OSError(
                        errno.ENOSPC,
                        f"Insufficient free disk space under {check_dir} "
                        f"({free_b / (1024.0**3):.2f} GiB < {self._min_free_bytes / (1024.0**3):.2f} GiB) "
                        f"for 3D Atlas tile spill; pass --cache-dir on a larger disk or --zarr-level 1.",
                    )
                if free_b < self._warn_free_bytes and not self._warned_low_disk:
                    self._warned_low_disk = True
                    print(
                        f"[AutoEnhancer] WARNING: low free disk space under {check_dir} "
                        f"({free_b / (1024.0**3):.2f} GiB < {self._warn_free_bytes / (1024.0**3):.2f} GiB) "
                        f"during 3D Atlas tile spill; consider --cache-dir on a larger disk or --zarr-level 1.",
                        file=sys.stderr,
                        flush=True,
                    )
            p = Path(self._tmp_dir.name) / f"t_{tid}.u8"
            arr_u8.tofile(p)
            self.spilled_tiles += 1
            self.spilled_bytes += int(arr_u8.nbytes)
            self._tiles.append((iz0, iy0, ix0, p))
        s = self.side
        s_end = s - 1
        for bz in range(max(0, iz0 // s), (iz0 + s_end) // s + 1):
            for by in range(max(0, iy0 // s), (iy0 + s_end) // s + 1):
                for bx in range(max(0, ix0 // s), (ix0 + s_end) // s + 1):
                    key = (bz << 40) | (by << 20) | bx
                    self._bins.setdefault(key, []).append(tid)

    def get_tile(self, tid: int) -> tuple[int, int, int, np.ndarray]:
        z0, y0, x0, payload = self._tiles[tid]
        if isinstance(payload, np.ndarray):
            return z0, y0, x0, payload
        mm = self._mmap_lru.get(tid)
        if mm is not None:
            self._mmap_lru.move_to_end(tid)
            return z0, y0, x0, mm
        mm = np.memmap(payload, dtype=np.uint8, mode="r", shape=(self.side, self.side, self.side))
        if len(self._mmap_lru) >= self._max_open_mmaps:
            _, old_mm = self._mmap_lru.popitem(last=False)
            try:
                old_mm._mmap.close()
            except Exception:
                pass
            del old_mm
        self._mmap_lru[tid] = mm
        return z0, y0, x0, mm


_TILE_SAMPLE_WORKERS = max(1, min(8, os.cpu_count() or 1))
_TILE_SAMPLE_PARALLEL_MIN = 32_768
_STRIP_WORKERS = max(1, min(4, os.cpu_count() or 1))
_STRIP_PARALLEL_MIN_SAMPLES = 131_072
_damping_pools: dict[str, ThreadPoolExecutor] = {}
_damping_pools_lock = threading.Lock()


def _damping_pool(name: str, workers: int) -> ThreadPoolExecutor | None:
    """Lazily created shared thread pool; strip tasks never submit to the tile pool, so pools cannot deadlock."""
    if workers <= 1:
        return None
    with _damping_pools_lock:
        pool = _damping_pools.get(name)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
            _damping_pools[name] = pool
        return pool


def _run_all(pool: ThreadPoolExecutor, fn, *iterables) -> list:
    """`pool.map` that returns or raises only once no task is running any more.

    A plain `pool.map` re-raises the first failure while sibling tasks are still running; the caller then
    unwinds and closes the tile cache's memmaps under them, which crashes the process. On a failure or
    Ctrl-C, tasks that have not started are cancelled and the ones in flight are waited for.
    """
    futures: list = []
    interrupted = False
    try:
        for args in zip(*iterables):
            futures.append(pool.submit(fn, *args))
        _wait_futures(futures, return_when=FIRST_EXCEPTION)
    finally:
        for future in futures:
            future.cancel()
        while True:
            try:
                _wait_futures(futures)
                break
            except KeyboardInterrupt:
                interrupted = True
    if interrupted:
        raise KeyboardInterrupt
    for future in futures:
        if not future.cancelled() and future.exception() is not None:
            raise future.exception()
    return [future.result() for future in futures]


def _sample_b_from_tile_cache(
    x_l0: np.ndarray,
    y_l0: np.ndarray,
    z_l0: np.ndarray,
    mask_eval: np.ndarray,
    level_scale: float,
    vol_shape: tuple[int, int, int],
    tile_cache: _TileProbCache,
    *,
    side: int = 128,
    ray_m: int = 8,
    parallel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 3D Atlas `b_prob` tiles directly via O(touched bins) spatial lookup (core-first, zero ray fallback)."""
    H, W = mask_eval.shape
    Z_vol, Y_vol, X_vol = vol_shape
    inv_sc = 1.0 / max(float(level_scale), 1e-6)
    if not tile_cache:
        return np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=bool)
    if mask_eval.all():
        q_flat = None
        xq = np.reshape(x_l0, -1).astype(np.float64) * inv_sc
        yq = np.reshape(y_l0, -1).astype(np.float64) * inv_sc
        zq = np.reshape(z_l0, -1).astype(np.float64) * inv_sc
    else:
        q_flat = np.flatnonzero(mask_eval)
        xq = np.reshape(x_l0, -1)[q_flat].astype(np.float64) * inv_sc
        yq = np.reshape(y_l0, -1)[q_flat].astype(np.float64) * inv_sc
        zq = np.reshape(z_l0, -1)[q_flat].astype(np.float64) * inv_sc
    in_vol = (
        np.isfinite(xq) & np.isfinite(yq) & np.isfinite(zq)
        & (xq >= 0.0) & (xq <= float(X_vol - 1))
        & (yq >= 0.0) & (yq <= float(Y_vol - 1))
        & (zq >= 0.0) & (zq <= float(Z_vol - 1))
    )
    if not in_vol.any():
        return np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=bool)
    if not in_vol.all():
        q_flat = np.flatnonzero(in_vol) if q_flat is None else q_flat[in_vol]
        zq, yq, xq = zq[in_vol], yq[in_vol], xq[in_vol]
    n_q = zq.size
    b_core = np.zeros(n_q, dtype=np.float32)
    w_core = np.zeros(n_q, dtype=np.float32)
    b_marg = np.zeros(n_q, dtype=np.float32)
    w_marg = np.zeros(n_q, dtype=np.float32)
    s_lim = float(side - 1)
    half = float(side) / 2.0

    # Spatial bin grouping: each tile inspects ONLY query points in its overlapping 128^3 bins
    bin_sz = int(tile_cache.side)
    bz = (zq // bin_sz).astype(np.int64)
    by = (yq // bin_sz).astype(np.int64)
    bx = (xq // bin_sz).astype(np.int64)
    keys = (bz << 40) | (by << 20) | bx
    # A dense (bz, by, bx) rank orders points exactly like `keys`; when it fits uint16 the stable sort is a radix
    # sort and returns the same permutation as the stable int64 sort.
    by_lo, bx_lo = int(by.min()), int(bx.min())
    n_by, n_bx = int(by.max()) - by_lo + 1, int(bx.max()) - bx_lo + 1
    rank = ((bz - int(bz.min())) * n_by + (by - by_lo)) * n_bx + (bx - bx_lo)
    if int(rank.max()) < 65536:
        order = np.argsort(rank.astype(np.uint16), kind="stable")
    else:
        order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    starts = np.concatenate(([0], np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1))
    counts = np.diff(np.concatenate((starts, [n_q])))
    ukeys = sorted_keys[starts]

    # Query points are held in bin-sorted order so a tile's candidates are contiguous runs (no per-tile gathers).
    zs_q, ys_q, xs_q = zq[order], yq[order], xq[order]
    del bz, by, bx, keys, rank, sorted_keys, zq, yq, xq
    tile_runs: dict[int, list[tuple[int, int]]] = {}
    bins = tile_cache._bins
    for uk, st, ct in zip(ukeys.tolist(), starts.tolist(), counts.tolist()):
        tids = bins.get(uk)
        if not tids:
            continue
        for tid in tids:
            tile_runs.setdefault(tid, []).append((st, st + ct))

    def _tile_part(runs: list[tuple[int, int]], tile: tuple[int, int, int, np.ndarray]):
        z0, y0, x0, cube_u8 = tile
        if len(runs) == 1:
            lo, hi = runs[0]
            pos = None
            zc, yc, xc = zs_q[lo:hi], ys_q[lo:hi], xs_q[lo:hi]
        else:
            lo = 0
            pos = np.concatenate([np.arange(r_lo, r_hi) for r_lo, r_hi in runs])
            zc, yc, xc = zs_q[pos], ys_q[pos], xs_q[pos]
        sel = np.flatnonzero(
            (zc >= float(z0)) & (zc <= float(z0) + s_lim)
            & (yc >= float(y0)) & (yc <= float(y0) + s_lim)
            & (xc >= float(x0)) & (xc <= float(x0) + s_lim)
        )
        if sel.size == 0:
            return None
        idx = (sel + lo) if pos is None else pos[sel]
        zi, yi, xi = zc[sel], yc[sel], xc[sel]
        sz = (zi - float(z0)).astype(np.float32)
        sy = (yi - float(y0)).astype(np.float32)
        sx = (xi - float(x0)).astype(np.float32)
        wt = np.clip(
            (1.0 - np.abs(sz / half - 1.0)) * (1.0 - np.abs(sy / half - 1.0)) * (1.0 - np.abs(sx / half - 1.0)),
            0.05, 1.0,
        ).astype(np.float32)
        bv = _trilinear_u8(cube_u8, sz, sy, sx)
        z_hi_ok = (zi <= float(Z_vol - 1)) if (z0 + side >= Z_vol) else (zi < float(z0 + side - ray_m))
        y_hi_ok = (yi <= float(Y_vol - 1)) if (y0 + side >= Y_vol) else (yi < float(y0 + side - ray_m))
        x_hi_ok = (xi <= float(X_vol - 1)) if (x0 + side >= X_vol) else (xi < float(x0 + side - ray_m))
        in_core = (
            (zi >= float(z0 + (0 if z0 == 0 else ray_m))) & z_hi_ok
            & (yi >= float(y0 + (0 if y0 == 0 else ray_m))) & y_hi_ok
            & (xi >= float(x0 + (0 if x0 == 0 else ray_m))) & x_hi_ok
        )
        return idx, bv * wt, wt, in_core

    # Tiles are interpolated in parallel batches but always accumulated in `tile_runs` order, so every sample's
    # float32 sum keeps one fixed order. Batches stay within the open-memmap bound of spilled tiles.
    items = list(tile_runs.items())
    pool = (
        _damping_pool("tile_sample", _TILE_SAMPLE_WORKERS)
        if (parallel and n_q >= _TILE_SAMPLE_PARALLEL_MIN and len(items) > 1)
        else None
    )
    batch = min(_TILE_SAMPLE_WORKERS, tile_cache._max_open_mmaps) if pool is not None else 1
    for b_lo in range(0, len(items), batch):
        chunk = items[b_lo : b_lo + batch]
        tiles = [tile_cache.get_tile(tid) for tid, _ in chunk]
        runs_l = [runs for _, runs in chunk]
        parts = _run_all(pool, _tile_part, runs_l, tiles) if (pool is not None and len(chunk) > 1) else [
            _tile_part(runs, tile) for runs, tile in zip(runs_l, tiles)
        ]
        del tiles
        for part in parts:
            if part is None:
                continue
            idx, bw, wt, in_core = part
            if in_core.all():
                b_core[idx] += bw
                w_core[idx] += wt
                continue
            if in_core.any():
                ic = idx[in_core]
                b_core[ic] += bw[in_core]
                w_core[ic] += wt[in_core]
            out_core = ~in_core
            im = idx[out_core]
            b_marg[im] += bw[out_core]
            w_marg[im] += wt[out_core]
    has_core = w_core > 0.0
    has_marg = (~has_core) & (w_marg > 0.0)
    b_sorted = np.where(has_core, b_core / np.maximum(w_core, 1e-6), np.where(has_marg, b_marg / np.maximum(w_marg, 1e-6), 0.0))
    dst = order if q_flat is None else q_flat[order]
    out = np.zeros(H * W, dtype=np.float32)
    cov = np.zeros(H * W, dtype=bool)
    out[dst] = b_sorted
    cov[dst] = has_core | has_marg
    return out.reshape(H, W), cov.reshape(H, W)


def _check_chord_valley_3d(
    xo: np.ndarray,
    yo: np.ndarray,
    zo: np.ndarray,
    xr: np.ndarray,
    yr: np.ndarray,
    zr: np.ndarray,
    abs_dz: np.ndarray,
    cand_mask: np.ndarray,
    *,
    valley_thr: float,
    max_off: int,
    level_scale: float,
    vol_shape: tuple[int, int, int],
    tile_cache: _TileProbCache,
    ray_m: int = 8,
    parallel: bool = True,
) -> np.ndarray:
    """Check interior 0.5-voxel steps along chord `p_orig -> p_rep` for air-valley crossings (`b < valley_thr`)."""
    cand = cand_mask & (abs_dz >= 1.25)
    vcross = np.zeros(cand.shape, dtype=bool)
    if not cand.any():
        return vcross
    cand_flat = np.flatnonzero(cand)
    abs_c = np.reshape(abs_dz, -1)[cand_flat]
    max_half = min(2 * int(max_off) - 1, int(math.floor(float(abs_c.max()) * 2.0 - 0.5)))
    safe_c = np.maximum(abs_c, 1e-6)
    xo_c, yo_c, zo_c = (np.reshape(a, -1)[cand_flat] for a in (xo, yo, zo))
    dx_c = np.reshape(xr, -1)[cand_flat] - xo_c
    dy_c = np.reshape(yr, -1)[cand_flat] - yo_c
    dz_c = np.reshape(zr, -1)[cand_flat] - zo_c
    vcross_c = np.zeros(cand_flat.size, dtype=bool)
    for h in range(1, max_half + 1):
        dist = 0.5 * float(h)
        act = np.flatnonzero((~vcross_c) & (abs_c > dist + 0.25))
        if act.size == 0:
            break
        frac = (dist / safe_c[act]).astype(np.float32)
        xs = (xo_c[act] + frac * dx_c[act])[None, :]
        ys = (yo_c[act] + frac * dy_c[act])[None, :]
        zs = (zo_c[act] + frac * dz_c[act])[None, :]
        bs, cs = _sample_b_from_tile_cache(
            xs, ys, zs, np.ones(xs.shape, dtype=bool), level_scale, vol_shape, tile_cache,
            side=tile_cache.side, ray_m=ray_m, parallel=parallel,
        )
        vcross_c[act] = cs[0] & (bs[0] < valley_thr)
    vcross.reshape(-1)[cand_flat] = vcross_c
    return vcross


def _dilate_4x4_cells(changed_v: np.ndarray, n_cells_r: int, n_cells_c: int) -> np.ndarray:
    """Return boolean mask of cells `(r, c)` whose 4x4 Hermite stencil `[r-1..r+2, c-1..c+2]` overlaps `changed_v`."""
    H_o, W_o = changed_v.shape
    out = np.zeros((n_cells_r, n_cells_c), dtype=bool)
    if not changed_v.any():
        return out
    rr_base = np.arange(n_cells_r, dtype=np.int32)
    cc_base = np.arange(n_cells_c, dtype=np.int32)
    for dr in (-1, 0, 1, 2):
        vr = np.clip(rr_base + dr, 0, H_o - 1)
        for dc in (-1, 0, 1, 2):
            vc = np.clip(cc_base + dc, 0, W_o - 1)
            out |= changed_v[np.ix_(vr, vc)]
    return out


def _mark_phase1_vertices(
    bad_v: np.ndarray,
    bm: np.ndarray,
    bstr: np.ndarray,
    rq: np.ndarray,
    cq: np.ndarray,
    dz_s: np.ndarray,
    it: int,
) -> None:
    """Mark nearest vertices (and single dominant corner / 4x4 Hermite tangent vertex for stuck strong violations)."""
    if not bm.any():
        return
    H_orig, W_orig = dz_s.shape
    bi, bj = np.where(bm)
    rf, cf = rq[bi, bj], cq[bi, bj]
    rn = np.clip(np.rint(rf).astype(np.int32), 0, H_orig - 1)
    cn = np.clip(np.rint(cf).astype(np.int32), 0, W_orig - 1)
    bad_v[rn, cn] = True
    if it >= 8:
        stuck = bstr[bi, bj] & (np.abs(dz_s[rn, cn]) < 0.5)
        if stuck.any():
            rfs, cfs = rf[stuck], cf[stuck]
            r0s = np.clip(np.floor(rfs).astype(np.int32), 0, max(H_orig - 2, 0))
            c0s = np.clip(np.floor(cfs).astype(np.int32), 0, max(W_orig - 2, 0))
            r1s = np.minimum(r0s + 1, H_orig - 1)
            c1s = np.minimum(c0s + 1, W_orig - 1)
            cr = np.stack([r0s, r0s, r1s, r1s], axis=0)
            cc = np.stack([c0s, c1s, c0s, c1s], axis=0)
            cmag = np.abs(dz_s[cr, cc])
            best_k = np.argmax(cmag, axis=0)
            idx_s = np.arange(rfs.size)
            max_c = cmag[best_k, idx_s]
            use_c = max_c >= 0.25
            if use_c.any():
                bad_v[cr[best_k[use_c], idx_s[use_c]], cc[best_k[use_c], idx_s[use_c]]] = True
            if it >= 12 and (~use_c).any():
                r0t, c0t = r0s[~use_c], c0s[~use_c]
                sr = np.stack([np.clip(r0t + dr, 0, H_orig - 1) for dr in (-1, 0, 1, 2) for _ in range(4)], axis=0)
                sc = np.stack([np.clip(c0t + dc, 0, W_orig - 1) for _ in range(4) for dc in (-1, 0, 1, 2)], axis=0)
                smag = np.abs(dz_s[sr, sc])
                bk_t = np.argmax(smag, axis=0)
                idx_t = np.arange(r0t.size)
                bad_v[sr[bk_t, idx_t], sc[bk_t, idx_t]] = True


def _mark_4x4_vertices(bad_v: np.ndarray, hm: np.ndarray, rq: np.ndarray, cq: np.ndarray) -> None:
    """Mark the full 4x4 Hermite stencil of every hard-violating sample."""
    if not hm.any():
        return
    H_orig, W_orig = bad_v.shape
    bi, bj = np.where(hm)
    r0 = np.clip(np.floor(rq[bi, bj]).astype(np.int32), 0, H_orig - 1)
    c0 = np.clip(np.floor(cq[bi, bj]).astype(np.int32), 0, W_orig - 1)
    for dr in (-1, 0, 1, 2):
        rr = np.clip(r0 + dr, 0, H_orig - 1)
        for dc in (-1, 0, 1, 2):
            cc = np.clip(c0 + dc, 0, W_orig - 1)
            bad_v[rr, cc] = True


def _damp_stored_offsets(
    dz_stored_lvl: np.ndarray,
    *,
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    z_orig: np.ndarray,
    nx_orig: np.ndarray,
    ny_orig: np.ndarray,
    nz_orig: np.ndarray,
    ok_orig: np.ndarray,
    in_scan_v: np.ndarray,
    nx_nat: np.ndarray,
    ny_nat: np.ndarray,
    nz_nat: np.ndarray,
    b_stack: np.ndarray,
    lobe_lo: np.ndarray,
    lobe_hi: np.ndarray,
    valid: np.ndarray,
    max_off: int,
    valley_thr: float,
    level_scale: float,
    vol_max_l0: tuple[float, float, float],
    tile_cache: _TileProbCache | None = None,
    vol_shape: tuple[int, int, int] | None = None,
    ray_m: int = 8,
    max_quality_iters: int = 20,
    max_hard_iters: int = 16,
    lobe_tol_vx: float = 0.5,
    strip_max_samples: int = 524_288,
    strip_const_cache_bytes: int = 256 * 1024**2,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Damp stored-vertex offsets against reopened bicubic Hermite coordinates (matching VC3D / vc_reader).

    Checks the true non-valley same-sheet lobe `[lobe_lo, lobe_hi]`, per-sample on-sheet band
    preservation (`b_raw >= valley_thr -> b_rep >= valley_thr`), 0.5-vx 3D chord valley crossings,
    and hard CT scan bounds + tile coverage. When eval resolution is coarser than 8 sub-steps/cell,
    ALWAYS checks the full 8x/cell Hermite sub-cell grid in bounded-RAM 2D cell strips with exact
    dirty-cell tracking (no coarse 4x/2x fallback on large capped ribbons). Phase 1 uses localized
    nearest-vertex damping with single-vertex stuck-corner/tangent escalation; Phase 2 halves and
    then zeroes offending 4x4 blocks until hard scan-bounds/coverage violations reach zero.
    """
    H_orig, W_orig = x_orig.shape
    H, W = valid.shape
    z_max_l0, y_max_l0, x_max_l0 = (float(vol_max_l0[0]), float(vol_max_l0[1]), float(vol_max_l0[2]))
    dz_s = dz_stored_lvl.astype(np.float32, copy=True)
    use_3d = tile_cache is not None and bool(tile_cache) and vol_shape is not None

    rows_q1 = np.linspace(0.0, float(max(H_orig - 1, 0)), H, dtype=np.float32)
    cols_q1 = np.linspace(0.0, float(max(W_orig - 1, 0)), W, dtype=np.float32)
    rows_q = np.broadcast_to(rows_q1[:, None], (H, W))
    cols_q = np.broadcast_to(cols_q1[None, :], (H, W))
    orig_derivs = _hermite_derivs(x_orig, y_orig, z_orig, ok_orig) if (H_orig >= 2 and W_orig >= 2) else None
    if orig_derivs is not None:
        xo_bic, yo_bic, zo_bic, ok_bic = _hermite_eval_grid(orig_derivs, ok_orig, rows_q1, cols_q1)
    else:
        xo_bic = np.zeros((H, W), dtype=np.float32)
        yo_bic = np.zeros((H, W), dtype=np.float32)
        zo_bic = np.zeros((H, W), dtype=np.float32)
        ok_bic = np.zeros((H, W), dtype=bool)
    use_p = valid & ok_bic
    safe_lobe_lo = np.minimum(lobe_lo, 0.0).astype(np.float32)
    safe_lobe_hi = np.maximum(lobe_hi, 0.0).astype(np.float32)
    D_bd = b_stack.shape[0]
    yy_p, xx_p = (None, None) if use_3d else np.indices((H, W))
    if use_3d:
        b_raw_p, cov_raw_p = _sample_b_from_tile_cache(
            xo_bic, yo_bic, zo_bic, use_p, level_scale, vol_shape, tile_cache, side=tile_cache.side, ray_m=ray_m
        )
        b_raw_p = np.where(cov_raw_p, b_raw_p, b_stack[max_off]).astype(np.float32)
    else:
        b_raw_p = b_stack[max_off]
    n_checked_p = int(use_p.sum())
    n_on20_p = int((use_p & (b_raw_p >= valley_thr)).sum())

    # Full 8x/cell sub-cell verification in bounded-RAM 2D cell strips whenever native grid is coarser than 8/cell
    need_mid_r = H_orig >= 2 and H < 8 * (H_orig - 1) + 1
    need_mid_c = W_orig >= 2 and W < 8 * (W_orig - 1) + 1
    has_mid = (H_orig >= 2 and W_orig >= 2) and (need_mid_r or need_mid_c)
    sub_steps_reported = 8 if has_mid else 0
    if has_mid:
        sub_r = 8 if need_mid_r else 1
        sub_c = 8 if need_mid_c else 1
        n_cells_r = H_orig - 1
        n_cells_c = W_orig - 1
        rm_all = np.linspace(0.0, float(H_orig - 1), sub_r * n_cells_r + 1, dtype=np.float32) if need_mid_r else np.arange(H_orig, dtype=np.float32)
        cm_all = np.linspace(0.0, float(W_orig - 1), sub_c * n_cells_c + 1, dtype=np.float32) if need_mid_c else np.arange(W_orig, dtype=np.float32)
        cr_all = np.minimum(np.floor(rm_all).astype(np.int32), n_cells_r - 1)
        cc_all = np.minimum(np.floor(cm_all).astype(np.int32), n_cells_c - 1)
        r_starts = np.searchsorted(cr_all, np.arange(n_cells_r, dtype=np.int32), side="left")
        r_ends = np.searchsorted(cr_all, np.arange(n_cells_r, dtype=np.int32), side="right")
        c_starts = np.searchsorted(cc_all, np.arange(n_cells_c, dtype=np.int32), side="left")
        c_ends = np.searchsorted(cc_all, np.arange(n_cells_c, dtype=np.int32), side="right")
        s_cap = max(int(strip_max_samples), (sub_r + 1) * (sub_c + 1))
        if cm_all.size * (sub_r + 1) <= s_cap:
            step_c = n_cells_c
            step_r = max(1, min(n_cells_r, int((s_cap // max(cm_all.size, 1)) // max(sub_r, 1))))
        else:
            step_r = 1
            step_c = max(1, min(n_cells_c, int((s_cap // max(sub_r + 1, 1)) // max(sub_c, 1))))
        step_r = min(step_r, max(1, (_CV_REMAP_MAX_SIDE - 1) // sub_r))
        step_c = min(step_c, max(1, (_CV_REMAP_MAX_SIDE - 1) // sub_c))
        strips: list[tuple[int, int, int, int]] = [
            (r_s, min(r_s + step_r, n_cells_r), c_s, min(c_s + step_c, n_cells_c))
            for r_s in range(0, n_cells_r, step_r)
            for c_s in range(0, n_cells_c, step_c)
        ]
        cell_checked = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_on20 = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_lobe = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_band = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_vcross = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_oob = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_uncov = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_has_bad = np.ones((n_cells_r, n_cells_c), dtype=bool)
        cell_has_hard = np.zeros((n_cells_r, n_cells_c), dtype=bool)
        sub_prev_dz: list[np.ndarray | None] = [None]

        # The remapped per-strip inputs (validity, normals, lobe bounds) never change between damping iterations.
        # They are kept exactly as the first full-strip `cv2.remap` produced them, because `cv2.remap` rounds a
        # pixel differently depending on its position in the output row, so recomputing them on a dirty subset
        # would not be bit-identical. Strips past the byte budget recompute the full-strip remap instead.
        map_kx = float(max(W - 1, 0)) / float(max(W_orig - 1, 1))
        map_ky = float(max(H - 1, 0)) / float(max(H_orig - 1, 1))
        valid_f32 = valid.astype(np.float32)
        nx_nat_f32 = np.ascontiguousarray(nx_nat, dtype=np.float32)
        ny_nat_f32 = np.ascontiguousarray(ny_nat, dtype=np.float32)
        nz_nat_f32 = np.ascontiguousarray(nz_nat, dtype=np.float32)
        strip_consts: dict[int, tuple[np.ndarray, ...]] = {}
        strip_const_budget = [max(0, int(strip_const_cache_bytes))]
        strip_state_lock = threading.Lock()

        def _strip_maps(rm_s: np.ndarray, cm_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (
                np.repeat((cm_s * map_kx)[None, :], rm_s.size, axis=0),
                np.repeat((rm_s * map_ky)[:, None], cm_s.size, axis=1),
            )

        def _remap_lin(img: np.ndarray, mx_s: np.ndarray, my_s: np.ndarray) -> np.ndarray:
            return cv2.remap(img, mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        def _strip_const_fields(strip_idx: int, rm_s: np.ndarray, cm_s: np.ndarray) -> tuple[np.ndarray, ...]:
            with strip_state_lock:
                cached = strip_consts.get(strip_idx)
            if cached is not None:
                return cached
            mx_s, my_s = _strip_maps(rm_s, cm_s)
            val_s = _remap_lin(valid_f32, mx_s, my_s) > 0.99
            nx_s = _remap_lin(nx_nat_f32, mx_s, my_s)
            ny_s = _remap_lin(ny_nat_f32, mx_s, my_s)
            nz_s = _remap_lin(nz_nat_f32, mx_s, my_s)
            nl_s = np.maximum(np.sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s), 1e-6)
            nx_s, ny_s, nz_s = nx_s / nl_s, ny_s / nl_s, nz_s / nl_s
            slo_s = np.where(val_s, _remap_lin(safe_lobe_lo, mx_s, my_s), 0.0).astype(np.float32)
            shi_s = np.where(val_s, _remap_lin(safe_lobe_hi, mx_s, my_s), 0.0).astype(np.float32)
            fields = (val_s, nx_s, ny_s, nz_s, slo_s, shi_s)
            n_bytes = sum(int(f.nbytes) for f in fields)
            with strip_state_lock:
                if n_bytes <= strip_const_budget[0]:
                    strip_const_budget[0] -= n_bytes
                    strip_consts[strip_idx] = fields
            return fields

    # Incremental primary-grid 3D tile cache
    prev_p: list[np.ndarray | None] = [None, None, None]
    b_rep_p_cache = np.zeros((H, W), dtype=np.float32)
    cov_p_cache = np.zeros((H, W), dtype=bool)
    vcross_p_cache = np.zeros((H, W), dtype=bool)

    def _eval_all(cur_dz: np.ndarray, *, it_phase1: int | None = None, hard_only: bool = False) -> dict:
        dz_l0 = cur_dz * level_scale
        xr_o = np.where(ok_orig, np.where(in_scan_v, np.clip(x_orig + dz_l0 * nx_orig, 0.0, x_max_l0), x_orig), -1.0).astype(np.float32)
        yr_o = np.where(ok_orig, np.where(in_scan_v, np.clip(y_orig + dz_l0 * ny_orig, 0.0, y_max_l0), y_orig), -1.0).astype(np.float32)
        zr_o = np.where(ok_orig, np.where(in_scan_v, np.clip(z_orig + dz_l0 * nz_orig, 0.0, z_max_l0), z_orig), -1.0).astype(np.float32)
        rep_derivs = _hermite_derivs(xr_o, yr_o, zr_o, ok_orig) if (H_orig >= 2 and W_orig >= 2) else None
        if rep_derivs is not None:
            xp, yp, zp, _ = _hermite_eval_grid(rep_derivs, ok_orig, rows_q1, cols_q1)
        else:
            xp = np.zeros((H, W), dtype=np.float32)
            yp = np.zeros((H, W), dtype=np.float32)
            zp = np.zeros((H, W), dtype=np.float32)
        dz_eff_p = np.where(
            use_p, ((xp - xo_bic) * nx_nat + (yp - yo_bic) * ny_nat + (zp - zo_bic) * nz_nat) / level_scale, 0.0
        ).astype(np.float32)
        moved_p = use_p & (((xp - xo_bic) ** 2 + (yp - yo_bic) ** 2 + (zp - zo_bic) ** 2) > 1e-10)
        if use_3d:
            if prev_p[0] is None:
                chg_p = use_p
            else:
                chg_p = use_p & ((xp != prev_p[0]) | (yp != prev_p[1]) | (zp != prev_p[2]))
            if chg_p.any():
                bp_d, cp_d = _sample_b_from_tile_cache(
                    xp, yp, zp, chg_p, level_scale, vol_shape, tile_cache, side=tile_cache.side, ray_m=ray_m
                )
                b_rep_p_cache[chg_p] = bp_d[chg_p]
                cov_p_cache[chg_p] = cp_d[chg_p]
                vc_p = _check_chord_valley_3d(
                    xo_bic, yo_bic, zo_bic, xp, yp, zp, np.abs(dz_eff_p),
                    chg_p & (b_raw_p >= valley_thr),
                    valley_thr=valley_thr, max_off=max_off, level_scale=level_scale,
                    vol_shape=vol_shape, tile_cache=tile_cache, ray_m=ray_m,
                )
                vcross_p_cache[chg_p] = vc_p[chg_p]
            prev_p[0], prev_p[1], prev_p[2] = xp.copy(), yp.copy(), zp.copy()
            b_rep_p = np.where(cov_p_cache, b_rep_p_cache, np.where(~moved_p, b_raw_p, 0.0)).astype(np.float32)
            bad_uncov_p = moved_p & (~cov_p_cache)
            bad_vcross_p = use_p & vcross_p_cache
        else:
            kf_p = np.clip(dz_eff_p + float(max_off), 0.0, float(D_bd - 1))
            k0_p = np.floor(kf_p).astype(np.int32)
            k1_p = np.minimum(k0_p + 1, D_bd - 1)
            w1_p = (kf_p - k0_p).astype(np.float32)
            b_rep_p = (1.0 - w1_p) * b_stack[k0_p, yy_p, xx_p] + w1_p * b_stack[k1_p, yy_p, xx_p]
            bad_uncov_p = np.zeros((H, W), dtype=bool)
            bad_vcross_p = np.zeros((H, W), dtype=bool)
        bad_lobe_p = use_p & ((dz_eff_p < safe_lobe_lo - lobe_tol_vx) | (dz_eff_p > safe_lobe_hi + lobe_tol_vx))
        bad_band_p = use_p & (b_raw_p >= valley_thr) & (b_rep_p < valley_thr) & (b_rep_p < b_raw_p - 1e-4)
        bad_oob_p = use_p & (
            ((xp < 0.0) & (xp < xo_bic))
            | ((xp > x_max_l0) & (xp > xo_bic))
            | ((yp < 0.0) & (yp < yo_bic))
            | ((yp > y_max_l0) & (yp > yo_bic))
            | ((zp < 0.0) & (zp < zo_bic))
            | ((zp > z_max_l0) & (zp > zo_bic))
        )
        bad_p = bad_lobe_p | bad_band_p | bad_vcross_p | bad_oob_p | bad_uncov_p
        hard_p = bad_oob_p | bad_uncov_p
        bad_v = np.zeros((H_orig, W_orig), dtype=bool)
        if it_phase1 is not None:
            bad_strong_p = (
                bad_lobe_p | bad_vcross_p | bad_oob_p | bad_uncov_p
                | (bad_band_p & ((b_raw_p >= valley_thr + 0.05) | (b_rep_p < b_raw_p - 0.03) | (np.abs(dz_eff_p) >= 1.0)))
            )
            _mark_phase1_vertices(bad_v, bad_p, bad_strong_p, rows_q, cols_q, cur_dz, it_phase1)
        elif hard_only:
            _mark_4x4_vertices(bad_v, hard_p, rows_q, cols_q)

        if has_mid and rep_derivs is not None and orig_derivs is not None:
            is_first_sub = sub_prev_dz[0] is None
            if is_first_sub:
                dirty_cell = np.ones((n_cells_r, n_cells_c), dtype=bool)
            else:
                stencil_chg = _dilate_4x4_cells(cur_dz != sub_prev_dz[0], n_cells_r, n_cells_c)
                if it_phase1 is not None:
                    dirty_cell = stencil_chg | cell_has_bad
                elif hard_only:
                    dirty_cell = stencil_chg | cell_has_hard
                else:
                    dirty_cell = stencil_chg
            if dirty_cell.any():
                def _eval_strip(strip_idx: int, inner_parallel: bool) -> None:
                    r_s, r_e, c_s, c_e = strips[strip_idx]
                    d_sub = dirty_cell[r_s:r_e, c_s:c_e]
                    i0, i1 = int(r_starts[r_s]), int(r_ends[r_e - 1])
                    j0, j1 = int(c_starts[c_s]), int(c_ends[c_e - 1])
                    rm_s, cm_s = rm_all[i0:i1], cm_all[j0:j1]
                    lcr = cr_all[i0:i1] - r_s
                    lcc = cc_all[j0:j1] - c_s
                    n_rs, n_cs = r_e - r_s, c_e - c_s
                    const_fields = _strip_const_fields(strip_idx, rm_s, cm_s)
                    # Only samples of dirty cells are evaluated. A fully dirty strip stays a product grid; otherwise
                    # the dirty samples are gathered in row-major order into a (1, N) row, which preserves the exact
                    # query set and order the 3D tile sampler sees.
                    all_dirty = bool(d_sub.all())
                    if all_dirty:
                        pick = None
                        rows_s = np.broadcast_to(rm_s[:, None], (rm_s.size, cm_s.size))
                        cols_s = np.broadcast_to(cm_s[None, :], (rm_s.size, cm_s.size))
                        lcid = np.broadcast_to(lcr[:, None] * n_cs + lcc[None, :], rows_s.shape)
                        val_s, nx_s, ny_s, nz_s, slo_s, shi_s = const_fields
                        xo_s, yo_s, zo_s, ok_s_bic = _hermite_eval_grid(orig_derivs, ok_orig, rm_s, cm_s)
                        xm_s, ym_s, zm_s, _ = _hermite_eval_grid(rep_derivs, ok_orig, rm_s, cm_s)
                    else:
                        pick = np.nonzero(d_sub[lcr[:, None], lcc[None, :]])
                        rows_s = rm_s[pick[0]][None, :]
                        cols_s = cm_s[pick[1]][None, :]
                        lcid = (lcr[pick[0]] * n_cs + lcc[pick[1]])[None, :]
                        val_s, nx_s, ny_s, nz_s, slo_s, shi_s = (f[pick][None, :] for f in const_fields)
                        xo_s, yo_s, zo_s, ok_s_bic = _hermite_eval_from_derivs(orig_derivs, ok_orig, rows_s, cols_s)
                        xm_s, ym_s, zm_s, _ = _hermite_eval_from_derivs(rep_derivs, ok_orig, rows_s, cols_s)
                    in_scan_s = (
                        ok_s_bic
                        & (xo_s >= 0.0) & (xo_s <= x_max_l0)
                        & (yo_s >= 0.0) & (yo_s <= y_max_l0)
                        & (zo_s >= 0.0) & (zo_s <= z_max_l0)
                    )
                    use_s = in_scan_s if use_3d else (ok_s_bic & val_s)

                    dz_eff_s = np.where(
                        use_s, ((xm_s - xo_s) * nx_s + (ym_s - yo_s) * ny_s + (zm_s - zo_s) * nz_s) / level_scale, 0.0
                    ).astype(np.float32)
                    moved_s = use_s & (((xm_s - xo_s) ** 2 + (ym_s - yo_s) ** 2 + (zm_s - zo_s) ** 2) > 1e-10)

                    if use_3d:
                        b_raw_s, cov_raw_s = _sample_b_from_tile_cache(
                            xo_s, yo_s, zo_s, use_s, level_scale, vol_shape, tile_cache,
                            side=tile_cache.side, ray_m=ray_m, parallel=inner_parallel,
                        )
                        slo_s = np.where(cov_raw_s, slo_s, 0.0).astype(np.float32)
                        shi_s = np.where(cov_raw_s, shi_s, 0.0).astype(np.float32)
                        b_rep_d, cov_rep_d = _sample_b_from_tile_cache(
                            xm_s, ym_s, zm_s, use_s, level_scale, vol_shape, tile_cache,
                            side=tile_cache.side, ray_m=ray_m, parallel=inner_parallel,
                        )
                        b_rep_s = np.where(cov_rep_d, b_rep_d, np.where(~moved_s, b_raw_s, 0.0)).astype(np.float32)
                        bad_uncov_s = moved_s & (~cov_rep_d)
                        bad_vcross_s = _check_chord_valley_3d(
                            xo_s, yo_s, zo_s, xm_s, ym_s, zm_s, np.abs(dz_eff_s),
                            use_s & (b_raw_s >= valley_thr),
                            valley_thr=valley_thr, max_off=max_off, level_scale=level_scale,
                            vol_shape=vol_shape, tile_cache=tile_cache, ray_m=ray_m, parallel=inner_parallel,
                        )
                    else:
                        mx_s, my_s = _strip_maps(rm_s, cm_s)
                        bs_s = np.stack([_remap_lin(b_stack[k].astype(np.float32), mx_s, my_s) for k in range(D_bd)], axis=0)
                        if pick is not None:
                            bs_s = bs_s[:, pick[0], pick[1]][:, None, :]
                        b_raw_s = bs_s[max_off]
                        yy_s, xx_s = np.indices(rows_s.shape)
                        kf_s = np.clip(dz_eff_s + float(max_off), 0.0, float(D_bd - 1))
                        k0_s = np.floor(kf_s).astype(np.int32)
                        k1_s = np.minimum(k0_s + 1, D_bd - 1)
                        w1_s = (kf_s - k0_s).astype(np.float32)
                        b_rep_s = (1.0 - w1_s) * bs_s[k0_s, yy_s, xx_s] + w1_s * bs_s[k1_s, yy_s, xx_s]
                        bad_uncov_s = np.zeros(rows_s.shape, dtype=bool)
                        bad_vcross_s = np.zeros(rows_s.shape, dtype=bool)

                    bad_lobe_s = use_s & ((dz_eff_s < slo_s - lobe_tol_vx) | (dz_eff_s > shi_s + lobe_tol_vx))
                    bad_band_s = use_s & (b_raw_s >= valley_thr) & (b_rep_s < valley_thr) & (b_rep_s < b_raw_s - 1e-4)
                    bad_oob_s = use_s & (
                        ((xm_s < 0.0) & (xm_s < xo_s))
                        | ((xm_s > x_max_l0) & (xm_s > xo_s))
                        | ((ym_s < 0.0) & (ym_s < yo_s))
                        | ((ym_s > y_max_l0) & (ym_s > yo_s))
                        | ((zm_s < 0.0) & (zm_s < zo_s))
                        | ((zm_s > z_max_l0) & (zm_s > zo_s))
                    )
                    bad_s = bad_lobe_s | bad_band_s | bad_vcross_s | bad_oob_s | bad_uncov_s
                    hard_s = bad_oob_s | bad_uncov_s

                    n_c_strip = n_rs * n_cs
                    if is_first_sub:
                        cell_checked[r_s:r_e, c_s:c_e] = np.bincount(lcid[use_s], minlength=n_c_strip).reshape(n_rs, n_cs)
                        cell_on20[r_s:r_e, c_s:c_e] = np.bincount(lcid[use_s & (b_raw_s >= valley_thr)], minlength=n_c_strip).reshape(n_rs, n_cs)
                    for target_arr, flag_arr in (
                        (cell_lobe, bad_lobe_s),
                        (cell_band, bad_band_s),
                        (cell_vcross, bad_vcross_s),
                        (cell_oob, bad_oob_s),
                        (cell_uncov, bad_uncov_s),
                    ):
                        cnt = np.bincount(lcid[flag_arr], minlength=n_c_strip).reshape(n_rs, n_cs)
                        target_arr[r_s:r_e, c_s:c_e][d_sub] = cnt[d_sub]
                    sub_sl = (slice(r_s, r_e), slice(c_s, c_e))
                    cell_has_bad[sub_sl][d_sub] = (
                        (cell_lobe[sub_sl] + cell_band[sub_sl] + cell_vcross[sub_sl] + cell_oob[sub_sl] + cell_uncov[sub_sl]) > 0
                    )[d_sub]
                    cell_has_hard[sub_sl][d_sub] = ((cell_oob[sub_sl] + cell_uncov[sub_sl]) > 0)[d_sub]

                    if it_phase1 is not None:
                        bad_strong_s = (
                            bad_lobe_s | bad_vcross_s | bad_oob_s | bad_uncov_s
                            | (bad_band_s & ((b_raw_s >= valley_thr + 0.05) | (b_rep_s < b_raw_s - 0.03) | (np.abs(dz_eff_s) >= 1.0)))
                        )
                        with strip_state_lock:
                            _mark_phase1_vertices(bad_v, bad_s, bad_strong_s, rows_s, cols_s, cur_dz, it_phase1)
                    elif hard_only:
                        with strip_state_lock:
                            _mark_4x4_vertices(bad_v, hard_s, rows_s, cols_s)

                # Strips write disjoint cell slices and only ever set `bad_v` entries, so they are independent and
                # their result does not depend on scheduling. Spilled (memmap) tiles stay on the sequential path
                # because the open-memmap LRU may close a tile another strip is still reading.
                dirty_strips = [i for i, (r_s, r_e, c_s, c_e) in enumerate(strips) if dirty_cell[r_s:r_e, c_s:c_e].any()]
                strip_pool = (
                    _damping_pool("damp_strip", _STRIP_WORKERS)
                    if (
                        len(dirty_strips) > 1
                        and int(dirty_cell.sum()) * sub_r * sub_c >= _STRIP_PARALLEL_MIN_SAMPLES
                        and not (use_3d and tile_cache.spilled_tiles > 0)
                    )
                    else None
                )
                if strip_pool is not None:
                    _run_all(strip_pool, lambda i: _eval_strip(i, False), dirty_strips)
                else:
                    for i in dirty_strips:
                        _eval_strip(i, True)
            sub_prev_dz[0] = cur_dz.copy()

        res_lobe_p = int(bad_lobe_p.sum())
        res_band_p = int(bad_band_p.sum())
        res_vcross_p = int(bad_vcross_p.sum())
        res_oob_p = int(bad_oob_p.sum())
        res_uncov_p = int(bad_uncov_p.sum())
        if has_mid and rep_derivs is not None and orig_derivs is not None:
            res_lobe_m = int(cell_lobe.sum())
            res_band_m = int(cell_band.sum())
            res_vcross_m = int(cell_vcross.sum())
            res_oob_m = int(cell_oob.sum())
            res_uncov_m = int(cell_uncov.sum())
            n_checked_m = int(cell_checked.sum())
            n_on20_m = int(cell_on20.sum())
        else:
            res_lobe_m = res_band_m = res_vcross_m = res_oob_m = res_uncov_m = n_checked_m = n_on20_m = 0

        return {
            "dz_eff_p": dz_eff_p,
            "bad_v": bad_v,
            "any_bad": (res_lobe_p + res_band_p + res_vcross_p + res_oob_p + res_uncov_p + res_lobe_m + res_band_m + res_vcross_m + res_oob_m + res_uncov_m) > 0,
            "any_hard": (res_oob_p + res_uncov_p + res_oob_m + res_uncov_m) > 0,
            "res_lobe": res_lobe_p + res_lobe_m,
            "res_band": res_band_p + res_band_m,
            "res_vcross": res_vcross_p + res_vcross_m,
            "res_oob": res_oob_p + res_oob_m,
            "res_uncov": res_uncov_p + res_uncov_m,
            "n_checked_m": n_checked_m,
            "n_on20_total": max(n_on20_p + n_on20_m, 1),
        }

    # Phase 1: Quality + true non-valley lobe + 3D chord valley damping (no 16-vertex cascade, no fill(0.0))
    q_iters = 0
    for it in range(int(max_quality_iters)):
        ev = _eval_all(dz_s, it_phase1=it)
        if not ev["any_bad"] or not np.any(dz_s != 0.0):
            break
        q_iters = it + 1
        scale = 0.65 if it < 14 else 0.5
        dz_s = np.where(ev["bad_v"], dz_s * scale, dz_s).astype(np.float32)

    # Phase 2: Dedicated hard-only scan-bounds & uncovered-site pass over full 4x4 Hermite stencil.
    # Halves for the first min(8, max_hard_iters) steps, then zeroes offending 4x4 blocks until clean
    # (every zeroing pass clears at least one non-zero vertex, guaranteeing termination with 0 hard violations).
    h_iters = 0
    n_halve = min(8, max(0, int(max_hard_iters)))
    max_total_hard = n_halve + int(H_orig * W_orig) + 1
    while h_iters < max_total_hard:
        ev = _eval_all(dz_s, hard_only=True)
        if not ev["any_hard"] or not np.any(dz_s != 0.0):
            break
        h_iters += 1
        bad_v = ev["bad_v"]
        if h_iters <= n_halve:
            dz_s = np.where(bad_v, dz_s * 0.5, dz_s).astype(np.float32)
        else:
            if not np.any(bad_v & (dz_s != 0.0)):
                break
            dz_s = np.where(bad_v, 0.0, dz_s).astype(np.float32)

    # Mandatory final verification AFTER both phases so reported residuals strictly match exported dz_s
    final_ev = _eval_all(dz_s)
    res_lobe = final_ev["res_lobe"]
    res_band = final_ev["res_band"]
    res_vcross = final_ev["res_vcross"]
    res_oob = final_ev["res_oob"]
    res_uncov = final_ev["res_uncov"]
    n_checked_m = final_ev["n_checked_m"]
    n_on20_total = final_ev["n_on20_total"]
    checked_on20_pct = round(float(res_band) / float(n_on20_total) * 100.0, 3)
    checked_vcross_pct = round(float(res_vcross) / float(n_on20_total) * 100.0, 3)
    hard_bounds_clean = (res_oob == 0 and res_uncov == 0)
    stats = {
        "quality_iters": q_iters,
        "hard_oob_iters": h_iters,
        "hard_bounds_clean": hard_bounds_clean,
        "within_checked_limits": (hard_bounds_clean and checked_on20_pct <= 0.5 and checked_vcross_pct <= 0.05),
        "subcell_checked": bool(has_mid),
        "subcell_steps_per_cell": sub_steps_reported,
        "direct_3d_checked": bool(use_3d),
        "primary_checked_samples": n_checked_p,
        "subcell_checked_samples": n_checked_m,
        "checked_samples": n_checked_p + n_checked_m,
        "residual_lobe_violations": res_lobe,
        "residual_band_violations": res_band,
        "residual_vcross_violations": res_vcross,
        "residual_oob_violations": res_oob,
        "residual_uncovered_violations": res_uncov,
        "checked_sample_on20_drop_pct": checked_on20_pct,
        "checked_sample_vcross_pct": checked_vcross_pct,
    }
    return dz_s, final_ev["dz_eff_p"], stats


def _try_linux_atomic_exchange(stage_dir: Path, dst_tdir: Path) -> bool:
    """Atomically swap two existing directories on Linux via renameat2(RENAME_EXCHANGE) in one syscall."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renameat2", None)
        if fn is None:
            return False
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        return fn(-100, os.fsencode(stage_dir), -100, os.fsencode(dst_tdir), 2) == 0
    except OSError:
        return False


def _publish_staged_directory(stage_dir: Path, dst_tdir: Path) -> None:
    """Atomically publish `stage_dir` to `dst_tdir`, preserving any existing export even on interrupt."""
    if not dst_tdir.exists():
        os.replace(stage_dir, dst_tdir)
        return
    if _try_linux_atomic_exchange(stage_dir, dst_tdir):
        return
    backup_parent = Path(tempfile.mkdtemp(prefix=f".{dst_tdir.name}_bak_", dir=str(dst_tdir.parent)))
    backup_dir = backup_parent / "prev"
    try:
        try:
            os.replace(dst_tdir, backup_dir)
            os.replace(stage_dir, dst_tdir)
        except BaseException:
            if backup_dir.exists() and not dst_tdir.exists():
                os.replace(backup_dir, dst_tdir)
            raise
    finally:
        if backup_parent.exists() and dst_tdir.exists():
            shutil.rmtree(backup_parent, ignore_errors=True)


def _assert_export_destination_safe(src_tdir: Path, dst_tdir: Path) -> None:
    """Publishing replaces `dst_tdir` wholesale, so an input (or a symlink to it) at or below it would be deleted."""
    as_given = (Path(os.path.abspath(src_tdir)), Path(os.path.abspath(dst_tdir)))
    resolved = (Path(src_tdir).resolve(), Path(dst_tdir).resolve())
    for src_p, dst_p in (as_given, resolved):
        if src_p == dst_p:
            raise ValueError("Refusing in-place overwrite: dst_tdir must be distinct from src_tdir.")
        if dst_p in src_p.parents:
            raise ValueError(
                f"Refusing export: input mesh {src_p} lies inside the export destination {dst_p}, which is replaced on publish."
            )


def export_repaired_tifxyz(
    src_tdir: Path,
    dst_tdir: Path,
    dz_grid: np.ndarray,
    report: dict,
    *,
    uv_step: int = 1,
    vol_bounds_l0: tuple[float, float, float] | None = None,
) -> None:
    """Apply smooth normal offset `dz_grid` and atomically write a brand-new VC3D-compatible tifxyz (non-destructive).

    Preserves `mask.tif` exclusions, uses exact endpoint-aligned (`align_corners=True`) inverse sampling
    matching `upsample_tifxyz_to_native` and `x[::uv_step, ::uv_step]`, and stages writes in a temporary
    sibling directory before swapping so a failed write never strips a previous output's mask.
    """
    src_tdir = Path(src_tdir)
    dst_tdir = Path(dst_tdir)
    _assert_export_destination_safe(src_tdir, dst_tdir)
    step = int(uv_step)
    if step < 1:
        raise ValueError(f"uv_step must be >= 1, got {uv_step}")
    x = tifffile.imread(src_tdir / "x.tif").astype(np.float32)
    y = tifffile.imread(src_tdir / "y.tif").astype(np.float32)
    z = tifffile.imread(src_tdir / "z.tif").astype(np.float32)
    geom_valid = valid_tifxyz_mask(x, y, z)
    ok = geom_valid.copy()
    stored_mask = _read_optional_tifxyz_mask(src_tdir, x.shape)
    if stored_mask is not None:
        ok = ok & stored_mask
    hidden_valid = geom_valid & (~ok)

    has_normals = (src_tdir / "nx.tif").exists() and (src_tdir / "ny.tif").exists() and (src_tdir / "nz.tif").exists()
    if has_normals:
        nx = tifffile.imread(src_tdir / "nx.tif").astype(np.float32)
        ny = tifffile.imread(src_tdir / "ny.tif").astype(np.float32)
        nz = tifffile.imread(src_tdir / "nz.tif").astype(np.float32)
        n_fin = ok & np.isfinite(nx) & np.isfinite(ny) & np.isfinite(nz)
        nL = np.sqrt(np.where(n_fin, nx**2 + ny**2 + nz**2, 0.0))
        good_n = n_fin & (nL > 1e-6)
        if not good_n.all():
            fx, fy, fz = compute_masked_normals(x, y, z, ok)
            if good_n.any():
                nx_u = nx[good_n] / np.maximum(nL[good_n], 1e-6)
                ny_u = ny[good_n] / np.maximum(nL[good_n], 1e-6)
                nz_u = nz[good_n] / np.maximum(nL[good_n], 1e-6)
                if float(np.median(nx_u * fx[good_n] + ny_u * fy[good_n] + nz_u * fz[good_n])) < 0.0:
                    fx, fy, fz = -fx, -fy, -fz
            nx = np.where(good_n, nx / np.maximum(nL, 1e-6), fx)
            ny = np.where(good_n, ny / np.maximum(nL, 1e-6), fy)
            nz = np.where(good_n, nz / np.maximum(nL, 1e-6), fz)
        else:
            nx, ny, nz = nx / nL, ny / nL, nz / nL
        nx, ny, nz = np.where(ok, nx, 0.0), np.where(ok, ny, 0.0), np.where(ok, nz, 0.0)
    else:
        nx, ny, nz = compute_masked_normals(x, y, z, ok)

    H_orig, W_orig = x.shape
    dz_g = _sample_native_to_stored(dz_grid, H_orig, W_orig, step)
    if vol_bounds_l0 is not None:
        z_max_l0, y_max_l0, x_max_l0 = (float(vol_bounds_l0[0]), float(vol_bounds_l0[1]), float(vol_bounds_l0[2]))
        max_step = float(np.max(np.abs(dz_g))) + 1.0 if dz_g.size else 1.0
        s_lo, s_hi, in_scan = _ray_aabb_dz_bounds(x, y, z, nx, ny, nz, x_max_l0, y_max_l0, z_max_l0, max_step)
        dz_g = np.where(ok & in_scan, np.clip(dz_g, s_lo, s_hi), 0.0).astype(np.float32)
        x_disp = np.clip(x + dz_g * nx, 0.0, x_max_l0)
        y_disp = np.clip(y + dz_g * ny, 0.0, y_max_l0)
        z_disp = np.clip(z + dz_g * nz, 0.0, z_max_l0)
        x_act = np.where(in_scan, x_disp, x)
        y_act = np.where(in_scan, y_disp, y)
        z_act = np.where(in_scan, z_disp, z)
    else:
        x_act = np.maximum(x + dz_g * nx, 0.0)
        y_act = np.maximum(y + dz_g * ny, 0.0)
        z_act = np.maximum(z + dz_g * nz, 0.0)

    # Preserve raw XYZ hidden by mask.tif (so VC3D can recover them later); invalid holes stay -1.0
    x_new = np.where(ok, x_act, np.where(hidden_valid, x, -1.0)).astype(np.float32)
    y_new = np.where(ok, y_act, np.where(hidden_valid, y, -1.0)).astype(np.float32)
    z_new = np.where(ok, z_act, np.where(hidden_valid, z, -1.0)).astype(np.float32)

    dst_tdir.parent.mkdir(parents=True, exist_ok=True)
    stage_parent = Path(tempfile.mkdtemp(prefix=f".{dst_tdir.name}_stage_", dir=str(dst_tdir.parent)))
    tmp_dir = stage_parent / "tifxyz"
    tmp_dir.mkdir()
    try:
        tifffile.imwrite(tmp_dir / "x.tif", x_new, compression="zlib")
        tifffile.imwrite(tmp_dir / "y.tif", y_new, compression="zlib")
        tifffile.imwrite(tmp_dir / "z.tif", z_new, compression="zlib")
        tifffile.imwrite(tmp_dir / "mask.tif", np.where(ok, 255, 0).astype(np.uint8), compression="zlib")
        if has_normals:
            nx_new, ny_new, nz_new = compute_masked_normals(x_new, y_new, z_new, ok)
            if ok.any():
                dot_med = float(np.median(nx_new[ok] * nx[ok] + ny_new[ok] * ny[ok] + nz_new[ok] * nz[ok]))
                if dot_med < 0.0:
                    nx_new, ny_new, nz_new = -nx_new, -ny_new, -nz_new
            tifffile.imwrite(tmp_dir / "nx.tif", nx_new.astype(np.float32), compression="zlib")
            tifffile.imwrite(tmp_dir / "ny.tif", ny_new.astype(np.float32), compression="zlib")
            tifffile.imwrite(tmp_dir / "nz.tif", nz_new.astype(np.float32), compression="zlib")
        meta_p = src_tdir / "meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        src_uuid = meta.get("uuid")
        meta["uuid"] = str(uuid.uuid4())
        meta.pop("area", None)
        if "bbox" in meta:
            if ok.any():
                meta["bbox"] = [
                    [float(x_new[ok].min()), float(y_new[ok].min()), float(z_new[ok].min())],
                    [float(x_new[ok].max()), float(y_new[ok].max()), float(z_new[ok].max())],
                ]
            else:
                meta["bbox"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        rep_meta = dict(report)
        if src_uuid:
            rep_meta["source_uuid"] = src_uuid
        meta["auto_surface_enhancer"] = rep_meta
        (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        _publish_staged_directory(tmp_dir, dst_tdir)
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent, ignore_errors=True)


def collect_sparse_tiles(
    zv: np.ndarray,
    yv: np.ndarray,
    xv: np.ndarray,
    vol_shape: tuple[int, int, int],
    *,
    side: int = 128,
    stride_tile: int = 96,
    ray_margin: int = 16,
) -> list[tuple[int, int, int]]:
    """Collect unique 128^3 tile origins covering EVERY vertex AND its +-ray_margin normal corridor.

    Includes both `v // stride_tile` and `(v - ray_margin) // stride_tile` along each axis so no
    vertex near a tile seam (v % stride_tile < ray_margin) gets dropped or clips its normal ray!
    """
    Z_vol, Y_vol, X_vol = vol_shape
    max_z = max(0, Z_vol - side)
    max_y = max(0, Y_vol - side)
    max_x = max(0, X_vol - side)

    zi = zv.astype(np.int32)
    yi = yv.astype(np.int32)
    xi = xv.astype(np.int32)

    tz_a = np.clip((zi // stride_tile) * stride_tile, 0, max_z)
    ty_a = np.clip((yi // stride_tile) * stride_tile, 0, max_y)
    tx_a = np.clip((xi // stride_tile) * stride_tile, 0, max_x)

    tz_b = np.clip(((zi - ray_margin) // stride_tile) * stride_tile, 0, max_z)
    ty_b = np.clip(((yi - ray_margin) // stride_tile) * stride_tile, 0, max_y)
    tx_b = np.clip(((xi - ray_margin) // stride_tile) * stride_tile, 0, max_x)

    # Deduplicate all 8 corner combinations cleanly in vectorized int64
    tiles_set: set[tuple[int, int, int]] = set()
    for tz in (tz_a, tz_b):
        for ty in (ty_a, ty_b):
            for tx in (tx_a, tx_b):
                packed = (tz.astype(np.int64) << 40) | (ty.astype(np.int64) << 20) | tx.astype(np.int64)
                for u in np.unique(packed).tolist():
                    tiles_set.add((int(u >> 40), int((u >> 20) & 0xFFFFF), int(u & 0xFFFFF)))
    return sorted(tiles_set)


def _warn_if_native_grid_floored(
    stored_shape: tuple[int, int],
    native_shape: tuple[int, int],
    *,
    uv_step_floored: bool,
    uv_step: int,
    max_native_side: int,
) -> None:
    """The native grid never drops below the stored grid, so `--uv-step` / `--max-native-side` cannot shrink a dense mesh."""
    (h_s, w_s), (h_n, w_n) = stored_shape, native_shape
    ignored = []
    if max_native_side > 0 and max(h_n, w_n) > max_native_side:
        ignored.append(f"--max-native-side {max_native_side}")
    if uv_step_floored:
        ignored.append(f"--uv-step {uv_step}")
    if not ignored:
        return
    print(
        f"[AutoEnhancer] WARNING: {' and '.join(ignored)} cannot reduce the evaluation grid below the stored "
        f"{h_s}x{w_s} mesh; evaluating at {h_n}x{w_n} native px (expect roughly {h_n * w_n * 1024 / 2**30:.1f} GiB RAM "
        f"or more). Subsample or split the stored mesh to lower memory use.",
        file=sys.stderr,
        flush=True,
    )


def _assign_pixels_to_tiles(
    tiles: list[tuple[int, int, int]],
    z_lvl64: np.ndarray,
    y_lvl64: np.ndarray,
    x_lvl64: np.ndarray,
    in_vol: np.ndarray,
    vol_shape: tuple[int, int, int],
    *,
    side: int,
    ray_m: int,
) -> list[tuple[int, int, int, np.ndarray, np.ndarray]]:
    """Row-major native pixels owned by each tile's interior (tile minus `ray_m`, kept up to volume faces).

    Pixels are bucketed once on a `side`-sized cell grid, so each tile tests only the pixels of the cells
    its cube overlaps instead of the whole native image.
    """
    Z_vol, Y_vol, X_vol = vol_shape
    z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)
    W = in_vol.shape[1]
    pix = np.flatnonzero(in_vol)
    zp, yp, xp = z_lvl64.ravel()[pix], y_lvl64.ravel()[pix], x_lvl64.ravel()[pix]
    n_cy, n_cx = Y_vol // side + 1, X_vol // side + 1
    cell = ((zp.astype(np.int64) // side) * n_cy + yp.astype(np.int64) // side) * n_cx + xp.astype(np.int64) // side
    order = np.argsort(cell, kind="stable")
    cell = cell[order]
    pix = pix[order]
    zp = zp[order]
    yp = yp[order]
    xp = xp[order]
    del order

    active_tiles: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for z0, y0, x0 in tiles:
        z1, y1, x1 = z0 + side, y0 + side, x0 + side
        cx_lo, cx_hi = x0 // side, min((x1 - 1) // side, n_cx - 1)
        spans = [
            np.searchsorted(cell, [(cz * n_cy + cy) * n_cx + cx_lo, (cz * n_cy + cy) * n_cx + cx_hi + 1])
            for cz in range(z0 // side, (z1 - 1) // side + 1)
            for cy in range(y0 // side, (y1 - 1) // side + 1)
        ]
        cand = np.concatenate([np.arange(lo, hi) for lo, hi in spans])
        if cand.size == 0:
            continue
        zc, yc, xc = zp[cand], yp[cand], xp[cand]
        mz_lo = 0 if z0 == 0 else ray_m
        my_lo = 0 if y0 == 0 else ray_m
        mx_lo = 0 if x0 == 0 else ray_m
        z_hi_ok = (zc <= z_max_lvl) if z1 >= Z_vol else (zc < float(z1 - ray_m))
        y_hi_ok = (yc <= y_max_lvl) if y1 >= Y_vol else (yc < float(y1 - ray_m))
        x_hi_ok = (xc <= x_max_lvl) if x1 >= X_vol else (xc < float(x1 - ray_m))
        in_tile = (
            (zc >= float(z0 + mz_lo)) & z_hi_ok
            & (yc >= float(y0 + my_lo)) & y_hi_ok
            & (xc >= float(x0 + mx_lo)) & x_hi_ok
        )
        if not in_tile.any():
            continue
        vi, ui = np.divmod(np.sort(pix[cand[in_tile]]), W)
        active_tiles.append((z0, y0, x0, vi, ui))
    return active_tiles


def sparse_surface_atlas_eval(
    tdir: Path,
    zarr_url: str,
    *,
    atlas_dir: Path,
    ckpt_path: str = "",
    zarr_level: str = "0",
    cache_dir: Path | None = None,
    max_off: int = 8,
    ct_extra_pad: int = 8,
    stride_tile: int = 96,
    uv_step: int = 1,
    target_vx_per_px: float = 1.0,
    max_native_side: int = 4096,
    device: str | None = "cuda",
    tile_cache: _TileProbCache | None = None,
) -> dict:
    """Run sparse surface-intersecting 128^3 AtlasMiniH / AtlasMiniHPlus inference ONLY on touched tiles.

    Upsamples coarse tifxyz grids to native 1.0 vx/px (capped at max_native_side) and samples:
      - `b_stack`: (2*max_off+1, H, W) band probabilities around the surface
      - `ct_stack_full`: (2*(max_off+ct_extra_pad)+1, H, W) uint8 CT stack so repaired 17-slice
        stacks centered at dz_final in [-max_off..+max_off] have ZERO edge clamping!
      - `ct_stack`: center (2*max_off+1, H, W) slice view matching `b_stack`.
    """
    lvl_int = int(zarr_level)
    if lvl_int < 0:
        raise ValueError(f"zarr_level must be >= 0, got {zarr_level!r}")
    level_scale = float(2 ** lvl_int)
    atlas_mod = _load_atlas_module(atlas_dir)

    x_orig = tifffile.imread(tdir / "x.tif").astype(np.float32)
    y_orig = tifffile.imread(tdir / "y.tif").astype(np.float32)
    z_orig = tifffile.imread(tdir / "z.tif").astype(np.float32)
    ok_orig = valid_tifxyz_mask(x_orig, y_orig, z_orig)
    stored_mask = _read_optional_tifxyz_mask(tdir, x_orig.shape)
    if stored_mask is not None:
        ok_orig = ok_orig & stored_mask

    if (tdir / "nx.tif").exists() and (tdir / "ny.tif").exists() and (tdir / "nz.tif").exists():
        nx_orig = tifffile.imread(tdir / "nx.tif").astype(np.float32)
        ny_orig = tifffile.imread(tdir / "ny.tif").astype(np.float32)
        nz_orig = tifffile.imread(tdir / "nz.tif").astype(np.float32)
        n_fin = ok_orig & np.isfinite(nx_orig) & np.isfinite(ny_orig) & np.isfinite(nz_orig)
        nLo = np.sqrt(np.where(n_fin, nx_orig**2 + ny_orig**2 + nz_orig**2, 0.0))
        good_no = n_fin & (nLo > 1e-6)
        if not good_no.all():
            fx, fy, fz = compute_masked_normals(x_orig, y_orig, z_orig, ok_orig)
            if good_no.any():
                nx_u = nx_orig[good_no] / np.maximum(nLo[good_no], 1e-6)
                ny_u = ny_orig[good_no] / np.maximum(nLo[good_no], 1e-6)
                nz_u = nz_orig[good_no] / np.maximum(nLo[good_no], 1e-6)
                if float(np.median(nx_u * fx[good_no] + ny_u * fy[good_no] + nz_u * fz[good_no])) < 0.0:
                    fx, fy, fz = -fx, -fy, -fz
            nx_orig = np.where(good_no, nx_orig / np.maximum(nLo, 1e-6), fx)
            ny_orig = np.where(good_no, ny_orig / np.maximum(nLo, 1e-6), fy)
            nz_orig = np.where(good_no, nz_orig / np.maximum(nLo, 1e-6), fz)
        else:
            nx_orig, ny_orig, nz_orig = nx_orig / nLo, ny_orig / nLo, nz_orig / nLo
        nx_orig, ny_orig, nz_orig = (
            np.where(ok_orig, nx_orig, 0.0),
            np.where(ok_orig, ny_orig, 0.0),
            np.where(ok_orig, nz_orig, 0.0),
        )
    else:
        nx_orig, ny_orig, nz_orig = compute_masked_normals(x_orig, y_orig, z_orig, ok_orig)

    # Upsample full stored extent [0, H_orig-1] x [0, W_orig-1] using bicubic Hermite (matching VC3D / vc_reader)
    x, y, z, nx, ny, nz, ok, eff_vx_per_px = upsample_tifxyz_to_native(
        x_orig, y_orig, z_orig, nx_orig, ny_orig, nz_orig, ok_orig,
        target_vx_per_px=max(target_vx_per_px, level_scale) * float(max(1, int(uv_step))),
        max_native_side=max_native_side,
        uv_step=int(uv_step),
    )
    H, W = x.shape
    if x_orig.shape[0] >= 2 and x_orig.shape[1] >= 2:
        rows_b, cols_b = np.meshgrid(
            np.linspace(0.0, float(x_orig.shape[0] - 1), H, dtype=np.float32),
            np.linspace(0.0, float(x_orig.shape[1] - 1), W, dtype=np.float32),
            indexing="ij",
        )
        xb, yb, zb, ok_b = _bicubic_hermite_sample_surface(x_orig, y_orig, z_orig, ok_orig, rows_b, cols_b)
        ok = ok & ok_b
        x = np.where(ok, xb, -1.0).astype(np.float32)
        y = np.where(ok, yb, -1.0).astype(np.float32)
        z = np.where(ok, zb, -1.0).astype(np.float32)

    device = "auto" if device is None else str(device).strip().lower()
    if device == "auto":
        device = "cuda"
    if device != "cpu" and device.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device)
    elif device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model, is_plus, has_aff = _load_atlas_checkpoint(atlas_mod, ckpt_path, dev)

    reader = FastScrollZarr(zarr_url, level=zarr_level, cache_root=cache_dir)
    Z_vol, Y_vol, X_vol = reader.shape
    z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)

    x_lvl64 = np.where(ok, x.astype(np.float64) / level_scale, -1.0)
    y_lvl64 = np.where(ok, y.astype(np.float64) / level_scale, -1.0)
    z_lvl64 = np.where(ok, z.astype(np.float64) / level_scale, -1.0)
    x_lvl = x_lvl64.astype(np.float32)
    y_lvl = y_lvl64.astype(np.float32)
    z_lvl = z_lvl64.astype(np.float32)
    in_vol = (
        ok
        & (x_lvl64 >= 0.0) & (x_lvl64 <= x_max_lvl)
        & (y_lvl64 >= 0.0) & (y_lvl64 <= y_max_lvl)
        & (z_lvl64 >= 0.0) & (z_lvl64 <= z_max_lvl)
    )

    side = 128
    ct_max_off = max_off + max(0, int(ct_extra_pad))
    eff_stride = min(int(stride_tile), max(16, side - 2 * ct_max_off))
    ray_m = max(4, min(ct_max_off, (side - eff_stride) // 2))
    tiles = collect_sparse_tiles(
        z_lvl[in_vol], y_lvl[in_vol], x_lvl[in_vol], reader.shape, side=side, stride_tile=eff_stride, ray_margin=ray_m
    )
    print(
        f"[AutoEnhancer] Stored {x_orig.shape[0]}x{x_orig.shape[1]} -> Native {H}x{W} ({eff_vx_per_px:.2f} vx/px) "
        f"touches {len(tiles)} sparse 128^3 tiles (is_plus={is_plus}, has_aff={has_aff})",
        flush=True,
    )

    D_b = 2 * max_off + 1
    D_ct = 2 * ct_max_off + 1
    ct_sum = np.zeros((D_ct, H, W), dtype=np.float32)
    b_sum = np.zeros((D_b, H, W), dtype=np.float32)
    aff_sum = np.zeros((H, W), dtype=np.float32)
    w_sum = np.zeros((H, W), dtype=np.float32)

    t0 = time.time()
    active_tiles = _assign_pixels_to_tiles(
        tiles, z_lvl64, y_lvl64, x_lvl64, in_vol, (Z_vol, Y_vol, X_vol), side=side, ray_m=ray_m
    )

    eff_bs = 4 if dev.type == "cuda" else 1
    for bi in range(0, len(active_tiles), eff_bs):
        batch = active_tiles[bi : bi + eff_bs]
        subs = [_to_uint8_ct(reader.read(z0, z0 + side, y0, y0 + side, x0, x0 + side)) for z0, y0, x0, _, _ in batch]
        t_in = ensure_uint8_ct_scale(torch.from_numpy(np.stack(subs, axis=0)).to(dev))
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
            if is_plus:
                b_log, _, aff_log, _ = model(t_in)
            else:
                b_log, _ = model(t_in)
                aff_log = None
        b_probs = torch.sigmoid(b_log)[:, 0].float().cpu().numpy()
        aff_maps = torch.sigmoid(aff_log)[:, :6].mean(dim=1).float().cpu().numpy() if aff_log is not None else None

        for idx_b, (z0, y0, x0, vi, ui) in enumerate(batch):
            sub = subs[idx_b]
            b_prob = b_probs[idx_b]
            if tile_cache is not None:
                tile_cache.add(z0, y0, x0, b_prob)
            aff_map = aff_maps[idx_b] if aff_maps is not None else None
            cz = 1.0 - np.abs((z_lvl[vi, ui] - z0) / (side / 2.0) - 1.0)
            cy = 1.0 - np.abs((y_lvl[vi, ui] - y0) / (side / 2.0) - 1.0)
            cx = 1.0 - np.abs((x_lvl[vi, ui] - x0) / (side / 2.0) - 1.0)
            wt = np.clip(cz * cy * cx, 0.05, 1.0).astype(np.float32)

            sub_f = sub.astype(np.float32)
            for k, off in enumerate(range(-ct_max_off, ct_max_off + 1)):
                rz = z_lvl[vi, ui] + off * nz[vi, ui]
                ry = y_lvl[vi, ui] + off * ny[vi, ui]
                rx = x_lvl[vi, ui] + off * nx[vi, ui]
                in_r = (rz >= 0.0) & (rz <= z_max_lvl) & (ry >= 0.0) & (ry <= y_max_lvl) & (rx >= 0.0) & (rx <= x_max_lvl)
                sz = np.clip(rz - z0, 0, side - 1)
                sy = np.clip(ry - y0, 0, side - 1)
                sx = np.clip(rx - x0, 0, side - 1)
                ct_v = np.where(in_r, map_coordinates(sub_f, [sz, sy, sx], order=1, mode="nearest"), 0.0)
                ct_sum[k, vi, ui] += ct_v * wt
            for k, off in enumerate(range(-max_off, max_off + 1)):
                rz = z_lvl[vi, ui] + off * nz[vi, ui]
                ry = y_lvl[vi, ui] + off * ny[vi, ui]
                rx = x_lvl[vi, ui] + off * nx[vi, ui]
                in_r = (rz >= 0.0) & (rz <= z_max_lvl) & (ry >= 0.0) & (ry <= y_max_lvl) & (rx >= 0.0) & (rx <= x_max_lvl)
                sz = np.clip(rz - z0, 0, side - 1)
                sy = np.clip(ry - y0, 0, side - 1)
                sx = np.clip(rx - x0, 0, side - 1)
                b_v = np.where(in_r, map_coordinates(b_prob, [sz, sy, sx], order=1, mode="nearest"), 0.0)
                b_sum[k, vi, ui] += b_v * wt
            if aff_map is not None:
                sz0 = np.clip(z_lvl[vi, ui] - z0, 0, side - 1)
                sy0 = np.clip(y_lvl[vi, ui] - y0, 0, side - 1)
                sx0 = np.clip(x_lvl[vi, ui] - x0, 0, side - 1)
                aff_sum[vi, ui] += map_coordinates(aff_map, [sz0, sy0, sx0], order=1, mode="nearest") * wt
            w_sum[vi, ui] += wt

    valid = in_vol & (w_sum > 0)
    denom = np.maximum(w_sum, 1e-6)
    ct_stack_full = np.clip(ct_sum / denom[None], 0, 255).astype(np.uint8)
    pad = ct_max_off - max_off
    ct_stack = ct_stack_full[pad : pad + D_b]
    b_stack = b_sum / denom[None]
    if not valid.all():
        ct_stack[:, ~valid] = 0
        b_stack[:, ~valid] = 0.0
    aff_local = aff_sum / denom if has_aff else None
    return dict(
        ct_stack=ct_stack,
        ct_stack_full=ct_stack_full,
        ct_max_off=ct_max_off,
        b_stack=b_stack,
        aff_local=aff_local,
        valid=valid,
        ok_nat=ok,
        x_nat=x,
        y_nat=y,
        z_nat=z,
        nx_nat=nx,
        ny_nat=ny,
        nz_nat=nz,
        x_orig=x_orig,
        y_orig=y_orig,
        z_orig=z_orig,
        nx_orig=nx_orig,
        ny_orig=ny_orig,
        nz_orig=nz_orig,
        ok_orig=ok_orig,
        vol_shape=(Z_vol, Y_vol, X_vol),
        effective_vx_per_px=eff_vx_per_px,
        level_scale=level_scale,
        n_tiles=len(tiles),
        elapsed_s=round(time.time() - t0, 1),
        has_aff=has_aff,
        ray_m=ray_m,
    )


def run_self_test() -> None:
    """Offline CPU self-test: uint8 guard, 2D FFT tilt fix, native tifxyz upsampling, and H4 tile seam coverage."""
    rng = np.random.default_rng(970528)
    # 1. Scale guard check
    u8_t = torch.from_numpy(np.clip(rng.normal(110, 35, (1, 16, 16, 16)), 0, 255).astype(np.uint8))
    ensure_uint8_ct_scale(u8_t)
    caught = False
    try:
        ensure_uint8_ct_scale(u8_t.float() / 255.0)
    except ValueError:
        caught = True
    assert caught, "ensure_uint8_ct_scale failed to reject [0..1] float input!"

    # 2. Synthetic fiber-tilt recovery across [-35, -20, 0, +15, +33] degrees
    s = 256
    yy, xx = np.indices((s, s), dtype=np.float32) - s / 2.0
    for true_deg in (-35.0, -20.0, 0.0, 15.0, 33.0):
        th = np.deg2rad(true_deg)
        perp = -xx * np.sin(th) + yy * np.cos(th)
        img = (128.0 + 40.0 * np.sin(2.0 * np.pi * perp / 8.0) + rng.normal(0, 5, (s, s))).astype(np.float32)
        est = detect_fiber_tilt_deg(img)
        assert abs(est - true_deg) <= 1.5, f"Fiber tilt error too large: true={true_deg}, est={est}"
        M = cv2.getRotationMatrix2D((s / 2.0, s / 2.0), est, 1.0)
        rot = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        est_after = detect_fiber_tilt_deg(rot)
        assert abs(est_after) <= 1.5, f"De-rotation failed for {true_deg}: after={est_after}"

    # 3. C3 check: coarse 16 vx/px grid upsamples cleanly to exact 1.0 vx/px
    gy, gx = np.indices((17, 17), dtype=np.float32)
    x_g = 100.0 + gx * 16.0
    y_g = 200.0 + gy * 16.0
    z_g = np.full_like(x_g, 50.0)
    nx_g, ny_g, nz_g = np.zeros_like(x_g), np.zeros_like(x_g), np.ones_like(x_g)
    ok_g = np.ones_like(x_g, dtype=bool)
    xn, yn, zn, _, _, _, okn, eff = upsample_tifxyz_to_native(x_g, y_g, z_g, nx_g, ny_g, nz_g, ok_g)
    assert xn.shape == (257, 257) and abs(eff - 1.0) < 1e-4, f"Unexpected upsample: {xn.shape}, eff={eff}"

    # 4. H4 check: vertex sitting right on a 96-stride seam (z=97) is covered with +-16 ray margin.
    tiles = collect_sparse_tiles(
        np.array([97.0]), np.array([97.0]), np.array([97.0]), (512, 512, 512), side=128, stride_tile=96, ray_margin=16
    )
    covered_with_ray = any(
        (z0 + 16 <= 97 < z0 + 128 - 16) and (y0 + 16 <= 97 < y0 + 128 - 16) and (x0 + 16 <= 97 < x0 + 128 - 16)
        for z0, y0, x0 in tiles
    )
    assert covered_with_ray, f"Seam vertex (97,97,97) not covered with +-16 ray margin! tiles={tiles}"

    print("[AutoEnhancer --self-test] ALL CHECKS PASSED (uint8 guard + 2D FFT tilt + 1.0 vx/px upsample + H4 seam coverage)!")


def _resolve_cli_device(requested: str | None) -> str:
    """Default/`auto` falls back to CPU; an explicit device that is unavailable or unknown exits instead of silently running on CPU."""
    name = "auto" if requested is None else requested.strip().lower()
    if name in ("", "auto"):
        if torch.cuda.is_available():
            return "cuda"
        print("[AutoEnhancer] CUDA not available; running on CPU (much slower).", file=sys.stderr, flush=True)
        return "cpu"
    if name == "cpu":
        return name
    is_cuda = name == "cuda" or (name.startswith("cuda:") and name[5:].isdigit())
    if is_cuda and torch.cuda.is_available():
        return name
    if name == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return name
    reason = (
        f"--device {requested} was requested but {'CUDA' if is_cuda else 'MPS'} is not available"
        if (is_cuda or name == "mps")
        else f"unknown --device {requested!r} (expected auto, cpu, cuda, cuda:N or mps)"
    )
    print(f"[AutoEnhancer] ERROR: {reason}. Pass --device cpu (or omit --device) to run on CPU.", file=sys.stderr, flush=True)
    sys.exit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-Surface-Enhancer & Same-Sheet Verification CLI (MIT)")
    ap.add_argument("tifxyz", nargs="?", type=Path, default=None, help="Input tifxyz folder (read-only; never modified)")
    ap.add_argument("--zarr", type=str, default="", help="S3, HTTPS, or local Zarr volume path (required unless --check-only)")
    ap.add_argument("--zarr-level", type=str, default="0", help="Zarr pyramid level (default 0)")
    ap.add_argument("--ckpt", type=str, default="", help="Optional AtlasMiniH / AtlasMiniHPlus checkpoint (.safetensors or .pt)")
    ap.add_argument(
        "--atlas-dir",
        type=Path,
        default=Path(os.environ.get("ATLAS_MINI_H_DIR", "third_party/atlas-mini-h")),
        help="Path to Qualzz/atlas-mini-h GitHub checkout (or set ATLAS_MINI_H_DIR)",
    )
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional local Zarr chunk cache directory")
    ap.add_argument("--hf-home", type=str, default="", help="Optional HF_HOME cache directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for report, diagnostic PNG, and --fix tifxyz")
    ap.add_argument("--fix", action="store_true", help="Export non-destructive repaired tifxyz inside --out-dir/repaired_tifxyz")
    ap.add_argument(
        "--uv-step",
        type=int,
        default=1,
        help="Coarsen native evaluation grid spacing by this factor (>=1; full surface extent is still audited)",
    )
    ap.add_argument("--max-native-side", type=int, default=4096, help="Max native image side in px (default 4096; 0=unlimited)")
    ap.add_argument(
        "--max-off",
        type=int,
        default=8,
        help="Max normal offset corridor in voxels (1..56, default 8; use 4-5 in tightly packed cores, 8-12 in wide pockets)",
    )
    ap.add_argument("--voxel-um", type=float, default=9.362, help="Level-0 isotropic CT voxel pitch in microns (>0)")
    ap.add_argument("--valley-thr", type=float, default=0.20, help="Sheet-band air-valley threshold in (0, 1)")
    ap.add_argument(
        "--max-slope",
        type=float,
        default=0.10,
        help="Soft multiscale excess-slope diffusion threshold dz/dx (default 0.10 reduces 3D ink-slab shear; 0 disables)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device: auto (default; cuda when available, else cpu), cpu, cuda, cuda:N or mps; an explicit device that is unavailable is an error",
    )
    ap.add_argument("--check-only", action="store_true", help="Run PR #2686 scale guard only (fast offline check)")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.tifxyz is None:
        ap.error("tifxyz path is required unless --self-test is set.")
    if args.check_only and (args.zarr or args.fix):
        ap.error("--check-only cannot be combined with --zarr or --fix.")
    if args.fix and not args.zarr:
        ap.error("--fix requires --zarr.")
    if not (1 <= args.max_off <= 56):
        ap.error(f"--max-off must be in [1, 56], got {args.max_off}")
    if args.uv_step < 1:
        ap.error(f"--uv-step must be >= 1, got {args.uv_step}")
    if not (math.isfinite(args.voxel_um) and args.voxel_um > 0.0):
        ap.error(f"--voxel-um must be > 0, got {args.voxel_um}")
    if not (math.isfinite(args.valley_thr) and 0.0 < args.valley_thr < 1.0):
        ap.error(f"--valley-thr must be in (0, 1), got {args.valley_thr}")
    if not (math.isfinite(args.max_slope) and args.max_slope >= 0.0):
        ap.error(f"--max-slope must be finite >= 0, got {args.max_slope}")

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home

    scale_res = check_pr2686_scale_guard(args.tifxyz)
    if args.check_only or not args.zarr:
        print(json.dumps({"tifxyz": str(args.tifxyz), "scale_guard": scale_res}, indent=2))
        if not scale_res["pr2686_pass"]:
            sys.exit(2)
        return

    out_dir = args.out_dir or (args.tifxyz.parent / f"{args.tifxyz.name}_verified")
    if args.fix:
        if not scale_res["pr2686_pass"]:
            print(json.dumps({"tifxyz": str(args.tifxyz), "scale_guard": scale_res}, indent=2))
            print(
                "[AutoEnhancer] ERROR: --fix cannot export because the meta.json scale guard failed (see scale_guard above); "
                "fix or add meta.json, or rerun without --fix for a verification-only report.",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(2)
        try:
            _assert_export_destination_safe(args.tifxyz, out_dir / "repaired_tifxyz")
        except ValueError as exc:
            print(f"[AutoEnhancer] ERROR: {exc} Choose a different --out-dir.", file=sys.stderr, flush=True)
            sys.exit(2)
    device = _resolve_cli_device(args.device)
    out_dir.mkdir(parents=True, exist_ok=True)

    with _TileProbCache(ram_limit=256, side=128, spill_parent=(args.cache_dir or out_dir)) as tile_cache:
        ev = sparse_surface_atlas_eval(
            args.tifxyz,
            args.zarr,
            atlas_dir=args.atlas_dir,
            ckpt_path=args.ckpt,
            zarr_level=args.zarr_level,
            cache_dir=args.cache_dir,
            max_off=args.max_off,
            uv_step=args.uv_step,
            max_native_side=args.max_native_side,
            device=device,
            tile_cache=tile_cache,
        )
        if tile_cache.spilled_tiles > 0:
            print(
                f"[AutoEnhancer] Spilled {tile_cache.spilled_tiles} 3D Atlas tiles "
                f"({tile_cache.spilled_bytes / (1024.0 * 1024.0):.1f} MB) under {tile_cache.spill_dir} "
                f"(auto-cleaned on exit)",
                flush=True,
            )
        ct_stack, b_stack, valid = ev["ct_stack"], ev["b_stack"], ev["valid"]
        vx_per_px = float(ev["effective_vx_per_px"])
        level_scale = float(ev.get("level_scale", 1.0))
        Z_vol, Y_vol, X_vol = ev["vol_shape"]
        z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)
        z_max_l0, y_max_l0, x_max_l0 = z_max_lvl * level_scale, y_max_lvl * level_scale, x_max_lvl * level_scale
        x_nat, y_nat, z_nat = ev["x_nat"], ev["y_nat"], ev["z_nat"]
        nx_nat, ny_nat, nz_nat = ev["nx_nat"], ev["ny_nat"], ev["nz_nat"]
        x_orig, y_orig, z_orig = ev["x_orig"], ev["y_orig"], ev["z_orig"]
        nx_orig, ny_orig, nz_orig = ev["nx_orig"], ev["ny_orig"], ev["nz_orig"]
        ok_orig = ev["ok_orig"]
        ok_nat = ev["ok_nat"]
        H, W = x_nat.shape
        H_orig, W_orig = x_orig.shape

        dz_atlas, dz_lo, dz_hi, lobe_lo, lobe_hi = compute_non_valley_corridor(
            b_stack,
            max_off=args.max_off,
            valley_thr=args.valley_thr,
            vx_per_px=vx_per_px,
            voxel_um=args.voxel_um,
            valid=valid,
            return_lobe=True,
        )
        scan_lo_nat, scan_hi_nat, _ = _ray_aabb_dz_bounds(
            np.where(ok_nat, x_nat / level_scale, -1.0),
            np.where(ok_nat, y_nat / level_scale, -1.0),
            np.where(ok_nat, z_nat / level_scale, -1.0),
            nx_nat, ny_nat, nz_nat,
            x_max_lvl, y_max_lvl, z_max_lvl,
            float(args.max_off),
        )
        dz_lo = np.where(valid, np.clip(dz_lo, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        dz_hi = np.where(valid, np.clip(dz_hi, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        dz_lo = np.minimum(dz_lo, dz_hi)
        lobe_lo = np.where(valid, np.clip(lobe_lo, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        lobe_hi = np.where(valid, np.clip(lobe_hi, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        lobe_lo = np.minimum(lobe_lo, dz_lo)
        lobe_hi = np.maximum(lobe_hi, dz_hi)
        dz_atlas = np.where(valid, np.clip(dz_atlas, dz_lo, dz_hi), 0.0).astype(np.float32)

        dz_final, hv_span = g3_hv_corridor_refine(
            ct_stack, dz_atlas, dz_lo, dz_hi, max_off=args.max_off, vx_per_px=vx_per_px, voxel_um=args.voxel_um
        )
        if args.max_slope > 0.0:
            sig_mask = valid & (b_stack.max(axis=0) >= args.valley_thr)
            dz_final = smooth_dz_slope_limited(
                dz_final,
                sig_mask,
                max_slope=args.max_slope,
                vx_per_px=vx_per_px / level_scale,
                dz_lo=dz_lo,
                dz_hi=dz_hi,
            )
        dz_final = np.where(valid, np.clip(dz_final, dz_lo, dz_hi), 0.0).astype(np.float32)

        # Project dense offsets onto stored vertices and damp against reopened bicubic Hermite coordinates
        # (true non-valley lobe + direct 3D Atlas band guard + dedicated hard scan-bounds/coverage pass).
        dz_stored_lvl = np.zeros((H_orig, W_orig), dtype=np.float32)
        dz_eff_lvl = np.zeros((H, W), dtype=np.float32)
        damping_stats: dict = {
            "quality_iters": 0,
            "hard_oob_iters": 0,
            "hard_bounds_clean": True,
            "within_checked_limits": True,
            "subcell_checked": False,
            "subcell_steps_per_cell": 0,
            "direct_3d_checked": False,
            "primary_checked_samples": 0,
            "subcell_checked_samples": 0,
            "checked_samples": 0,
            "residual_lobe_violations": 0,
            "residual_band_violations": 0,
            "residual_vcross_violations": 0,
            "residual_oob_violations": 0,
            "residual_uncovered_violations": 0,
            "checked_sample_on20_drop_pct": 0.0,
            "checked_sample_vcross_pct": 0.0,
        }
        if valid.any():
            dz_stored_lvl = _sample_native_to_stored(
                np.where(valid, dz_final, 0.0).astype(np.float32), H_orig, W_orig, 1
            )
            s_lo_v, s_hi_v, in_scan_v = _ray_aabb_dz_bounds(
                x_orig, y_orig, z_orig, nx_orig, ny_orig, nz_orig, x_max_l0, y_max_l0, z_max_l0, float(args.max_off) * level_scale
            )
            dz_stored_lvl = np.where(
                ok_orig & in_scan_v,
                np.clip(dz_stored_lvl, s_lo_v / level_scale, s_hi_v / level_scale),
                0.0,
            ).astype(np.float32)
            dz_stored_lvl, dz_eff_lvl, damping_stats = _damp_stored_offsets(
                dz_stored_lvl,
                x_orig=x_orig,
                y_orig=y_orig,
                z_orig=z_orig,
                nx_orig=nx_orig,
                ny_orig=ny_orig,
                nz_orig=nz_orig,
                ok_orig=ok_orig,
                in_scan_v=in_scan_v,
                nx_nat=nx_nat,
                ny_nat=ny_nat,
                nz_nat=nz_nat,
                b_stack=b_stack,
                lobe_lo=lobe_lo,
                lobe_hi=lobe_hi,
                valid=valid,
                max_off=args.max_off,
                valley_thr=args.valley_thr,
                level_scale=level_scale,
                vol_max_l0=(z_max_l0, y_max_l0, x_max_l0),
                tile_cache=tile_cache,
                vol_shape=(Z_vol, Y_vol, X_vol),
                ray_m=int(ev.get("ray_m", 8)),
            )

    tilt_deg = detect_fiber_tilt_deg(ct_stack[args.max_off], voxel_um=float(args.voxel_um) * vx_per_px)
    valley_cross_pct = compute_valley_crossing_pct(
        b_stack, dz_eff_lvl, valid, max_off=args.max_off, valley_thr=args.valley_thr
    )

    has_band_sig = valid & (b_stack.max(axis=0) >= args.valley_thr)
    abs_drift_all = np.abs(dz_atlas) * level_scale
    abs_drift = abs_drift_all[valid]
    valid_vertex_pct = float(valid.sum() / max(int(ok_nat.sum()), 1) * 100.0)
    pct_on_sheet_2vx = float((has_band_sig & (abs_drift_all <= 2.0)).sum() / valid.sum() * 100.0) if valid.any() else 0.0
    pct_drifted_45vx = float((has_band_sig & (abs_drift_all > 4.5)).sum() / valid.sum() * 100.0) if valid.any() else 0.0
    mean_band_raw = float(b_stack[args.max_off][valid].mean()) if valid.any() else 0.0
    yy, xx = np.indices((H, W))
    D_b = b_stack.shape[0]
    kf_rep = np.clip(dz_eff_lvl + float(args.max_off), 0.0, float(D_b - 1))
    k0_rep = np.floor(kf_rep).astype(np.int32)
    k1_rep = np.minimum(k0_rep + 1, D_b - 1)
    w1_rep = (kf_rep - k0_rep).astype(np.float32)
    ct_rep = np.clip(
        np.rint((1.0 - w1_rep) * ct_stack[k0_rep, yy, xx] + w1_rep * ct_stack[k1_rep, yy, xx]), 0, 255
    ).astype(np.uint8)
    b_rep = (1.0 - w1_rep) * b_stack[k0_rep, yy, xx] + w1_rep * b_stack[k1_rep, yy, xx]
    mean_band_rep = float(b_rep[valid].mean()) if valid.any() else 0.0
    aff_mean = float(ev["aff_local"][valid].mean()) if (ev["aff_local"] is not None and valid.any()) else None
    aff_low_pct = float((ev["aff_local"][valid] < 0.35).mean() * 100.0) if (ev["aff_local"] is not None and valid.any()) else None

    if not scale_res["pr2686_pass"]:
        verdict = "FAIL_PR2686_SCALE_MISMATCH"
    elif not valid.any():
        verdict = "FAIL_NO_VOLUME_OVERLAP"
    elif pct_drifted_45vx > 5.0:
        verdict = "SHEET_JUMP_OR_DRIFT_DETECTED_NEEDS_FIX"
    elif pct_drifted_45vx > 1.0 or mean_band_raw < 0.40:
        verdict = "MINOR_DRIFT_REPAIR_RECOMMENDED"
    else:
        verdict = "PASS_VERIFIED_SINGLE_SHEET"

    report = dict(
        tifxyz=str(args.tifxyz),
        verdict=verdict,
        scale_guard=scale_res,
        native_shape=[H, W],
        effective_vx_per_px=round(vx_per_px, 3),
        valid_vertex_pct=round(valid_vertex_pct, 2),
        sparse_tiles=ev["n_tiles"],
        elapsed_s=ev["elapsed_s"],
        pct_within_2vx_of_sheet=round(pct_on_sheet_2vx, 2),
        pct_drifted_gt_4_5vx=round(pct_drifted_45vx, 2),
        median_abs_drift_vx=round(float(np.median(abs_drift)) if valid.any() else 0.0, 2),
        p95_abs_drift_vx=round(float(np.percentile(abs_drift, 95)) if valid.any() else 0.0, 2),
        mean_sheet_prob_raw=round(mean_band_raw, 3),
        mean_sheet_prob_repaired=round(mean_band_rep, 3),
        band_prob_lift=round(mean_band_rep - mean_band_raw, 3),
        repair_valley_crossing_pct=round(valley_cross_pct, 2),
        mean_3d_same_sheet_affinity=round(aff_mean, 3) if aff_mean is not None else None,
        pct_low_affinity_lt_035=round(aff_low_pct, 2) if aff_low_pct is not None else None,
        g3_hv_recto_span=round(hv_span, 2),
        dominant_fiber_tilt_deg=round(tilt_deg, 1),
        damping=damping_stats,
    )
    (out_dir / "same_sheet_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def norm8(a: np.ndarray) -> np.ndarray:
        nz = a[a > 0]
        p1, p99 = np.percentile(nz, [1, 99]) if nz.size > 100 else (0.0, 255.0)
        return np.clip((a.astype(np.float32) - p1) / max(p99 - p1, 1.0) * 255.0, 0, 255).astype(np.uint8)

    raw_rgb = cv2.cvtColor(norm8(ct_stack[args.max_off]), cv2.COLOR_GRAY2BGR)
    rep_rgb = cv2.cvtColor(norm8(ct_rep), cv2.COLOR_GRAY2BGR)
    drift_u8 = np.clip((dz_atlas + args.max_off) / (2.0 * args.max_off) * 255.0, 0, 255).astype(np.uint8)
    drift_rgb = cv2.applyColorMap(drift_u8, cv2.COLORMAP_TURBO)
    sc_v = min(1400.0 / max(W, 1), 1400.0 / max(H, 1), 4.0)
    nh, nw = max(256, int(round(H * sc_v))), max(256, int(round(W * sc_v)))

    def lbl(im: np.ndarray, txt: str) -> np.ndarray:
        r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR if nw > W else cv2.INTER_AREA)
        cv2.rectangle(r, (0, 0), (nw, 26), (15, 15, 15), -1)
        cv2.putText(r, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        return r

    diag = np.vstack([
        lbl(raw_rgb, f"RAW CT ({vx_per_px:.2f}vx/px) | verdict={verdict} | band={mean_band_raw:.2f} | drift>4.5vx={pct_drifted_45vx:.1f}% | tilt={tilt_deg:+.1f}deg"),
        lbl(drift_rgb, f"ATLAS DRIFT MAP dz in [-{args.max_off}..+{args.max_off}] | med|dz|={report['median_abs_drift_vx']}vx | p95={report['p95_abs_drift_vx']}vx"),
        lbl(rep_rgb, f"REPAIRED CT (Non-Valley + G3 H/V={hv_span:.2f}x) | band={mean_band_rep:.2f} (+{mean_band_rep-mean_band_raw:.2f}) | valley_cross={valley_cross_pct:.2f}%"),
    ])
    cv2.imwrite(str(out_dir / "same_sheet_verification.png"), diag)

    hard_bounds_clean = bool(damping_stats.get("hard_bounds_clean", True))
    if valid.any() and not bool(damping_stats.get("within_checked_limits", True)):
        print(
            f"[AutoEnhancer] WARNING: damping residuals exceed checked-sample limits "
            f"(on20_drop={damping_stats['checked_sample_on20_drop_pct']}%, "
            f"vcross={damping_stats['checked_sample_vcross_pct']}%, "
            f"oob={damping_stats['residual_oob_violations']}, "
            f"uncovered={damping_stats['residual_uncovered_violations']})",
            file=sys.stderr,
            flush=True,
        )
    if args.fix and valid.any() and scale_res["pr2686_pass"]:
        if hard_bounds_clean:
            export_repaired_tifxyz(
                args.tifxyz,
                out_dir / "repaired_tifxyz",
                dz_stored_lvl * level_scale,
                report,
                uv_step=1,
                vol_bounds_l0=(z_max_l0, y_max_l0, x_max_l0),
            )
            report["repaired_tifxyz"] = str(out_dir / "repaired_tifxyz")
        else:
            report["export_refused_reason"] = (
                f"Residual hard violations after Phase 2: oob={damping_stats['residual_oob_violations']}, "
                f"uncovered={damping_stats['residual_uncovered_violations']}"
            )
        (out_dir / "same_sheet_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not scale_res["pr2686_pass"] or verdict == "FAIL_NO_VOLUME_OVERLAP" or (args.fix and not hard_bounds_clean):
        sys.exit(2)


if __name__ == "__main__":
    main()
