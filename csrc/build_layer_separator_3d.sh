#!/usr/bin/env bash
# Build script for layer_separator_3d — Zero-dependency C++17 O(E) Radix-Bucketed 3D Mutex Watershed.
# License: MIT
#
# Usage:
#   ./build_layer_separator_3d.sh                       # auto-detect layer_separator_3d.cpp in this dir
#   ./build_layer_separator_3d.sh --src path/to/layer_separator_3d.cpp --out build/liblayer_separator_3d.so
#   ./build_layer_separator_3d.sh --portable            # omit -march=native for redistributable binaries
#   ./build_layer_separator_3d.sh --test                # build + run synthetic 3D torn-sheet & Z-stack unit tests
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-g++}"
PORTABLE=0
RUN_TEST=0
SRC=""
OUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src) SRC="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --cxx) CXX="$2"; shift 2 ;;
    --portable) PORTABLE=1; shift ;;
    --test) RUN_TEST=1; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$SRC" ]]; then
  if [[ -f "${SCRIPT_DIR}/layer_separator_3d.cpp" ]]; then
    SRC="${SCRIPT_DIR}/layer_separator_3d.cpp"
  else
    echo "ERROR: layer_separator_3d.cpp not found. Pass --src /path/to/layer_separator_3d.cpp" >&2
    exit 1
  fi
fi

UNAME_S="$(uname -s)"
EXT="so"
SHARED_FLAG="-shared"
if [[ "$UNAME_S" == "Darwin" ]]; then
  EXT="dylib"
  SHARED_FLAG="-dynamiclib"
fi

if [[ -z "$OUT" ]]; then
  OUT="${SCRIPT_DIR}/liblayer_separator_3d.${EXT}"
fi

mkdir -p "$(dirname "$OUT")"

ARCH_FLAGS=("-march=native")
if [[ "$PORTABLE" -eq 1 ]]; then
  ARCH_FLAGS=()
fi

echo "[build_layer_separator_3d] Compiling ${SRC} -> ${OUT} (${CXX})"
"$CXX" -O3 -std=c++17 -fPIC ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} "$SHARED_FLAG" -Wall -Wextra "$SRC" -o "$OUT"
echo "[build_layer_separator_3d] Built $(ls -lh "$OUT" | awk '{print $5, $9}')"

if [[ "$RUN_TEST" -eq 1 ]]; then
  echo "[build_layer_separator_3d] Running synthetic 3D torn-sheet + noisy-bridge + Z-stack unit tests..."
  python3 - "$OUT" <<'PY'
import ctypes, os, sys
import numpy as np

so_path = os.path.abspath(sys.argv[1])
lib = ctypes.CDLL(so_path)
u8p = ctypes.POINTER(ctypes.c_uint8)
i32p = ctypes.POINTER(ctypes.c_int32)
lib.mutex_watershed_3d.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p,
]
lib.mutex_watershed_3d.restype = ctypes.c_int

# Synthetic 3D test: Two parallel sheets at y=10 (with a 2D tear on z=0..2 bridged at z=3..7)
# and y=13 (adjacent sheet 3 vx away), PLUS a noisy 1-voxel cross-sheet bridge at z=4, x=16
Z, H, W = 8, 28, 32
band = np.zeros((Z, H, W), dtype=np.uint8)
ax1 = np.full((Z, H, W), 240, dtype=np.uint8)
ay1 = np.full((Z, H, W), 240, dtype=np.uint8)
az1 = np.full((Z, H, W), 240, dtype=np.uint8)
ax2 = np.full((Z, H, W), 240, dtype=np.uint8)
ay2 = np.full((Z, H, W), 240, dtype=np.uint8)
ax4 = np.full((Z, H, W), 240, dtype=np.uint8)
ay4 = np.full((Z, H, W), 240, dtype=np.uint8)
ad1 = np.full((Z, H, W), 240, dtype=np.uint8)
ad2 = np.full((Z, H, W), 240, dtype=np.uint8)

# Sheet A at y=10..11, Sheet B at y=13..14
band[:, 10:12, 2:30] = 220
band[:, 13:15, 2:30] = 220
# 2D tear in Sheet A at x=15..16 on z=0..2 (must reunite via z=3..7)
band[0:3, 10:12, 15:17] = 0
# Strong cross-sheet repulsive barriers between Sheet A and Sheet B (dy=2, dy=4, diag=3)
ay2[:, 10:12, :] = 10
ay4[:, 9:12, :] = 10
ad1[:, 10:12, :] = 15
ad2[:, 10:12, :] = 15
# Inject a noisy single-voxel bridge between Sheet A and Sheet B at z=4, y=12, x=10
band[4, 12, 10] = 180
ay1[4, 11:13, 10] = 170

out = np.zeros((Z, H, W), dtype=np.int32)
n_comp = lib.mutex_watershed_3d(
    Z, H, W,
    band.ctypes.data_as(u8p),
    ax1.ctypes.data_as(u8p), ay1.ctypes.data_as(u8p), az1.ctypes.data_as(u8p),
    ax2.ctypes.data_as(u8p), ay2.ctypes.data_as(u8p),
    ax4.ctypes.data_as(u8p), ay4.ctypes.data_as(u8p),
    ad1.ctypes.data_as(u8p), ad2.ctypes.data_as(u8p),
    100, 120, 130, 50,
    out.ctypes.data_as(i32p),
)
la_left = int(out[0, 10, 6])
la_right = int(out[0, 10, 24])
lb = int(out[0, 14, 10])
assert n_comp == 2, f"Expected 2 sheets, got {n_comp}"
assert la_left > 0 and la_left == la_right, f"2D tear did not reunite in 3D: left={la_left}, right={la_right}"
assert lb > 0 and lb != la_left, f"Cross-sheet merge occurred through noisy bridge: A={la_left}, B={lb}"

# Verify extended ABI mutex_watershed_3d_ex (explicit rep_boost) matches default exactly at rep_boost=8
lib.mutex_watershed_3d_ex.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p,
]
lib.mutex_watershed_3d_ex.restype = ctypes.c_int
out_ex = np.zeros((Z, H, W), dtype=np.int32)
n_ex = lib.mutex_watershed_3d_ex(
    Z, H, W,
    band.ctypes.data_as(u8p),
    ax1.ctypes.data_as(u8p), ay1.ctypes.data_as(u8p), az1.ctypes.data_as(u8p),
    ax2.ctypes.data_as(u8p), ay2.ctypes.data_as(u8p),
    ax4.ctypes.data_as(u8p), ay4.ctypes.data_as(u8p),
    ad1.ctypes.data_as(u8p), ad2.ctypes.data_as(u8p),
    100, 120, 130, 50, 8,
    out_ex.ctypes.data_as(i32p),
)
assert n_ex == n_comp and np.array_equal(out_ex, out), "mutex_watershed_3d_ex(rep_boost=8) diverged from default"

# Verify Full-3D ABI mutex_watershed_3d_full with extra Z-axis repulsion separates vertically stacked sheets
u8pp = ctypes.POINTER(u8p)
f32p = ctypes.POINTER(ctypes.c_float)
lib.mutex_watershed_3d_full.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p, u8p,
    u8pp, i32p, i32p, i32p, ctypes.c_int,
    f32p, f32p, f32p, ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p,
]
lib.mutex_watershed_3d_full.restype = ctypes.c_int
Zb, Hb, Wb = 12, 16, 16
bz = np.zeros((Zb, Hb, Wb), dtype=np.uint8)
bz[2:4, 2:14, 2:14] = 220
bz[5:7, 2:14, 2:14] = 220
bz[4, 8, 8] = 180
a_hi = np.full((Zb, Hb, Wb), 240, dtype=np.uint8)
az1_b = a_hi.copy()
az1_b[3:5, 8, 8] = 170
az2 = a_hi.copy()
az2[2:4, :, :] = 10
ext_ptrs = (u8p * 1)(az2.ctypes.data_as(u8p))
ext_dz = np.array([2], dtype=np.int32)
ext_dy = np.array([0], dtype=np.int32)
ext_dx = np.array([0], dtype=np.int32)
out_z = np.zeros((Zb, Hb, Wb), dtype=np.int32)
null_f = ctypes.cast(None, f32p)
n_z = lib.mutex_watershed_3d_full(
    Zb, Hb, Wb,
    bz.ctypes.data_as(u8p),
    a_hi.ctypes.data_as(u8p), a_hi.ctypes.data_as(u8p), az1_b.ctypes.data_as(u8p),
    a_hi.ctypes.data_as(u8p), a_hi.ctypes.data_as(u8p),
    a_hi.ctypes.data_as(u8p), a_hi.ctypes.data_as(u8p),
    a_hi.ctypes.data_as(u8p), a_hi.ctypes.data_as(u8p),
    ctypes.cast(ext_ptrs, u8pp),
    ext_dz.ctypes.data_as(i32p), ext_dy.ctypes.data_as(i32p), ext_dx.ctypes.data_as(i32p), 1,
    null_f, null_f, null_f, 0.0,
    100, 120, 130, 50, -2,
    out_z.ctypes.data_as(i32p),
)
assert n_z == 2 and out_z[2, 8, 8] > 0 and out_z[6, 8, 8] > 0 and out_z[2, 8, 8] != out_z[6, 8, 8], (
    f"Full-3D Z-repulsion failed to separate vertically stacked sheets: n_z={n_z}, lo={out_z[2,8,8]}, hi={out_z[6,8,8]}"
)
print(f"[build_layer_separator_3d] PASS! n_sheets={n_comp}, torn_sheet_A_reunited={la_left}=={la_right}, sheet_B_isolated={lb}, ex_abi=exact, full3d_z_sep={n_z}")
PY
fi
