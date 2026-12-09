# Changelog

## v1.2.1

Performance and robustness release for `vesuvius-fix-airgaps`. Repaired surfaces and reports are bit-identical to
v1.2 for every run that reaches inference and that v1.2 could process.

### Faster

- **Offset damping** (the v1.2 slowdown): the sub-cell Hermite audit is evaluated on a separable grid, re-checks only
  cells that changed, and samples 3D probability tiles in parallel. Measured end to end on an 8-core CPU with a
  synthetic 96x192x640 volume and a stub model (so inference cost is excluded), 20 damping iterations:

  | Stored mesh spacing | v1.2 total | v1.2.1 total | v1.2 damping | v1.2.1 damping |
  |---|---:|---:|---:|---:|
  | 20 vx/cell | 3.6 s | 2.0 s | 1.67 s | 0.41 s |
  | 2 vx/cell | 38.3 s | 4.3 s | 36.5 s | 2.5 s |
  | 1 vx/cell | 88.0 s | 7.6 s | 86.1 s | 5.6 s |
  | 1 vx/cell, tiles spilled to disk | 89.7 s | 9.9 s | 87.6 s | 7.8 s |

  Coarse meshes (no sub-cell audit) gain little; dense meshes gain the most.
- **Tile assignment**: native pixels are bucketed once instead of rebuilding a full-image mask per tile. On a
  4096x4096 native grid with 2,412 tiles this step drops from about 107 ms per tile (roughly 4 minutes) to 2.3 s in total.

### Fixed

- Meshes with 4097 or more stored rows or columns crashed in damping with an OpenCV size assertion (regression in v1.2).
- `--max-native-side 0` on very long coarse meshes hit the same OpenCV limit; the native side is now clamped to
  32766 px.
- `--fix` could delete the input mesh when it was located inside `<out-dir>/repaired_tifxyz/`; this is now refused
  before inference.

### CLI behaviour

- `--fix` now stops before inference (exit code 2, as before) when the `meta.json` scale guard fails, instead of
  running the full evaluation and then refusing to export. Run without `--fix` for a verification-only report.
- `--device cuda` (or `mps`) now exits with a clear error when that device is unavailable, and unknown device names
  are rejected. Omitting `--device` (or `--device auto`) still uses CUDA when available and falls back to CPU with a
  notice.
- Spilled probability tiles keep up to 256 memory maps open (was 32), which avoids constant re-mapping on large
  dense meshes.
- A warning is printed when `--uv-step` or `--max-native-side` cannot shrink the evaluation grid because the stored
  mesh is already denser than requested (the grid, results and memory use are unchanged from v1.2).

## v1.2

- `vesuvius-fix-airgaps`: replaced the over-damping box check with Hermite lobe / 3D-band offset damping.
