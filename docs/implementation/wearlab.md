# `wearlab` — Implementation Summary

- **Design Ref:** [dataset-audit.md](../design/dataset-audit.md)
- **Status:** `Implemented & Verified` (`v0.1.0`, editable install)

## Package Architecture
```mermaid
flowchart TD
    WL["wearlab"] --> IO["io/dataset.py — HDF5, CSV, tier filtering, health audit"]
    WL --> IMU["imu/kinematics.py — magnitudes, scaling, NaN interp"]
    WL --> BIO["biomech/lifts.py — lift & phase slicing, resampling"]
    WL --> SIG["signals/spectral.py — PCA, r_eff, subspace angles, SSA"]
```

## Actual Data Flow
`dataset/*.csv + sets/*.h5 → wearlab.io.list_sets(tier=1) → load_set() → imu / biomech → signals`

## How It Is Implemented (Methods & Patterns)
- **Umbrella design:** Domain-agnostic core (`io`, `imu`, `signals`) with `biomech` as a modular subpackage so future wearable domains (rehab, activity recognition, physiology) slot in cleanly alongside `biomech`.
- **Immutable raw I/O:** `load_set()` opens `dataset/sets/*.h5` read-only and returns a `SetRecording` dataclass (`accel` `(T, S, 3)`, `gyro` `(T, S, 3)`); relative path auto-resolves both from repo root (`dataset/`) and `sandbox/` (`../dataset/`).
- **Zero-`sklearn` spectral core:** `pca_cov()`, `subspace_similarity()`, and `ssa_decompose()` use exact `scipy.linalg.eigh` / `svd`.

## Verification & Results
| Test / Scenario | Target | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| Editable install (`pip install -e . --no-build-isolation --no-deps`) | Importable from `sandbox/` | `wearlab 0.1.0` imported cleanly | `Pass` |
| `wl.io.list_sets(tier=1)` | `20` sets, `7` lifters | `20` sets, `7` lifters | `Pass` |
| `wl.io.sensor_health(load_set('set_0004'))` | `26/26` `ok` | `26/26` `ok` | `Pass` |
| `wl.biomech.extract_lifts(..., n_points=100, modality='accel_mag')` | `5` lifts, shape `(100, 26)` | `5` lifts, `(100, 26)` | `Pass` |
| `wl.signals.pca_cov(rec.flat_accel())` | Finite eigenspectrum | `r_eff = 13.17`, top-5 var = `49.1%` | `Pass` |
