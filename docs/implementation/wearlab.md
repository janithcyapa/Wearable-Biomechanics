# `wearlab` — Implementation Summary

- **Design Ref:** [dataset-audit.md](../design/dataset-audit.md), [rss-backend-api.md](../design/rss-backend-api.md)
- **Status:** `Implemented & Verified` (`v0.3.0`, editable install)

## Package Architecture
```mermaid
flowchart TD
    WL["wearlab (v0.3.0)"] --> DATA["data/ — H5 loaders, OrbiX CSV export, 7-file CleanBundle"]
    WL --> RSS["rss/ — Local zero-SSA/TE/Poincaré RSS solver (rss-human-v2 + rss-x-up-v1)"]
    WL --> VIZ["visualize/ — Pastel Left/Right 6-plot HTML & Master Viewer"]
    WL --> EXT["external/rss/ — Remote RSS server REST client"]
    WL --> CORE["imu/ · biomech/ · signals/"]
```

## Actual Data Flow (Local Batch)
`dataset/sets/*.h5 → wearlab.rss.run_rss_for_lift() (no SSA, 250 epochs) → dataset/rss/<set_id>_lift_<nn>/ (7 CSV+JSON files) + index.csv + viewer.html → scripts/view_rss.py`

## How It Is Implemented (Methods & Patterns)
- **Self-contained `wearlab.rss`:** Vendors the pure-math PyTorch/NumPy RSS core (`axes`, `model`, `solver`, `specialized_losses`, `mutual_information`) + immutable `profiles.json` (`rss-human-v2` + `rss-x-up-v1`). Runs directly on in-memory `SetRecording` slices with backup-sensor fallback, neutral start-flat detection, mounting quaternion rotation, and 13-joint SO(3) log-vector projection — zero SSA, TE, Poincaré, or server overhead.
- **Resumable Local Batch (`scripts/run_rss_local.py`):** Processes `--set`, `--tier`, or `--all` lifts into `dataset/rss/<set_id>_lift_<nn>/`, skips existing completed lifts unless `--force`, and rebuilds `index.csv` + `viewer.html`.
- **On-Demand Master Viewer (`scripts/view_rss.py`):** Serves `dataset/rss/viewer.html` (`17 KB`) over localhost so all lifts browse instantaneously with Tier/Lift/Segment selectors + toggleable 6-subplot Raw Accel/Gyro view.

## Verification & Results
| Test / Scenario | Target | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| `scripts/run_rss_local.py --set set_0016 --lifts 1` | Local zero-SSA RSS (`250` epochs) | `set_0016_lift_01` OK in `101.6 s` (`2617` frames, `13` joints, `18` segments) | `Pass` |
| `wl.data.load_clean_bundle('dataset/rss/set_0016_lift_01')` | Reload 7-file bundle | `set_0016`, `2617` frames, `13` joints, `18` segments | `Pass` |
| `dataset/rss/viewer.html` + `index.csv` | Lightweight Master Viewer | `viewer.html` (`17 KB`) + `index.csv` generated cleanly | `Pass` |
