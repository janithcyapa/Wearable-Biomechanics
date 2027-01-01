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

## Actual Data Flow (Local Batch → PL-JKE)
- **RSS Stage:** `dataset/sets/*.h5 → wearlab.rss.run_rss_for_lift() (no SSA, 250 epochs) → dataset/rss/<set_id>_lift_<nn>/ (246 lifts) + viewer.html → scripts/view_rss.py`
- **PL-JKE Stage:** `dataset/rss/ → wearlab.biomech.pljke (Unwrap 360° → PLLN+PCHIP 1000-pt → Sign Fix → Lead/Trail) → dataset/pljke/ (189 complete lift CSVs + index.csv + metadata.json) → wearlab.visualize.build_pljke_comparison_dashboard() → scripts/view_pljke.py`

## How It Is Implemented (Methods & Patterns)
- **Self-contained `wearlab.rss`:** Vendors the pure-math PyTorch/NumPy RSS core (`axes`, `model`, `solver`, `specialized_losses`, `mutual_information`) + immutable `profiles.json` (`rss-human-v2` + `rss-x-up-v1`). Runs directly on in-memory `SetRecording` slices with backup-sensor fallback, neutral start-flat detection, mounting quaternion rotation, and 13-joint SO(3) log-vector projection — zero SSA, TE, Poincaré, or server overhead.
- **Resumable Local Batch (`scripts/run_rss_local.py`):** Processes `--set`, `--tier`, or `--all` lifts into `dataset/rss/<set_id>_lift_<nn>/`, skips existing completed lifts unless `--force`, and rebuilds `index.csv` + `viewer.html`.
- **On-Demand Master Viewer (`scripts/view_rss.py`):** Serves `dataset/rss/viewer.html` (`17 KB`) over localhost so all lifts browse instantaneously with Tier/Lift/Segment selectors + toggleable 6-subplot Raw Accel/Gyro view.
- **Curated `PL-JKE` Representation (`wearlab/biomech/pljke.py` & `scripts/build_pljke_dataset.py`):** Builds `189` complete Lead/Trail lift CSVs (`1000` pts across 5 active phases, `M = [140, 35, 310, 245, 270]`, Log-Stretch $\mathbf{s}_l$, `Grade A/B/C`), plus phase-aware physical angular velocity $\dot{\theta}$ and zero-mean shape sign canonicalization.
- **Controlled Comparison Dashboard (`wearlab/visualize/pljke_dashboard.py` & `scripts/view_pljke.py`):** Generates `dataset/pljke/comparison_dashboard.html` covering all 4 controlled studies (`Skill Grade`, `P0002 Progression`, `Caliber-Matched Gender`, `Paired Load 20/30/40 kg`, `Male Height`) with 1-click Sign-Fix, Angle/Velocity, and Band (`95%/99% CI`, `IQR`, `65%/95%/99%`) toggles.

## Verification & Results
| Test / Scenario | Target | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| `scripts/run_rss_local.py --all` | All 246 lifts zero-SSA RSS | `246 / 246` lifts processed into `dataset/rss/` | `Pass` |
| `scripts/build_pljke_dataset.py` | Curated CSV+JSON `PL-JKE` | `189` complete lift CSVs (`53.9 MB`, `0` NaNs; `A=71, B=55, C=63`) | `Pass` |
| `scripts/view_pljke.py` | Unified Controlled Comparison HTML | `dataset/pljke/comparison_dashboard.html` (`16.05 MB`) built & opened | `Pass` |
