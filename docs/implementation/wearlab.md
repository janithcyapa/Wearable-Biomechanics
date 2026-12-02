# `wearlab` — Implementation Summary

- **Design Ref:** [dataset-audit.md](../design/dataset-audit.md), [rss-backend-api.md](../design/rss-backend-api.md)
- **Status:** `Implemented & Verified` (`v0.2.0`, editable install)

## Package Architecture
```mermaid
flowchart TD
    WL["wearlab (v0.2.0)"] --> DATA["data/ — H5 loaders, OrbiX CSV export, 7-file CleanBundle"]
    WL --> EXT["external/rss/ — RSSClient (upload, poll, ZIP export)"]
    WL --> VIZ["visualize/ — Pastel Left vs. Right HTML time-series plotter"]
    WL --> IMU["imu/ — magnitudes, scaling, NaN interp"]
    WL --> BIO["biomech/ — lift & phase slicing, resampling"]
    WL --> SIG["signals/ — PCA, r_eff, subspace angles, SSA"]
```

## Actual Data Flow
`dataset/sets/*.h5 → wearlab.data (OrbiX CSV + buffer) → wearlab.external.rss.RSSClient → dataset/rss/<set_id>_L<n>/ (7-file CleanBundle) → wearlab.visualize.plot_bundle_timeseries()`

## How It Is Implemented (Methods & Patterns)
- **Unified `wearlab.data`:** Combines raw H5 loading (`load_set`, `list_sets`), OrbiX 157-column CSV export (`export_slice_to_orbix_csv`), and 7-file clean RSS bundle creation/reloading (`build_clean_bundle`, `load_clean_bundle`, `list_bundles`).
- **Modular `wearlab.external.rss`:** Encapsulates chunked 1 MB uploads, polling, and ZIP export inside `RSSClient` with `DEFAULT_RSS_CONFIG` matching production UI defaults.
- **Interactive `wearlab.visualize`:** Generates self-contained pastel Plotly Left vs. Right HTML reports (`plot_bundle_timeseries`) directly from any `CleanBundle`.
- **CLI Orchestrator (`scripts/run_rss.py`):** Prompts for `Set ID` and `Lift(s)` (blank = all lifts), processes lift-by-lift with front/back buffer, stores clean 7-file bundles + `plot.html` under `dataset/rss/<set_id>_L<lift_id>/`, and cleans up temporary CSV/ZIPs automatically.

## Verification & Results
| Test / Scenario | Target | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| `wl.data.load_clean_bundle(...)` | Reload 7-file bundle | `set_0016`, `508` samples loaded cleanly | `Pass` |
| `wl.visualize.plot_bundle_timeseries(...)` | Generate pastel HTML | `421.0 KB` HTML generated cleanly | `Pass` |
| `scripts/run_rss.py --dry-run` (`set_0016`, blank Enter) | Prompt & slice all 5 lifts with ±500 ms buffer | Sliced `L1..L5` (`1733–2617` rows each) targeting `dataset/rss/set_0016_L1..L5/` | `Pass` |
