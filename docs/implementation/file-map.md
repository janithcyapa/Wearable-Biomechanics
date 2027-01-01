# Implementation File Map

| File / Directory | Role / Responsibility | Key Modules / Entry Points | Maps to Design |
| :--- | :--- | :--- | :--- |
| `docs/README.md` | Living project status, system map, and doc index | — | — |
| `docs/design/` | Architecture, math, signal processing, and model specs | — | — |
| `docs/design/dataset-audit.md` | Final 3-tier stratification & 54-set master audit table | All 54 sets (`T1/T2/T3`) | — |
| `docs/design/dataset_tiers.csv` | Machine-readable 54-set tier lookup (`tier == 1, 2, 3`) | `pd.read_csv(...)` | [dataset-audit.md](../design/dataset-audit.md) |
| `docs/design/rss-backend-api.md` | Headless REST API reference for team's RSS joint-angle backend | `/api/sessions/*`, `/api/analysis-runs/*` | — |
| `literature/README.md` | Literature review tracker & synthesis table | — | — |
| `literature/notes/` | Per-paper structured markdown notes (synced) | — | — |
| `literature/papers/` | Local paper PDFs (**gitignored**) | — | — |
| `pyproject.toml` | Editable package config for `wearlab` (`pip install -e .`) | `wearlab` | [wearlab.md](./wearlab.md) |
| `wearlab/io/dataset.py` | Tier-aware HDF5/CSV loaders & sensor health audit | `load_metadata()`, `list_sets()`, `load_set()`, `sensor_health()` | [dataset-audit.md](../design/dataset-audit.md) |
| `wearlab/data/orbix.py` | OrbiX 157-col CSV exporter, lift/phase parsers & marker boundary padding | `build_orbix_column_map()`, `export_slice_to_orbix_csv()`, `compute_pad_samples()` | [wearlab.md](./wearlab.md) |
| `wearlab/data/bundle.py` | Build & reload minimal 7-file CSV+JSON clean RSS bundles | `CleanBundle`, `build_clean_bundle()`, `load_clean_bundle()`, `list_bundles()` | [wearlab.md](./wearlab.md) |
| `wearlab/external/rss/client.py` | Headless REST API client for RSS backend (`upload_and_queue`, `poll_run`, `download_export_zip`) | `RSSClient`, `DEFAULT_RSS_CONFIG` | [rss-backend-api.md](../design/rss-backend-api.md) |
| `wearlab/rss/engine.py` | Local zero-SSA/TE/Poincaré RSS solver (`rss-human-v2` + `rss-x-up-v1`) integrated into `wearlab` | `run_rss_on_slice()`, `run_rss_for_lift()`, `load_builtin_profiles()` | [wearlab.md](./wearlab.md) |
| `wearlab/visualize/rss_plots.py` | Interactive pastel Left vs. Right Joint & Segment Mode HTML plotter with 6-plot raw Accel/Gyro toggle | `plot_bundle_timeseries()` | [wearlab.md](./wearlab.md) |
| `wearlab/visualize/master_viewer.py` | Single lightweight Master HTML viewer (`dataset/rss/viewer.html`) for browsing all lifts on demand | `build_master_viewer()` | [wearlab.md](./wearlab.md) |
| `wearlab/visualize/pljke_dashboard.py` | Unified Pastel Plotly Controlled Comparison Dashboard (`dataset/pljke/comparison_dashboard.html`) with Sign-Fix, Angle/Velocity, and Band toggles | `build_pljke_comparison_dashboard()` | [wearlab.md](./wearlab.md) |
| `scripts/run_rss.py` | Interactive server-based lift-by-lift RSS pipeline | `python3 scripts/run_rss.py` | [rss-backend-api.md](../design/rss-backend-api.md) |
| `scripts/run_rss_local.py` | Local lift-by-lift & `--all` / `--tier` batch RSS runner → `dataset/rss/<set_id>_lift_<nn>/` + `index.csv` + `viewer.html` | `python3 scripts/run_rss_local.py --all` | [wearlab.md](./wearlab.md) |
| `scripts/colab_run_rss.ipynb` | Google Colab GPU offload notebook for running `run_rss_local.py --all --device cuda` directly to Google Drive | Open in Google Colab (T4/L4/A100) | [wearlab.md](./wearlab.md) |
| `scripts/view_rss.py` | Local HTTP launcher for `dataset/rss/viewer.html` Master Viewer | `python3 scripts/view_rss.py` | [wearlab.md](./wearlab.md) |
| `scripts/build_pljke_dataset.py` | Curated CSV+JSON `PL-JKE` dataset & dashboard builder → `dataset/pljke/` (`189` Lead/Trail lift CSVs, `Grade A/B/C`) | `python3 scripts/build_pljke_dataset.py` | [wearlab.md](./wearlab.md) |
| `scripts/view_pljke.py` | Build & open `dataset/pljke/comparison_dashboard.html` in browser | `python3 scripts/view_pljke.py` | [wearlab.md](./wearlab.md) |
| `wearlab/imu/kinematics.py` | General IMU magnitudes, demeaning, z-scoring, NaN interp | `vector_magnitude()`, `demean_channels()`, `zscore_channels()` | [wearlab.md](./wearlab.md) |
| `wearlab/biomech/lifts.py` | Clean & Jerk lift slicing, phase segmentation, time resampling | `extract_lifts()`, `extract_phase_segments()`, `resample_segment()` | [wearlab.md](./wearlab.md) |
| `wearlab/biomech/pljke.py` | `PL-JKE` Unwrap + PLLN/PCHIP builder, sign canonicalization, Lead/Trail remapping, physical angular velocity, dataset loader | `build_lift_raw_pljke()`, `canonicalize_signs()`, `apply_shape_sign_fix()`, `map_to_lead_trail()`, `compute_physical_velocity()`, `load_pljke_dataset()` | [wearlab.md](./wearlab.md) |
| `wearlab/signals/spectral.py` | Exact PCA, effective rank, subspace similarity, Hankel SSA | `pca_cov()`, `effective_rank()`, `subspace_similarity()`, `ssa_decompose()` | [wearlab.md](./wearlab.md) |
| `sandbox/` | Scratchpad for freeform EDA & quick experiments | — | — |
| `sandbox/RULES.md` | Sandbox workflow rules (Python scripts, CLI output, pastel Plotly in browser) | — | — |
| `dataset/` | Local dataset files or symlink (**gitignored**, never synced) | — | — |
