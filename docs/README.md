# Wearable Biomechanics — Analysis

- **Goal:** Explore the Clean & Jerk multi-IMU + 3D pose dataset, review relevant biomechanics/ML literature, and design validated analysis & modeling pipelines.
- **Status:** `Exploring` (initial EDA & literature review)
- **Target / Platform:** Python (Jupyter / SciPy / PyTorch / HDF5)

## System Map
```mermaid
flowchart LR
    D["dataset/sets/*.h5 (Raw)"] --> WL["wearlab (data, rss, biomech, visualize)"]
    WL --> RUN["scripts/run_rss_local.py (Local Batch RSS)"]
    RUN --> RSS["dataset/rss/ (246 lifts + viewer.html)"]
    RSS --> PL["scripts/build_pljke_dataset.py (PL-JKE)"]
    PL --> CUR["dataset/pljke/ (189 Lead/Trail CSVs + comparison_dashboard.html)"]
    WL --> E["EDA & Prototyping (sandbox/)"]
    E --> Docs["Living Docs (docs/design & docs/implementation)"]
```

## Active Focus & Open Questions
- [x] Link or populate local `dataset/` directory (`54` sets, `19` participants, `26` IMU nodes @ 100 Hz)
- [x] Run initial spectral EDA (`sandbox/01_svd_pca_eda.ipynb`: SVD, eigendecomposition, PCA, SSA)
- [ ] Decide missing-sensor handling strategy (`15/54` sets have 1–4 fully offline IMU nodes)
- [ ] Test orientation-invariant / within-subject normalization (raw lift PCs are 46–85% participant identity)
- [ ] Populate initial literature review tracker in `literature/README.md`
- [ ] Define primary research questions, hypotheses, and modeling targets in `docs/design/`

## Documentation Index
- **Design (`docs/design/`):**
  - [Dataset Audit & Best Data Points](./design/dataset-audit.md) — Cohort breakdown, 54-set sensor/annotation audit, Platinum sets & subjects
  - [RSS Backend API Reference](./design/rss-backend-api.md) — Headless REST API docs for bypassing the frontend UI & exporting joint-angle CSVs/ZIPs
- **Implementation (`docs/implementation/`):**
  - [File Map](./implementation/file-map.md) — Repo files & responsibilities
  - [wearlab Library](./implementation/wearlab.md) — Umbrella wearable analytics package architecture & API
- **Literature (`literature/`):**
  - [Literature Review Tracker](../literature/README.md) — Papers, methods, and synthesis
