# Wearable Biomechanics — Analysis

- **Goal:** Explore the Clean & Jerk multi-IMU + 3D pose dataset, review relevant biomechanics/ML literature, and build validated analysis & modeling pipelines.
- **Status:** `Exploring` (initial EDA & literature review)
- **Target / Platform:** Python (Jupyter / SciPy / PyTorch / HDF5)

## System Map
```mermaid
flowchart LR
    A["Local Dataset (dataset/ — gitignored)"] --> B["EDA & Sanity Checks (sandbox/)"]
    B --> C["Reusable Loaders & Features (src/analysis/)"]
    C --> D["Models & Biomechanical Analysis (notebooks/, scripts/)"]
    D --> E["Figures, Tables & Artifacts (outputs/)"]
    L["Literature Review (literature/)"] -.-> C
    L -.-> D
```

## Active Focus & Open Questions
- [ ] Link or populate local `dataset/` directory
- [ ] Run initial exploratory data analysis in `sandbox/` (distributions, signal quality, phase structure, anomalies)
- [ ] Populate initial literature review tracker in `literature/README.md`
- [ ] Define primary research questions, hypotheses, and modeling targets in `docs/design/`

## Documentation Index
- **Design (`docs/design/`):**
  - *(To be added as research questions, signal processing, and modeling methods solidify)*
- **Implementation (`docs/implementation/`):**
  - [File Map](./implementation/file-map.md) — Repo files & responsibilities
- **Literature (`literature/`):**
  - [Literature Review Tracker](../literature/README.md) — Papers, methods, and synthesis
