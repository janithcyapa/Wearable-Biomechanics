# Wearable Biomechanics — Analysis

- **Goal:** Explore the Clean & Jerk multi-IMU + 3D pose dataset, review relevant biomechanics/ML literature, and design validated analysis & modeling pipelines.
- **Status:** `Exploring` (initial EDA & literature review)
- **Target / Platform:** Python (Jupyter / SciPy / PyTorch / HDF5)

## System Map
```mermaid
flowchart LR
    D["Local Dataset (dataset/ — gitignored)"] --> E["Initial EDA & Prototyping (sandbox/)"]
    L["Literature Review (literature/)"] --> E
    E --> Docs["Living Docs (docs/design & docs/implementation)"]
```

## Active Focus & Open Questions
- [ ] Link or populate local `dataset/` directory
- [ ] Run initial exploratory data checks (distributions, signal quality, phase structure, anomalies)
- [ ] Populate initial literature review tracker in `literature/README.md`
- [ ] Define primary research questions, hypotheses, and modeling targets in `docs/design/`

## Documentation Index
- **Design (`docs/design/`):**
  - *(To be added as research questions, signal processing, and modeling methods solidify)*
- **Implementation (`docs/implementation/`):**
  - [File Map](./implementation/file-map.md) — Repo files & responsibilities
- **Literature (`literature/`):**
  - [Literature Review Tracker](../literature/README.md) — Papers, methods, and synthesis
