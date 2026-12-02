# Implementation File Map

| File / Directory | Role / Responsibility | Key Modules / Entry Points | Maps to Design |
| :--- | :--- | :--- | :--- |
| `docs/README.md` | Living project status, system map, and doc index | — | — |
| `docs/design/` | Architecture, math, signal processing, and model specs | — | — |
| `docs/design/dataset-audit.md` | Final 3-tier stratification & 54-set master audit table | All 54 sets (`T1/T2/T3`) | — |
| `docs/design/dataset_tiers.csv` | Machine-readable 54-set tier lookup (`tier == 1, 2, 3`) | `pd.read_csv(...)` | [dataset-audit.md](../design/dataset-audit.md) |
| `literature/README.md` | Literature review tracker & synthesis table | — | — |
| `literature/notes/` | Per-paper structured markdown notes (synced) | — | — |
| `literature/papers/` | Local paper PDFs (**gitignored**) | — | — |
| `sandbox/` | Scratchpad for freeform EDA & quick experiments | — | — |
| `sandbox/01_svd_pca_eda.ipynb` | Initial 5-part spectral EDA (PCA synergies, phase eigendecomp, lift SVD, L/R symmetry & residuals, SSA) | All 54 sets (`246` lifts) | — |
| `dataset/` | Local dataset files or symlink (**gitignored**, never synced) | — | — |
