# Implementation File Map

| File / Directory | Role / Responsibility | Key Modules / Entry Points | Maps to Design |
| :--- | :--- | :--- | :--- |
| `docs/README.md` | Living project status, system map, and doc index | — | — |
| `docs/design/` | Architecture, math, signal processing, and model specs | — | — |
| `literature/README.md` | Literature review tracker & synthesis table | — | — |
| `dataset/` | Local dataset files/symlink (**gitignored**, never synced) | — | — |
| `sandbox/` | Freeform EDA scratchpad notebooks & quick scripts | — | — |
| `notebooks/` | Curated, reproducible analysis notebooks | — | — |
| `src/analysis/__init__.py` | Reusable Python package for loaders, features, models, viz | `analysis` | — |
| `scripts/` | Standalone CLI & batch experiment scripts | — | — |
| `tests/` | Unit & sanity tests for `src/analysis` | `pytest` | — |
| `outputs/` | Generated figures, tables, artifacts (**gitignored**) | — | — |
