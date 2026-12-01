# Wearable Biomechanics — Analysis (`analysis` branch)

> Biomechanical & ML analysis workspace for the Clean & Jerk wearable IMU + 3D pose dataset.
> Project by: Multidisciplinary AI Research Centre (MARC), University of Peradeniya.

## Workspace Layout

```text
.
├── docs/               # Living engineering docs (architecture, math, implementation)
│   ├── README.md       # System map, current status, active focus, doc index
│   ├── design/         # Math, biomechanics models, signal processing, ML design
│   └── implementation/ # File map, module implementation notes, verification
├── literature/         # Literature review (synced notes & tracker; PDFs gitignored)
│   ├── README.md       # Paper tracker & synthesis table
│   ├── notes/          # Per-paper structured notes (.md)
│   └── papers/         # Local PDFs (gitignored)
├── dataset/            # Local dataset files or symlink (gitignored, never synced)
├── sandbox/            # Scratchpad for freeform EDA & quick experiments
├── notebooks/          # Curated, numbered analysis notebooks (promoted from sandbox/)
├── src/analysis/       # Reusable Python modules (loaders, features, models, viz)
├── scripts/            # Standalone CLI / batch experiment scripts
├── tests/              # Unit & sanity tests for src/analysis
└── outputs/            # Generated figures, tables, checkpoints (gitignored)
```

## Quickstart

1. **Attach local dataset** (either copy/mount files into `dataset/` or symlink it — never tracked by git):
   ```bash
   # Example: symlink an existing dataset directory
   rm -rf dataset && ln -s /path/to/your/dataset dataset
   ```
2. **Install editable package** (optional, once `src/analysis` grows):
   ```bash
   pip install -e ".[dev]"
   ```
3. **Start exploring:** Drop rough exploratory notebooks in `sandbox/`, track findings and system design in `docs/`, and promote clean reusable code to `src/analysis/` + `notebooks/`.
