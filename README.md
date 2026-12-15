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
├── wearlab/            # Reusable wearable multi-sensor Python library (`pip install -e .`)
│   ├── data/           # Raw H5 loaders, OrbiX 157-col CSV exporter, clean 7-file RSS bundles
│   ├── rss/            # Local zero-SSA/TE/Poincaré RSS solver (`rss-human-v2` + `rss-x-up-v1`)
│   ├── external/rss/   # Headless REST API client for remote RSS server
│   ├── visualize/      # Interactive pastel Plotly HTML plotters & Master Viewer
│   ├── imu/            # Orientation-invariant magnitudes, scaling, NaN interpolation
│   ├── biomech/        # Lift extraction, canonical phase slicing, time normalization
│   └── signals/        # Exact PCA, effective rank, subspace angles, Hankel SSA
├── scripts/            # Production CLI pipelines (`run_rss_local.py`, `view_rss.py`, `run_rss.py`)
├── sandbox/            # Scratchpad for freeform EDA & quick experiments
└── dataset/            # Local dataset files or symlink (gitignored, never synced)
```

## Quickstart

Attach your local dataset (copy/mount files into `dataset/` or symlink it — never tracked by git):
```bash
# Example: symlink an existing dataset directory
rm -rf dataset && ln -s /path/to/your/dataset dataset
```
