#!/usr/bin/env python3
"""
Single-Lift 10x10 Joint-Angle Heatmap Grid (Common Heat Distribution)
=====================================================================
Converts each 1000-point phase-normalized (PL-JKE) joint angle signal of a
single Clean & Jerk lift into a 2D image-like heatmap matrix:
  - 10x10 mode (default): 10-point block mean (1% of lift per cell), reshaped
    row-major into 10 rows (deciles 0-10%, ..., 90-100%) x 10 cols (+0%..+9%).
  - 25x40 mode (toggle):  Exact 1000-point signal reshaped without downsampling.

All joint-angle subplots share a SINGLE common coloraxis (common heat
distribution) so relative magnitudes and zero-crossings compare directly
across every joint in the lift.

Usage:
  python3 sandbox/lift_heatmap_grid.py
  python3 sandbox/lift_heatmap_grid.py --lift set_0014_lift_01 --channels clean23
  python3 sandbox/lift_heatmap_grid.py --lift set_0014_lift_01 --channels all39

Outputs:
  - Quantitative summary table to stdout (including 10x10 binning fidelity)
  - Interactive Plotly HTML: sandbox/lift_heatmap_grid.html (opened in browser)
"""

from __future__ import annotations

import argparse
import math
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from wearlab.biomech.pljke import (
    CLEAN_23_CHANNELS_LT,
    PHASE_BOUNDS,
    PHASE_NAMES,
    load_pljke_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PLJKE_DIR = REPO_ROOT / "dataset" / "pljke"
SANDBOX_DIR = REPO_ROOT / "sandbox"

PHASE_LABELS = {
    "first_pull": "First Pull",
    "second_pull": "2nd Pull",
    "clean": "Clean",
    "jerk_split": "Jerk Split",
    "jerk_recovery": "Jerk Recovery",
}

# Soft pastel diverging heatscale aligned with sandbox/RULES.md
# Negative (blue/sky) -> 0 (soft ivory) -> Positive (peach/coral)
PASTEL_DIVERGING_SCALE = [
    [0.00, "#3A72B8"],  # deep sky
    [0.25, "#A2CFFE"],  # pastel sky
    [0.50, "#FAFAF8"],  # neutral ivory (0 deg)
    [0.75, "#FBD1A2"],  # pastel peach
    [1.00, "#D95F76"],  # deep coral
]


def short_channel_label(ch: str) -> str:
    """Compact human-readable subplot title from PL-JKE channel name."""
    s = ch.removesuffix("_deg")
    s = (
        s.replace("flexion_extension", "Flex/Ext")
        .replace("abduction_adduction", "Abd/Add")
        .replace("axial_rotation", "AxRot")
        .replace("mid_back", "Mid-Back")
        .replace("lead_", "Lead ")
        .replace("trail_", "Trail ")
        .replace("_", " ")
    )
    return " ".join(w.capitalize() if w.islower() else w for w in s.split())


def phase_for_index(idx_1000: int) -> str:
    """Map a 0..999 sample index to its human-readable phase label."""
    for i, name in enumerate(PHASE_NAMES):
        if PHASE_BOUNDS[i] <= idx_1000 < PHASE_BOUNDS[i + 1]:
            return PHASE_LABELS[name]
    return PHASE_LABELS[PHASE_NAMES[-1]]


def to_10x10(sig_1000: np.ndarray) -> np.ndarray:
    """Downsample 1000-pt signal via 10-pt block mean (1%/cell) -> (10, 10)."""
    return sig_1000.reshape(100, 10).mean(axis=1).reshape(10, 10)


def to_25x40(sig_1000: np.ndarray) -> np.ndarray:
    """Exact 1000-pt reshape (zero downsampling) -> (25, 40)."""
    return sig_1000.reshape(25, 40)


def build_hover_grid_10x10() -> np.ndarray:
    """Return (10, 10) array of metadata strings (pct range + phase) for hover."""
    grid = np.empty((10, 10), dtype=object)
    for r in range(10):
        for c in range(10):
            pct_start = r * 10 + c
            mid_idx = pct_start * 10 + 5
            ph = phase_for_index(mid_idx)
            grid[r, c] = f"{pct_start}–{pct_start + 1}% ({ph})"
    return grid


def build_hover_grid_25x40() -> np.ndarray:
    """Return (25, 40) array of metadata strings (pct + phase) for hover."""
    grid = np.empty((25, 40), dtype=object)
    for r in range(25):
        for c in range(40):
            idx = r * 40 + c
            ph = phase_for_index(idx)
            grid[r, c] = f"{idx / 10.0:.1f}% ({ph})"
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a 10x10 common-scale heatmap grid for a single lift."
    )
    parser.add_argument(
        "--lift",
        type=str,
        default="set_0014_lift_01",
        help="Lift key from dataset/pljke/index.csv (default: set_0014_lift_01)",
    )
    parser.add_argument(
        "--channels",
        choices=["clean23", "all39"],
        default="clean23",
        help="Channel subset to plot (default: clean23)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the generated HTML in a browser.",
    )
    args = parser.parse_args()

    index_df, stack, metadata = load_pljke_dataset(PLJKE_DIR)
    all_channels = metadata["channels_all_39"]
    lift_keys = index_df["lift_key"].tolist()
    if args.lift not in lift_keys:
        raise SystemExit(
            f"Lift '{args.lift}' not found. Example valid keys: {lift_keys[:5]}"
        )

    lift_pos = lift_keys.index(args.lift)
    meta = index_df.iloc[lift_pos]
    lift_arr = stack[lift_pos]  # shape (1000, 39)

    selected_channels = (
        list(CLEAN_23_CHANNELS_LT) if args.channels == "clean23" else list(all_channels)
    )
    ch_to_idx = {c: i for i, c in enumerate(all_channels)}
    sel_idxs = [ch_to_idx[c] for c in selected_channels]
    X = lift_arr[:, sel_idxs]  # shape (1000, C)
    n_ch = len(selected_channels)

    # Precompute 10x10 and 25x40 matrices for every channel
    mats_10 = np.stack([to_10x10(X[:, i]) for i in range(n_ch)], axis=0)  # (C, 10, 10)
    mats_25 = np.stack([to_25x40(X[:, i]) for i in range(n_ch)], axis=0)  # (C, 25, 40)

    # Common heat distribution bounds across ALL selected joint angles of the lift
    g_min = float(np.nanmin(mats_10))
    g_max = float(np.nanmax(mats_10))
    g_abs = float(max(abs(g_min), abs(g_max)))

    # Also compute per-channel z-scored 10x10 matrices (shared [-3, +3] scale)
    ch_means = np.mean(X, axis=0, keepdims=True)
    ch_stds = np.std(X, axis=0, keepdims=True)
    ch_stds_safe = np.where(ch_stds < 1e-6, 1.0, ch_stds)
    X_z = (X - ch_means) / ch_stds_safe
    mats_10_z = np.stack([to_10x10(X_z[:, i]) for i in range(n_ch)], axis=0)

    # --- Terminal Quantitative Summary ---
    print("=" * 92)
    print(
        f"SINGLE-LIFT 10x10 HEATMAP GRID | {meta['lift_key']} | "
        f"{meta['participant_id']} ({meta['name']}) | Grade {meta['athlete_grade']} | "
        f"{meta['load_kg']:.0f} kg | Lead={meta['split_lead_leg']}"
    )
    print("=" * 92)
    print(
        f"Channels: {n_ch} ({args.channels}) | Signal: 1000 pts -> 10x10 (10-pt bin mean, 1%/cell)"
    )
    print(
        f"Common Heat Scale (deg): min={g_min:+.2f}°, max={g_max:+.2f}°, "
        f"symmetric=±{g_abs:.2f}°"
    )
    print("-" * 92)
    print(
        f"{'Joint Angle':<26} {'Min(°)':>8} {'Max(°)':>8} {'Mean(°)':>8} "
        f"{'Std(°)':>8} {'Range(°)':>9} {'10x10 RMSE(°)':>14}"
    )
    print("-" * 92)
    rmses = []
    for i, ch in enumerate(selected_channels):
        sig = X[:, i]
        # Reconstruct piecewise-constant 1000-pt signal from 10x10 mean bins
        recon = np.repeat(mats_10[i].reshape(100), 10)
        rmse = float(np.sqrt(np.mean((sig - recon) ** 2)))
        rmses.append(rmse)
        print(
            f"{short_channel_label(ch):<26} {sig.min():8.2f} {sig.max():8.2f} "
            f"{sig.mean():8.2f} {sig.std():8.2f} {(sig.max() - sig.min()):9.2f} "
            f"{rmse:14.3f}"
        )
    print("-" * 92)
    print(f"Mean 10x10 binning RMSE across {n_ch} channels: {np.mean(rmses):.3f}°")
    print("=" * 92)

    # --- Build Interactive Plotly Subplot Grid ---
    n_cols = 6 if n_ch <= 24 else 8
    n_rows = math.ceil(n_ch / n_cols)

    titles = [short_channel_label(ch) for ch in selected_channels]
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=titles,
        horizontal_spacing=0.032,
        vertical_spacing=0.075 if n_rows <= 4 else 0.055,
    )

    hover_10 = build_hover_grid_10x10()
    hover_25 = build_hover_grid_25x40()
    y_labels_10 = [f"{r * 10}%" for r in range(10)]
    x_labels_10 = [f"+{c}%" for c in range(10)]
    y_labels_25 = [f"{r * 4}%" for r in range(25)]
    x_labels_25 = [f"+{c / 10:.1f}%" for c in range(40)]

    for i, ch in enumerate(selected_channels):
        r = i // n_cols + 1
        c = i % n_cols + 1
        label = short_channel_label(ch)

        fig.add_trace(
            go.Heatmap(
                z=mats_10[i],
                x=x_labels_10,
                y=y_labels_10,
                customdata=hover_10,
                coloraxis="coloraxis",
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "Progress: %{customdata}<br>"
                    "Value: %{z:.2f}<extra></extra>"
                ),
            ),
            row=r,
            col=c,
        )

    # Clean square-ish aspect & top-to-bottom time flow (0% at top, 100% at bottom)
    for i in range(n_ch):
        r = i // n_cols + 1
        c = i % n_cols + 1
        show_y = c == 1
        show_x = r == n_rows
        fig.update_yaxes(
            autorange="reversed",
            showticklabels=show_y,
            tickfont=dict(size=9, color="#5A6475"),
            showgrid=False,
            zeroline=False,
            row=r,
            col=c,
        )
        fig.update_xaxes(
            showticklabels=show_x,
            tickfont=dict(size=9, color="#5A6475"),
            tickangle=0,
            showgrid=False,
            zeroline=False,
            row=r,
            col=c,
        )

    # Style subplot titles
    for ann in fig.layout.annotations:
        ann.font = dict(size=11, color="#2D3748", family="Inter, system-ui, sans-serif")

    # Interactive toggles: Resolution & Common Color Scale
    buttons = [
        dict(
            label="10×10 Grid · Common ±Max (°)",
            method="update",
            args=[
                {
                    "z": [mats_10[i] for i in range(n_ch)],
                    "x": [x_labels_10] * n_ch,
                    "y": [y_labels_10] * n_ch,
                    "customdata": [hover_10] * n_ch,
                },
                {
                    "coloraxis.cmin": -g_abs,
                    "coloraxis.cmax": g_abs,
                    "coloraxis.colorbar.title.text": "Angle (°)",
                },
            ],
        ),
        dict(
            label="10×10 Grid · Common Min–Max (°)",
            method="update",
            args=[
                {
                    "z": [mats_10[i] for i in range(n_ch)],
                    "x": [x_labels_10] * n_ch,
                    "y": [y_labels_10] * n_ch,
                    "customdata": [hover_10] * n_ch,
                },
                {
                    "coloraxis.cmin": g_min,
                    "coloraxis.cmax": g_max,
                    "coloraxis.colorbar.title.text": "Angle (°)",
                },
            ],
        ),
        dict(
            label="10×10 Grid · Per-Joint Z-Score (±3σ)",
            method="update",
            args=[
                {
                    "z": [mats_10_z[i] for i in range(n_ch)],
                    "x": [x_labels_10] * n_ch,
                    "y": [y_labels_10] * n_ch,
                    "customdata": [hover_10] * n_ch,
                },
                {
                    "coloraxis.cmin": -3.0,
                    "coloraxis.cmax": 3.0,
                    "coloraxis.colorbar.title.text": "Z-Score (σ)",
                },
            ],
        ),
        dict(
            label="25×40 Full 1000-pt · Common ±Max (°)",
            method="update",
            args=[
                {
                    "z": [mats_25[i] for i in range(n_ch)],
                    "x": [x_labels_25] * n_ch,
                    "y": [y_labels_25] * n_ch,
                    "customdata": [hover_25] * n_ch,
                },
                {
                    "coloraxis.cmin": -g_abs,
                    "coloraxis.cmax": g_abs,
                    "coloraxis.colorbar.title.text": "Angle (°)",
                },
            ],
        ),
    ]

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Single-Lift Joint-Angle Heatmap Grid (10×10 Matrix)</b> — "
                f"{meta['lift_key']} · {meta['participant_id']} ({meta['name']}) · "
                f"Grade {meta['athlete_grade']} · {meta['load_kg']:.0f} kg<br>"
                "<span style='font-size:12px;color:#5A6475'>"
                "Rows = lift progress deciles (0% top → 100% bottom) · "
                "Cols = +0%..+9% within decile · Shared common heat distribution across all subplots"
                "</span>"
            ),
            x=0.02,
            y=0.97,
            font=dict(size=16, color="#1A202C", family="Inter, system-ui, sans-serif"),
        ),
        coloraxis=dict(
            colorscale=PASTEL_DIVERGING_SCALE,
            cmin=-g_abs,
            cmax=g_abs,
            colorbar=dict(
                title=dict(text="Angle (°)", font=dict(size=12, color="#2D3748")),
                thickness=16,
                len=0.82,
                x=1.01,
                tickfont=dict(size=10, color="#4A5568"),
                outlinewidth=0,
            ),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.02,
                y=1.075,
                xanchor="left",
                yanchor="top",
                bgcolor="#F1F5F9",
                bordercolor="#CBD5E1",
                borderwidth=1,
                font=dict(size=11, color="#2D3748"),
                buttons=buttons,
            )
        ],
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        height=230 * n_rows + 170,
        width=1420,
        margin=dict(l=55, r=90, t=145, b=45),
    )

    out_path = SANDBOX_DIR / "lift_heatmap_grid.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"Saved interactive heatmap grid -> {out_path}")

    if not args.no_browser:
        webbrowser.open(out_path.as_uri())


if __name__ == "__main__":
    main()
