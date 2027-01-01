#!/usr/bin/env python3
"""
Multi-Lift 175x240 Multimodal Super-Matrix Comparison Gallery (2x3 Grid)
========================================================================
Displays 6 curated lifts side-by-side in a single shared-scale [-1, +1]
interactive Plotly figure so you can visually compare:
  Top Row (Grade A Consistency & Diversity):
    1. set_0014_lift_01 — P0008 (Grade A, M, R-lead, 20 kg) [Rep 1]
    2. set_0014_lift_02 — P0008 (Grade A, M, R-lead, 20 kg) [Rep 2 — same lifter]
    3. set_0049_lift_01 — P0018 (Grade A, F, L-lead, 20 kg) [Female / L-lead]
  Bottom Row (Load & Skill Contrast):
    4. set_0036_lift_01 — P0014 (Grade A, M, L-lead, 40 kg) [Heavy 40 kg]
    5. set_0032_lift_01 — P0002 (Grade B, M, L-lead, 20 kg) [Day 2 Grade B]
    6. set_0003_lift_01 — P0002 (Grade C, M, L-lead, 20 kg) [Day 1 Grade C]

Usage:
  python3 sandbox/lift_supermatrix_compare.py
  python3 sandbox/lift_supermatrix_compare.py --lifts set_0014_lift_01 set_0003_lift_01 ...

Outputs:
  - Pairwise super-matrix MAE & Cosine Similarity table to stdout
  - Interactive HTML: sandbox/lift_supermatrix_compare.html (opened in browser)
"""

from __future__ import annotations

import argparse
import math
import sys
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SANDBOX_DIR = Path(__file__).resolve().parent
REPO_ROOT = SANDBOX_DIR.parent
if str(SANDBOX_DIR) not in sys.path:
    sys.path.insert(0, str(SANDBOX_DIR))

from lift_supermatrix import (  # noqa: E402
    BLOCK_C,
    BLOCK_R,
    COLORSCALES,
    DEFAULT_COLORSCALE_NAME,
    GRID_C,
    GRID_R,
    LOWER_CORE_7,
    PLJKE_DIR,
    ROW_SPEC,
    STRETCH_SCALE,
    build_customdata,
    build_supermatrix,
    build_token_blocks,
)
from wearlab.biomech.pljke import CLEAN_23_CHANNELS_LT, load_pljke_dataset  # noqa: E402

DEFAULT_LIFTS = [
    ("set_0014_lift_01", "P0008 · Gr A · M · R · 20kg (Rep 1)"),
    ("set_0014_lift_02", "P0008 · Gr A · M · R · 20kg (Rep 2)"),
    ("set_0049_lift_01", "P0018 · Gr A · F · L · 20kg"),
    ("set_0036_lift_01", "P0014 · Gr A · M · L · 40kg (Heavy)"),
    ("set_0032_lift_01", "P0002 · Gr B · M · L · 20kg (Day 2)"),
    ("set_0003_lift_01", "P0002 · Gr C · M · L · 20kg (Day 1)"),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare multiple lifts side-by-side as 175x240 multimodal super-matrices."
    )
    parser.add_argument(
        "--lifts",
        nargs="+",
        default=None,
        help="Optional custom list of lift_keys to compare (default: 6 curated lifts).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the generated HTML in a browser.",
    )
    args = parser.parse_args()

    index_df, stack, metadata = load_pljke_dataset(PLJKE_DIR)
    all_channels: list[str] = metadata["channels_all_39"]
    ch_to_idx = {c: i for i, c in enumerate(all_channels)}
    clean23_set = set(CLEAN_23_CHANNELS_LT)
    all39_set = set(all_channels)
    flex13_set = {c for c in all_channels if "flexion_extension" in c}
    lift_keys = index_df["lift_key"].tolist()

    # Global fixed buffered scale across all 189 lifts
    g_abs = float(np.nanmax(np.abs(stack)))
    scale_deg = float(math.ceil((g_abs * 1.10) / 30.0) * 30.0)  # 540.0 deg

    if args.lifts:
        chosen = []
        for lk in args.lifts:
            if lk not in lift_keys:
                raise SystemExit(f"Lift '{lk}' not found in index.csv")
            m = index_df.iloc[lift_keys.index(lk)]
            lbl = (
                f"{m['participant_id']} · Gr {m['athlete_grade']} · {m['sex']} · "
                f"{m['split_lead_leg']} · {m['load_kg']:.0f}kg ({lk})"
            )
            chosen.append((lk, lbl))
    else:
        chosen = list(DEFAULT_LIFTS)

    n_lifts = len(chosen)
    n_cols = 3 if n_lifts >= 3 else n_lifts
    n_rows = math.ceil(n_lifts / n_cols)

    # Precompute all mask modes for each chosen lift
    modes = {
        "All 39 + Tokens": [],
        "Clean 23 + Tokens": [],
        "Flex/Ext 13 + Tokens": [],
        "Lower + Core 7 + Tokens": [],
        "Kinematics Only": [],
    }
    cdatas = []
    titles = []

    for lk, title in chosen:
        pos = lift_keys.index(lk)
        meta = index_df.iloc[pos]
        arr = stack[pos]
        t_blocks, t_cdata, _ = build_token_blocks(meta)
        cdatas.append(build_customdata(arr, ch_to_idx, clean23_set, t_cdata))
        titles.append(f"<b>{title}</b>")

        modes["All 39 + Tokens"].append(
            build_supermatrix(arr, ch_to_idx, scale_deg, all39_set, t_blocks, True)
        )
        modes["Clean 23 + Tokens"].append(
            build_supermatrix(arr, ch_to_idx, scale_deg, clean23_set, t_blocks, True)
        )
        modes["Flex/Ext 13 + Tokens"].append(
            build_supermatrix(arr, ch_to_idx, scale_deg, flex13_set, t_blocks, True)
        )
        modes["Lower + Core 7 + Tokens"].append(
            build_supermatrix(arr, ch_to_idx, scale_deg, LOWER_CORE_7, t_blocks, True)
        )
        modes["Kinematics Only"].append(
            build_supermatrix(arr, ch_to_idx, scale_deg, all39_set, t_blocks, False)
        )

    # --- Terminal Quantitative Comparison (Pairwise Cosine & MAE on Kinematics Only) ---
    print("=" * 94)
    print(
        f"MULTI-LIFT 175x240 SUPER-MATRIX COMPARISON ({n_lifts} lifts) | "
        f"Global Fixed Scale ±{scale_deg:.0f}° -> [-1, +1]"
    )
    print("=" * 94)
    kin_vecs = []
    for m in modes["Kinematics Only"]:
        v = m[np.isfinite(m)]
        kin_vecs.append(v)

    short_ids = [f"L{i+1}:{lk.split('_')[1]}_{lk.split('_')[3]}" for i, (lk, _) in enumerate(chosen)]
    header = f"{'Lift':<18}" + "".join(f"{sid:>12}" for sid in short_ids)
    print("Pairwise Kinematics Cosine Similarity (All 39 raw 1000-pt blocks):")
    print(header)
    print("-" * len(header))
    for i in range(n_lifts):
        row_str = f"{short_ids[i]:<18}"
        for j in range(n_lifts):
            vi, vj = kin_vecs[i], kin_vecs[j]
            cos = float(np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-12))
            row_str += f"{cos:12.3f}"
        print(row_str)
    print("=" * 94)

    # --- Build 2x3 Side-by-Side Shared-Coloraxis Plotly Figure ---
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=titles,
        horizontal_spacing=0.045,
        vertical_spacing=0.11,
    )

    col_centers = [bc * BLOCK_C + BLOCK_C / 2.0 - 0.5 for bc in range(GRID_C)]
    col_labels = ["P·F/E", "P·A/A", "P·Rot", "S·F/E", "S·A/A", "S·Rot"]
    row_centers = [br * BLOCK_R + BLOCK_R / 2.0 - 0.5 for br in range(GRID_R)]
    row_labels = [name.replace(" / Tokens", "/Tok") for name, _ in ROW_SPEC]

    for idx in range(n_lifts):
        r = idx // n_cols + 1
        c = idx % n_cols + 1
        fig.add_trace(
            go.Heatmap(
                z=modes["All 39 + Tokens"][idx],
                customdata=cdatas[idx],
                coloraxis="coloraxis",
                hoverongaps=False,
                hovertemplate=(
                    "%{customdata}<br>"
                    "<b>Norm [-1, +1]: %{z:+.3f}</b><extra></extra>"
                ),
            ),
            row=r,
            col=c,
        )

        fig.update_yaxes(
            tickvals=row_centers,
            ticktext=row_labels,
            showticklabels=(c == 1),
            autorange="reversed",
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=10, color="#1E293B"),
            row=r,
            col=c,
        )
        fig.update_xaxes(
            tickvals=col_centers,
            ticktext=col_labels,
            showticklabels=(r == n_rows),
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=9.5, color="#334155"),
            row=r,
            col=c,
        )

    for ann in fig.layout.annotations:
        ann.font = dict(size=12, color="#1E293B", family="Inter, system-ui, sans-serif")

    mask_buttons = [
        dict(
            label=mname,
            method="restyle",
            args=[{"z": mlist}],
        )
        for mname, mlist in modes.items()
    ]

    cmap_buttons = [
        dict(
            label=cname,
            method="relayout",
            args=[{"coloraxis.colorscale": cscale}],
        )
        for cname, cscale in COLORSCALES.items()
    ]

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Multi-Lift 175×240 Multimodal Super-Matrix Comparison ({n_lifts} Lifts)</b><br>"
                "<span style='font-size:12px;color:#64748B'>"
                f"Shared global fixed [-1, +1] scale (angles ±{scale_deg:.0f}°, stretch ±{STRETCH_SCALE}) · "
                "Row 7 right = Stretch s(t) | Durations & Tempo | Athlete/Load Meta Tokens"
                "</span>"
            ),
            x=0.02,
            y=0.97,
            font=dict(size=16, color="#1E293B", family="Inter, system-ui, sans-serif"),
        ),
        coloraxis=dict(
            colorscale=COLORSCALES[DEFAULT_COLORSCALE_NAME],
            cmin=-1.0,
            cmax=1.0,
            cmid=0.0,
            colorbar=dict(
                title=dict(
                    text=f"Normalized<br>[-1, +1]<br>(θ / {scale_deg:.0f}°)",
                    font=dict(size=11.5, color="#334155"),
                ),
                tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
                ticktext=[
                    f"-1.0 (-{scale_deg:.0f}°)",
                    f"-0.5 (-{scale_deg / 2:.0f}°)",
                    "0.0 (0°)",
                    f"+0.5 (+{scale_deg / 2:.0f}°)",
                    f"+1.0 (+{scale_deg:.0f}°)",
                ],
                thickness=16,
                len=0.84,
                x=1.01,
                tickfont=dict(size=10, color="#475569"),
                outlinewidth=0,
            ),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.02,
                y=1.08,
                xanchor="left",
                yanchor="top",
                bgcolor="#F8FAFC",
                bordercolor="#CBD5E1",
                borderwidth=1,
                font=dict(size=11, color="#334155"),
                buttons=mask_buttons,
            ),
            dict(
                type="dropdown",
                direction="down",
                x=0.99,
                y=1.08,
                xanchor="right",
                yanchor="top",
                bgcolor="#F8FAFC",
                bordercolor="#CBD5E1",
                borderwidth=1,
                font=dict(size=11, color="#334155"),
                buttons=cmap_buttons,
            ),
        ],
        plot_bgcolor="#E5E7EB",
        paper_bgcolor="#FFFFFF",
        width=1480,
        height=440 * n_rows + 180,
        margin=dict(l=85, r=115, t=155, b=50),
    )

    out_path = SANDBOX_DIR / "lift_supermatrix_compare.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"Saved multi-lift comparison gallery -> {out_path}")

    if not args.no_browser:
        webbrowser.open(out_path.as_uri())


if __name__ == "__main__":
    main()
