#!/usr/bin/env python3
"""
Grade A vs. B vs. C Group Mean & Z-Deviation 175x240 Super-Matrix
=================================================================
Builds a 2x3 side-by-side 175x240 multimodal super-matrix dashboard on
offset-free, sign-canonicalized kinematics (20 kg controlled cohort by default
to avoid bar-load confounding):

  Top Row — Group Archetype Means (global fixed [-1, +1] scale):
    1. Grade A Mean (mu_A)  — Reference archetype
    2. Grade B Mean (mu_B)  — Intermediate archetype
    3. Grade C Mean (mu_C)  — Novice archetype

  Bottom Row — Pixel-Exact Deviation from Grade A ([-1, +1] normalized):
    4. Grade B - Grade A · Z-Deviation: (mu_B - mu_A) / (sigma_A + eps)   [±3σ -> ±1]
    5. Grade C - Grade A · Z-Deviation: (mu_C - mu_A) / (sigma_A + eps)   [±3σ -> ±1]
    6. Grade C - Grade A · Cohen's d:   (mu_C - mu_A) / sigma_pooled      [±2d -> ±1]

  Interactive Toggles:
    - Signal Mode:  Start-Centered Angle (theta - theta_0) | Angular Velocity (dtheta/dt)
    - Channel Mask: All 39 + Tokens | Clean 23 + Tokens | Flex/Ext 13 + Tokens
    - Palette:      4 zero-centered diverging color schemes (Blue-White-Coral default)

Usage:
  python3 sandbox/grade_deviation_supermatrix.py
  python3 sandbox/grade_deviation_supermatrix.py --all-loads

Outputs:
  - Top-10 (Joint, Axis, Phase) Grade C vs. A deviation hotspots to stdout
  - Interactive HTML: sandbox/grade_deviation_supermatrix.html (opened in browser)
"""

from __future__ import annotations

import argparse
import math
import sys
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SANDBOX_DIR = Path(__file__).resolve().parent
if str(SANDBOX_DIR) not in sys.path:
    sys.path.insert(0, str(SANDBOX_DIR))

from lift_supermatrix import (  # noqa: E402
    BLOCK_C,
    BLOCK_R,
    COLORSCALES,
    DEFAULT_COLORSCALE_NAME,
    GRID_C,
    GRID_R,
    PLJKE_DIR,
    ROW_SPEC,
    SUPER_C,
    SUPER_R,
    build_supermatrix,
    build_token_blocks,
    phase_for_idx,
    short_label,
)
from wearlab.biomech.pljke import (  # noqa: E402
    CLEAN_23_CHANNELS_LT,
    PHASE_BOUNDS,
    PHASE_NAMES,
    apply_shape_sign_fix,
    compute_physical_velocity,
    load_pljke_dataset,
)

PHASE_LABELS = {
    "first_pull": "First Pull",
    "second_pull": "2nd Pull",
    "clean": "Clean",
    "jerk_split": "Jerk Split",
    "jerk_recovery": "Jerk Recovery",
}

Z_CLIP = 3.0  # ±3 sigma -> ±1.0
D_CLIP = 2.0  # ±2 Cohen's d -> ±1.0
EPS_SIGMA = 1e-3


def build_group_token_stack(df_sub: pd.DataFrame) -> np.ndarray:
    """Stack the 3 (25, 40) token blocks across all lifts in df_sub -> (N, 3, 25, 40)."""
    blocks = []
    for _, row in df_sub.iterrows():
        (b1, b2, b3), _, _ = build_token_blocks(row)
        blocks.append(np.stack([b1, b2, b3], axis=0))
    return np.stack(blocks, axis=0)  # (N, 3, 25, 40)


def tile_group_matrix(
    kin_1000x39: np.ndarray,
    tok_3x25x40: np.ndarray,
    ch_to_idx: dict[str, int],
    scale: float,
    active_set: set[str],
    clip_val: float = 1.0,
) -> np.ndarray:
    """Tile a (1000, 39) kinematic map + (3, 25, 40) token map into (175, 240) in [-1, +1]."""
    mat = np.full((SUPER_R, SUPER_C), np.nan, dtype=np.float32)
    for br, (_, row_chs) in enumerate(ROW_SPEC):
        for bc, ch in enumerate(row_chs):
            if ch is None or ch not in active_set:
                continue
            r0, r1 = br * BLOCK_R, (br + 1) * BLOCK_R
            c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
            block = kin_1000x39[:, ch_to_idx[ch]].reshape(BLOCK_R, BLOCK_C)
            mat[r0:r1, c0:c1] = np.clip(block / scale, -clip_val, clip_val)

    r0, r1 = 6 * BLOCK_R, 7 * BLOCK_R
    for idx_tok, bc in enumerate([3, 4, 5]):
        c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
        mat[r0:r1, c0:c1] = np.clip(tok_3x25x40[idx_tok], -clip_val, clip_val)
    return mat


def build_hover_template_grid(
    all_channels: list[str],
    ch_to_idx: dict[str, int],
    clean23_set: set[str],
) -> np.ndarray:
    """Static (175, 240) anatomical & phase coordinate labels for hover tooltips."""
    local_time = np.empty((BLOCK_R, BLOCK_C), dtype=object)
    for lr in range(BLOCK_R):
        for lc in range(BLOCK_C):
            idx = lr * BLOCK_C + lc
            local_time[lr, lc] = f"{idx / 10.0:.1f}% ({phase_for_idx(idx)})"

    cdata = np.full((SUPER_R, SUPER_C), "", dtype=object)
    for br, (_, row_chs) in enumerate(ROW_SPEC):
        for bc, ch in enumerate(row_chs):
            if ch is None:
                continue
            r0, r1 = br * BLOCK_R, (br + 1) * BLOCK_R
            c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
            side = "Central" if br == 6 else ("Primary (Lead)" if bc < 3 else "Secondary (Trail)")
            tag = "Clean-23" if ch in clean23_set else "Minor-16"
            lbl = short_label(ch)
            for lr in range(BLOCK_R):
                for lc in range(BLOCK_C):
                    cdata[r0 + lr, c0 + lc] = f"<b>{lbl}</b> · {side} [{tag}]<br>Progress: {local_time[lr, lc]}"

    # Token block labels (Row 6, Cols 3, 4, 5)
    r0, r1 = 6 * BLOCK_R, 7 * BLOCK_R
    for lr in range(BLOCK_R):
        for lc in range(BLOCK_C):
            idx = lr * BLOCK_C + lc
            cdata[r0 + lr, 3 * BLOCK_C + lc] = (
                f"<b>Token · Phase Stretch s(t)</b><br>Progress: {idx / 10.0:.1f}% ({phase_for_idx(idx)})"
            )
    dur_names = ["First Pull", "2nd Pull", "Clean", "Jerk Split", "Jerk Recovery"]
    for i, dname in enumerate(dur_names):
        cdata[r0 + i * 4 : r0 + (i + 1) * 4, 4 * BLOCK_C : 5 * BLOCK_C] = f"<b>Token · Duration ({dname})</b>"
    cdata[r0 + 20 : r0 + 25, 4 * BLOCK_C : 4 * BLOCK_C + 20] = "<b>Token · Overall Tempo</b>"
    cdata[r0 + 20 : r0 + 25, 4 * BLOCK_C + 20 : 5 * BLOCK_C] = "<b>Token · Total Warp</b>"

    meta_names = [
        ("Sex", "Split Lead Leg"),
        ("Age", "Height"),
        ("Body Mass", "BMI"),
        ("Experience", "Best C&J"),
        ("Bar Load", "Rel Load (Load/BW)"),
    ]
    for tr, (left_lbl, right_lbl) in enumerate(meta_names):
        cdata[r0 + tr * 5 : r0 + (tr + 1) * 5, 5 * BLOCK_C : 5 * BLOCK_C + 20] = f"<b>Meta · {left_lbl}</b>"
        cdata[r0 + tr * 5 : r0 + (tr + 1) * 5, 5 * BLOCK_C + 20 : 6 * BLOCK_C] = f"<b>Meta · {right_lbl}</b>"

    return cdata


def compute_signal_panels(
    sig_stack: np.ndarray,
    tok_stack: np.ndarray,
    grades: np.ndarray,
    ch_to_idx: dict[str, int],
    active_sets: dict[str, set[str]],
    scale_kin: float,
) -> tuple[dict[str, list[np.ndarray]], np.ndarray, np.ndarray]:
    """
    Compute the 6 (175, 240) panels for each channel mask mode:
      [mu_A, mu_B, mu_C, Z(B-A), Z(C-A), Cohen_d(C-A)]
    Also returns raw (1000, 39) Z_CA and d_CA for hotspot ranking.
    """
    mA = grades == "A"
    mB = grades == "B"
    mC = grades == "C"

    mu_A = np.mean(sig_stack[mA], axis=0)
    mu_B = np.mean(sig_stack[mB], axis=0)
    mu_C = np.mean(sig_stack[mC], axis=0)
    sd_A = np.std(sig_stack[mA], axis=0, ddof=1)
    sd_C = np.std(sig_stack[mC], axis=0, ddof=1)
    sd_pool_AC = np.sqrt(0.5 * (sd_A**2 + sd_C**2))

    # Avoid blowing up at t=0 where start-centered angle has sd_A == 0
    floor_sd = np.maximum(np.percentile(sd_A, 10), 1.0)
    z_BA = (mu_B - mu_A) / np.maximum(sd_A, floor_sd)
    z_CA = (mu_C - mu_A) / np.maximum(sd_A, floor_sd)
    d_CA = (mu_C - mu_A) / np.maximum(sd_pool_AC, floor_sd)

    # Token block group means & deviations
    t_muA = np.mean(tok_stack[mA], axis=0)
    t_muB = np.mean(tok_stack[mB], axis=0)
    t_muC = np.mean(tok_stack[mC], axis=0)
    t_sdA = np.maximum(np.std(tok_stack[mA], axis=0, ddof=1), 0.15)
    t_sdC = np.maximum(np.std(tok_stack[mC], axis=0, ddof=1), 0.15)
    t_sdPool = np.sqrt(0.5 * (t_sdA**2 + t_sdC**2))

    t_zBA = (t_muB - t_muA) / t_sdA / Z_CLIP
    t_zCA = (t_muC - t_muA) / t_sdA / Z_CLIP
    t_dCA = (t_muC - t_muA) / t_sdPool / D_CLIP

    panels_by_mask: dict[str, list[np.ndarray]] = {}
    for mname, aset in active_sets.items():
        panels_by_mask[mname] = [
            tile_group_matrix(mu_A, t_muA, ch_to_idx, scale_kin, aset),
            tile_group_matrix(mu_B, t_muB, ch_to_idx, scale_kin, aset),
            tile_group_matrix(mu_C, t_muC, ch_to_idx, scale_kin, aset),
            tile_group_matrix(z_BA, t_zBA, ch_to_idx, Z_CLIP, aset),
            tile_group_matrix(z_CA, t_zCA, ch_to_idx, Z_CLIP, aset),
            tile_group_matrix(d_CA, t_dCA, ch_to_idx, D_CLIP, aset),
        ]

    return panels_by_mask, z_CA, d_CA


def print_top_hotspots(
    label: str,
    z_CA: np.ndarray,
    d_CA: np.ndarray,
    channels: list[str],
    ch_to_idx: dict[str, int],
    top_k: int = 10,
) -> None:
    """Rank (Channel, Phase) pairs by mean |Cohen's d| for Grade C vs. A."""
    rows = []
    for ch in channels:
        ci = ch_to_idx[ch]
        for p_i, pname in enumerate(PHASE_NAMES):
            b0, b1 = PHASE_BOUNDS[p_i], PHASE_BOUNDS[p_i + 1]
            d_seg = d_CA[b0:b1, ci]
            z_seg = z_CA[b0:b1, ci]
            mean_d = float(np.mean(d_seg))
            abs_d = float(np.mean(np.abs(d_seg)))
            peak_d = float(d_seg[np.argmax(np.abs(d_seg))])
            mean_z = float(np.mean(z_seg))
            rows.append((abs_d, short_label(ch), PHASE_LABELS[pname], mean_d, peak_d, mean_z))

    rows.sort(key=lambda x: x[0], reverse=True)
    print(f"Top-{top_k} Grade C vs. Grade A Hotspots — {label} (Clean-23 DOFs):")
    print(f"  {'Rank':<5} {'Joint Axis':<14} {'Phase':<15} {'Mean |d|':>9} {'Signed d':>10} {'Peak d':>9} {'Mean Z':>9}")
    print("  " + "-" * 76)
    for rk, (abs_d, ch_lbl, ph_lbl, mean_d, peak_d, mean_z) in enumerate(rows[:top_k], 1):
        print(f"  {rk:<5d} {ch_lbl:<14} {ph_lbl:<15} {abs_d:9.3f} {mean_d:+10.3f} {peak_d:+9.3f} {mean_z:+9.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grade A vs B vs C Group Mean & Z-Deviation 175x240 Super-Matrix."
    )
    parser.add_argument(
        "--all-loads",
        action="store_true",
        help="Include all bar loads (20/30/40 kg). Default: 20 kg controlled cohort.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the generated HTML in a browser.",
    )
    args = parser.parse_args()

    index_df, stack_raw, metadata = load_pljke_dataset(PLJKE_DIR)
    all_channels: list[str] = metadata["channels_all_39"]
    ch_to_idx = {c: i for i, c in enumerate(all_channels)}
    clean23_list = list(CLEAN_23_CHANNELS_LT)
    clean23_set = set(clean23_list)
    all39_set = set(all_channels)
    flex13_set = {c for c in all_channels if "flexion_extension" in c}

    # Filter to 20 kg controlled cohort by default so load does not confound skill grade
    if not args.all_loads:
        mask_keep = (index_df["load_kg"] == 20.0).to_numpy()
        cohort_label = "20 kg Controlled Cohort"
    else:
        mask_keep = np.ones(len(index_df), dtype=bool)
        cohort_label = "All Loads (20–40 kg)"

    df = index_df.loc[mask_keep].reset_index(drop=True)
    stack = stack_raw[mask_keep]
    grades = df["athlete_grade"].to_numpy()

    # 1. Canonicalize shape sign across athletes
    stack_fixed, n_flips = apply_shape_sign_fix(stack, all_channels)

    # 2. Start-centered angle: theta(t) - theta(0) (removes static IMU mounting offset)
    ang_centered = stack_fixed - stack_fixed[:, 0:1, :]

    # 3. Physical angular velocity (deg/s) using true phase durations
    t_cols = [f"T_{p}" for p in PHASE_NAMES]
    t_raw_mat = df[t_cols].to_numpy(dtype=np.float64)
    vel_stack = compute_physical_velocity(stack_fixed, t_raw_mat, fs_hz=100.0, smooth_sigma=2.0)

    # Global fixed buffered scales (99.5th percentile + 15% buffer so outliers don't compress detail)
    ang_scale = float(math.ceil((np.percentile(np.abs(ang_centered), 99.5) * 1.15) / 10.0) * 10.0)
    vel_scale = float(math.ceil((np.percentile(np.abs(vel_stack), 99.5) * 1.15) / 25.0) * 25.0)

    tok_stack = build_group_token_stack(df)
    active_sets = {
        "All 39 + Tokens": all39_set,
        "Clean 23 + Tokens": clean23_set,
        "Flex/Ext 13 + Tokens": flex13_set,
    }

    ang_panels, z_CA_ang, d_CA_ang = compute_signal_panels(
        ang_centered, tok_stack, grades, ch_to_idx, active_sets, ang_scale
    )
    vel_panels, z_CA_vel, d_CA_vel = compute_signal_panels(
        vel_stack, tok_stack, grades, ch_to_idx, active_sets, vel_scale
    )

    nA, nB, nC = int((grades == "A").sum()), int((grades == "B").sum()), int((grades == "C").sum())
    pA = df.loc[grades == "A", "participant_id"].nunique()
    pB = df.loc[grades == "B", "participant_id"].nunique()
    pC = df.loc[grades == "C", "participant_id"].nunique()

    # --- Terminal Quantitative Summary ---
    print("=" * 94)
    print(f"GRADE A vs. B vs. C SUPER-MATRIX DEVIATION ANALYSIS | {cohort_label} (N={len(df)})")
    print("=" * 94)
    print(
        f"Cohort counts:    Grade A: {nA} lifts ({pA} athletes) | "
        f"Grade B: {nB} lifts ({pB} athletes) | Grade C: {nC} lifts ({pC} athletes)"
    )
    print(
        f"Preprocessing:    Shape sign-fix ({n_flips} flips) -> "
        f"Start-Centered Angle (scale ±{ang_scale:.0f}°) & Velocity (scale ±{vel_scale:.0f}°/s)"
    )
    print(
        f"Deviation scales: Z-Deviation clipped ±{Z_CLIP:.0f}σ -> [-1, +1] | "
        f"Cohen's d clipped ±{D_CLIP:.0f} -> [-1, +1]"
    )
    print("-" * 94)
    print_top_hotspots("Start-Centered Angle (θ - θ₀)", z_CA_ang, d_CA_ang, clean23_list, ch_to_idx)
    print("-" * 94)
    print_top_hotspots("Angular Velocity (dθ/dt)", z_CA_vel, d_CA_vel, clean23_list, ch_to_idx)
    print("=" * 94)

    # --- Build 2x3 Interactive Plotly Dashboard ---
    panel_titles = [
        f"<b>Grade A Mean (μ_A)</b> · n={nA} ({pA} ath)",
        f"<b>Grade B Mean (μ_B)</b> · n={nB} ({pB} ath)",
        f"<b>Grade C Mean (μ_C)</b> · n={nC} ({pC} ath)",
        f"<b>Grade B − Grade A · Z-Deviation</b> (±{Z_CLIP:.0f}σ)",
        f"<b>Grade C − Grade A · Z-Deviation</b> (±{Z_CLIP:.0f}σ)",
        f"<b>Grade C − Grade A · Cohen's d</b> (±{D_CLIP:.0f}d)",
    ]

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=panel_titles,
        horizontal_spacing=0.045,
        vertical_spacing=0.12,
    )

    cdata = build_hover_template_grid(all_channels, ch_to_idx, clean23_set)
    col_centers = [bc * BLOCK_C + BLOCK_C / 2.0 - 0.5 for bc in range(GRID_C)]
    col_labels = ["P·F/E", "P·A/A", "P·Rot", "S·F/E", "S·A/A", "S·Rot"]
    row_centers = [br * BLOCK_R + BLOCK_R / 2.0 - 0.5 for br in range(GRID_R)]
    row_labels = [name.replace(" / Tokens", "/Tok") for name, _ in ROW_SPEC]

    default_panels = ang_panels["Clean 23 + Tokens"]
    for idx in range(6):
        r = idx // 3 + 1
        c = idx % 3 + 1
        unit_lbl = "Norm [-1, +1]" if r == 1 else ("Norm Z (×3σ)" if idx < 5 else "Norm d (×2)")
        fig.add_trace(
            go.Heatmap(
                z=default_panels[idx],
                customdata=cdata,
                coloraxis="coloraxis",
                hoverongaps=False,
                hovertemplate=(
                    "%{customdata}<br>"
                    f"<b>{unit_lbl}: %{{z:+.3f}}</b><extra></extra>"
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
            showticklabels=(r == 2),
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=9.5, color="#334155"),
            row=r,
            col=c,
        )

    for ann in fig.layout.annotations:
        ann.font = dict(size=12, color="#1E293B", family="Inter, system-ui, sans-serif")

    # Combined Signal × Mask quick-switch buttons
    view_buttons = [
        dict(
            label="Angle (θ−θ₀) · Clean 23",
            method="restyle",
            args=[{"z": ang_panels["Clean 23 + Tokens"]}],
        ),
        dict(
            label="Angle (θ−θ₀) · All 39",
            method="restyle",
            args=[{"z": ang_panels["All 39 + Tokens"]}],
        ),
        dict(
            label="Velocity (dθ/dt) · Clean 23",
            method="restyle",
            args=[{"z": vel_panels["Clean 23 + Tokens"]}],
        ),
        dict(
            label="Velocity (dθ/dt) · All 39",
            method="restyle",
            args=[{"z": vel_panels["All 39 + Tokens"]}],
        ),
        dict(
            label="Velocity · Flex/Ext 13",
            method="restyle",
            args=[{"z": vel_panels["Flex/Ext 13 + Tokens"]}],
        ),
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
                f"<b>Grade A vs. B vs. C · 175×240 Group Mean & Deviation Super-Matrix</b> ({cohort_label})<br>"
                "<span style='font-size:12px;color:#64748B'>"
                f"Offset-free start-centered angle (±{ang_scale:.0f}°) & physical velocity (±{vel_scale:.0f}°/s) · "
                f"Top = Group Means · Bottom = Deviation from Grade A (Blue = lower than A, White = matches A, Red = higher than A)"
                "</span>"
            ),
            x=0.02,
            y=0.97,
            font=dict(size=15.5, color="#1E293B", family="Inter, system-ui, sans-serif"),
        ),
        coloraxis=dict(
            colorscale=COLORSCALES[DEFAULT_COLORSCALE_NAME],
            cmin=-1.0,
            cmax=1.0,
            cmid=0.0,
            colorbar=dict(
                title=dict(
                    text="Normalized<br>[-1, +1]<br>(Top: Mean<br>Bot: ±3σ/±2d)",
                    font=dict(size=11, color="#334155"),
                ),
                tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
                ticktext=["-1.0", "-0.5", "0.0 (Match A)", "+0.5", "+1.0"],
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
                buttons=view_buttons,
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
        width=1500,
        height=1050,
        margin=dict(l=85, r=115, t=155, b=50),
    )

    out_path = SANDBOX_DIR / "grade_deviation_supermatrix.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"Saved Grade A/B/C deviation super-matrix -> {out_path}")

    if not args.no_browser:
        webbrowser.open(out_path.as_uri())


if __name__ == "__main__":
    main()
