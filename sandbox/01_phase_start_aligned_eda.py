"""Start-aligned (unwarped) phase envelope EDA across all 20 Tier 1 sets.

Columns:
  1. Normalized Accel Vector Magnitude |a| / g  (mean across 26 IMU nodes)
  2. Gyro Vector Magnitude |ω| (deg/s)          (mean across 26 IMU nodes)

Rows (5 Clean & Jerk phases, start-aligned at t = 0 s, NO time warping):
  1. First Pull    (first_pull -> second_pull)
  2. Second Pull   (second_pull -> clean)
  3. Clean         (clean -> intermediate_rest)
  4. Jerk Split    (jerk_split -> jerk_recovery)
  5. Jerk Recovery (jerk_recovery -> overhead_hold)
"""

from __future__ import annotations

from pathlib import Path
import webbrowser

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import wearlab as wl

G_ACCEL = 9.80665

TARGET_PHASES = [
    ("first_pull", "second_pull", "1. First Pull"),
    ("second_pull", "clean", "2. Second Pull"),
    ("clean", "intermediate_rest", "3. Clean"),
    ("jerk_split", "jerk_recovery", "4. Jerk Split"),
    ("jerk_recovery", "overhead_hold", "5. Jerk Recovery"),
]

# Soft pastel palette: (fill_minmax_rgba, fill_iqr_rgba, line_hex)
PASTEL_ACCEL = [
    ("rgba(162, 207, 254, 0.28)", "rgba(162, 207, 254, 0.55)", "#4A90D9"),  # Sky
    ("rgba(152, 216, 200, 0.28)", "rgba(152, 216, 200, 0.55)", "#3AA68E"),  # Mint
    ("rgba(195, 177, 225, 0.28)", "rgba(195, 177, 225, 0.55)", "#7D63B8"),  # Lavender
    ("rgba(244, 165, 174, 0.28)", "rgba(244, 165, 174, 0.55)", "#D95F76"),  # Coral
    ("rgba(251, 209, 162, 0.30)", "rgba(251, 209, 162, 0.58)", "#D98A3C"),  # Peach
]

PASTEL_GYRO = [
    ("rgba(244, 165, 174, 0.26)", "rgba(244, 165, 174, 0.52)", "#D95F76"),  # Coral
    ("rgba(251, 209, 162, 0.28)", "rgba(251, 209, 162, 0.55)", "#D98A3C"),  # Peach
    ("rgba(162, 207, 254, 0.28)", "rgba(162, 207, 254, 0.55)", "#4A90D9"),  # Sky
    ("rgba(152, 216, 200, 0.28)", "rgba(152, 216, 200, 0.55)", "#3AA68E"),  # Mint
    ("rgba(195, 177, 225, 0.28)", "rgba(195, 177, 225, 0.55)", "#7D63B8"),  # Lavender
]


def stack_start_aligned(segments: list[np.ndarray]) -> np.ndarray:
    """Pad variable-length 1D segments with NaN on the right (start-aligned at t=0)."""
    max_len = max(len(s) for s in segments)
    mat = np.full((len(segments), max_len), np.nan, dtype=np.float64)
    for i, s in enumerate(segments):
        mat[i, : len(s)] = s
    return mat


def main() -> None:
    meta = wl.io.load_metadata()
    t1_sets = wl.io.list_sets(tier=1)
    pm_piv = meta.phase_markers.pivot_table(
        index=["set_id", "lift_id"], columns="marker_name", values="imu_idx", aggfunc="first"
    )

    phase_accel: dict[str, list[np.ndarray]] = {lbl: [] for _, _, lbl in TARGET_PHASES}
    phase_gyro: dict[str, list[np.ndarray]] = {lbl: [] for _, _, lbl in TARGET_PHASES}
    phase_durs: dict[str, list[float]] = {lbl: [] for _, _, lbl in TARGET_PHASES}

    for sid in t1_sets["set_id"]:
        rec = wl.io.load_set(sid)
        # Whole-body mean vector magnitude across all 26 IMU nodes
        acc_mag_g = wl.imu.vector_magnitude(rec.accel).mean(axis=1) / G_ACCEL  # (T,) in g
        gyr_mag = wl.imu.vector_magnitude(rec.gyro).mean(axis=1)               # (T,) in deg/s

        if sid not in pm_piv.index.get_level_values(0):
            continue
        sub = pm_piv.loc[sid]
        for _, row in sub.iterrows():
            for m0, m1, lbl in TARGET_PHASES:
                if m0 in row and m1 in row and pd.notna(row[m0]) and pd.notna(row[m1]):
                    i0, i1 = int(row[m0]), int(row[m1])
                    if 0 <= i0 < i1 <= rec.n_samples and (i1 - i0) >= 3:
                        phase_accel[lbl].append(acc_mag_g[i0:i1])
                        phase_gyro[lbl].append(gyr_mag[i0:i1])
                        phase_durs[lbl].append((i1 - i0) / rec.fs_hz)

    # Print quantitative phase-duration & amplitude summary
    summary_rows = []
    for _, _, lbl in TARGET_PHASES:
        d = np.array(phase_durs[lbl])
        a_peaks = np.array([s.max() for s in phase_accel[lbl]])
        g_peaks = np.array([s.max() for s in phase_gyro[lbl]])
        summary_rows.append(
            {
                "Phase": lbl,
                "N_lifts": len(d),
                "Dur_min_s": round(float(d.min()), 2),
                "Dur_med_s": round(float(np.median(d)), 2),
                "Dur_mean_s": round(float(d.mean()), 2),
                "Dur_max_s": round(float(d.max()), 2),
                "Dur_CV_%": round(float(100.0 * d.std() / d.mean()), 1),
                "Peak_|a|/g_med": round(float(np.median(a_peaks)), 2),
                "Peak_|ω|_med": round(float(np.median(g_peaks)), 1),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    print(f"\n=== Tier 1 Start-Aligned Phase Summary ({len(t1_sets)} sets, {t1_sets['participant_id'].nunique()} lifters) ===")
    print(summary_df.to_string(index=False))

    # Build 5 x 2 Plotly grid
    subplot_titles = []
    for _, _, lbl in TARGET_PHASES:
        subplot_titles.append(f"{lbl} — Normalized Accel |a|/g (26-node mean)")
        subplot_titles.append(f"{lbl} — Gyro Magnitude |ω| (26-node mean)")

    fig = make_subplots(
        rows=len(TARGET_PHASES),
        cols=2,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.07,
        vertical_spacing=0.07,
    )

    for r_idx, (_, _, lbl) in enumerate(TARGET_PHASES, start=1):
        med_dur = float(np.median(phase_durs[lbl]))

        for c_idx, (data_dict, palette, unit) in enumerate(
            [(phase_accel, PASTEL_ACCEL, "g"), (phase_gyro, PASTEL_GYRO, "deg/s")], start=1
        ):
            mat = stack_start_aligned(data_dict[lbl])
            t = np.arange(mat.shape[1]) / 100.0
            n_active = np.sum(~np.isnan(mat), axis=0)
            y_mean = np.nanmean(mat, axis=0)
            y_min = np.nanmin(mat, axis=0)
            y_max = np.nanmax(mat, axis=0)
            y_q25 = np.nanpercentile(mat, 25, axis=0)
            y_q75 = np.nanpercentile(mat, 75, axis=0)

            fill_mm, fill_iqr, line_col = palette[r_idx - 1]
            show_leg = (r_idx == 1 and c_idx == 1)

            # Min–Max outer envelope
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([t, t[::-1]]),
                    y=np.concatenate([y_max, y_min[::-1]]),
                    fill="toself",
                    fillcolor=fill_mm,
                    line=dict(color="rgba(0,0,0,0)"),
                    hoverinfo="skip",
                    name="Min–Max Envelope",
                    showlegend=show_leg,
                ),
                row=r_idx,
                col=c_idx,
            )

            # IQR (25–75%) inner envelope
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([t, t[::-1]]),
                    y=np.concatenate([y_q75, y_q25[::-1]]),
                    fill="toself",
                    fillcolor=fill_iqr,
                    line=dict(color="rgba(0,0,0,0)"),
                    hoverinfo="skip",
                    name="IQR (25–75%)",
                    showlegend=show_leg,
                ),
                row=r_idx,
                col=c_idx,
            )

            # Mean curve with informative hover
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=y_mean,
                    mode="lines",
                    line=dict(color=line_col, width=2.4),
                    customdata=np.column_stack([n_active, y_min, y_max]),
                    hovertemplate=(
                        f"t=%{{x:.2f}} s<br>Mean=%{{y:.2f}} {unit}"
                        f"<br>Min–Max=%{{customdata[1]:.2f}}–%{{customdata[2]:.2f}} {unit}"
                        "<br>Active lifts=%{customdata[0]:.0f}<extra></extra>"
                    ),
                    name="Mean",
                    showlegend=show_leg,
                ),
                row=r_idx,
                col=c_idx,
            )

            # Median phase end vertical line
            fig.add_vline(
                x=med_dur,
                line_width=1.4,
                line_dash="dash",
                line_color="#7A7A7A",
                annotation_text=f"med={med_dur:.2f}s",
                annotation_position="top right",
                annotation_font=dict(size=10, color="#555555"),
                row=r_idx,
                col=c_idx,
            )

            fig.update_yaxes(title_text=unit, row=r_idx, col=c_idx, gridcolor="rgba(0,0,0,0.06)")
            fig.update_xaxes(
                title_text="Time from Phase Start (s)" if r_idx == len(TARGET_PHASES) else "",
                row=r_idx,
                col=c_idx,
                gridcolor="rgba(0,0,0,0.06)",
            )

    fig.update_layout(
        title=dict(
            text="Tier 1 (20 Sets, 86 Lifts) — Start-Aligned Unwarped Phase Envelopes (Pastel)",
            x=0.5,
            font=dict(size=16, color="#333333"),
        ),
        height=1350,
        width=1300,
        template="plotly_white",
        paper_bgcolor="#FCFCFD",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=95, b=50, l=65, r=35),
    )

    out_html = Path("sandbox/01_phase_start_aligned_eda.html").resolve()
    fig.write_html(str(out_html), auto_open=False)
    print(f"\nSaved interactive Plotly HTML -> {out_html}")
    try:
        webbrowser.open(out_html.as_uri())
        print("Opened in default browser.")
    except Exception as exc:
        print(f"Could not auto-open browser ({exc}); open the HTML path above manually.")


if __name__ == "__main__":
    main()
