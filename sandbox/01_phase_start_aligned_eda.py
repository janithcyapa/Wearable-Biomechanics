"""Tier 1 (20 sets, 86 lifts) Start-Aligned Unwarped Phase Envelopes — 5 Phases x 6 Axes.

Layout:
  - Rows (5): First Pull, Second Pull, Clean, Jerk Split, Jerk Recovery (start-aligned at t = 0 s, NO time warping)
  - Columns (6): <SENSOR> AX, AY, AZ (m/s^2) | GX, GY, GZ (deg/s)
  - Top dropdown selector: switch instantly across all 26 IMU sensors
  - Each subplot: pastel Min–Max envelope + pastel IQR (25–75%) band + Mean curve + median duration line
"""

from __future__ import annotations

import json
from pathlib import Path
import webbrowser

import numpy as np
import pandas as pd

import wearlab as wl

TARGET_PHASES = [
    ("first_pull", "second_pull", "1. First Pull"),
    ("second_pull", "clean", "2. Second Pull"),
    ("clean", "intermediate_rest", "3. Clean"),
    ("jerk_split", "jerk_recovery", "4. Jerk Split"),
    ("jerk_recovery", "overhead_hold", "5. Jerk Recovery"),
]

AX_LABELS = ["AX", "AY", "AZ", "GX", "GY", "GZ"]
AX_UNITS = ["m/s²", "m/s²", "m/s²", "deg/s", "deg/s", "deg/s"]

# Soft pastel palette per column (AX, AY, AZ, GX, GY, GZ)
COL_PASTELS = [
    ("rgba(162, 207, 254, 0.28)", "rgba(162, 207, 254, 0.58)", "#4A90D9"),  # AX - Pastel Sky
    ("rgba(152, 216, 200, 0.28)", "rgba(152, 216, 200, 0.58)", "#3AA68E"),  # AY - Pastel Mint
    ("rgba(195, 177, 225, 0.28)", "rgba(195, 177, 225, 0.58)", "#7D63B8"),  # AZ - Pastel Lavender
    ("rgba(244, 165, 174, 0.26)", "rgba(244, 165, 174, 0.56)", "#D95F76"),  # GX - Pastel Coral
    ("rgba(251, 209, 162, 0.30)", "rgba(251, 209, 162, 0.60)", "#D98A3C"),  # GY - Pastel Peach
    ("rgba(181, 226, 250, 0.30)", "rgba(181, 226, 250, 0.60)", "#3D8EB9"),  # GZ - Pastel Ice
]


def stack_3d_start_aligned(segments: list[np.ndarray]) -> np.ndarray:
    """Stack list of (t_i, 26, 6) arrays into (N, max_T, 26, 6) padded with NaN on right."""
    max_len = max(s.shape[0] for s in segments)
    n_lifts = len(segments)
    n_sensors, n_ch = segments[0].shape[1], segments[0].shape[2]
    mat = np.full((n_lifts, max_len, n_sensors, n_ch), np.nan, dtype=np.float64)
    for i, s in enumerate(segments):
        mat[i, : s.shape[0], :, :] = s
    return mat


def main() -> None:
    meta = wl.io.load_metadata()
    t1_sets = wl.io.list_sets(tier=1)
    pm_piv = meta.phase_markers.pivot_table(
        index=["set_id", "lift_id"], columns="marker_name", values="imu_idx", aggfunc="first"
    )

    phase_segs: dict[str, list[np.ndarray]] = {lbl: [] for _, _, lbl in TARGET_PHASES}
    phase_durs: dict[str, list[float]] = {lbl: [] for _, _, lbl in TARGET_PHASES}
    sensor_names: list[str] = []

    for sid in t1_sets["set_id"]:
        rec = wl.io.load_set(sid)
        if not sensor_names:
            sensor_names = rec.sensor_names
        # Combine accel & gyro -> (T, 26, 6) in exact order [AX, AY, AZ, GX, GY, GZ]
        X6 = np.concatenate([rec.accel, rec.gyro], axis=-1)

        if sid not in pm_piv.index.get_level_values(0):
            continue
        sub = pm_piv.loc[sid]
        for _, row in sub.iterrows():
            for m0, m1, lbl in TARGET_PHASES:
                if m0 in row and m1 in row and pd.notna(row[m0]) and pd.notna(row[m1]):
                    i0, i1 = int(row[m0]), int(row[m1])
                    if 0 <= i0 < i1 <= rec.n_samples and (i1 - i0) >= 3:
                        phase_segs[lbl].append(X6[i0:i1])
                        phase_durs[lbl].append((i1 - i0) / rec.fs_hz)

    # Order sensors anatomically (default first: RHP if present, then grouped by side/joint)
    dev_map = meta.devices.set_index("short_code").to_dict(orient="index")
    side_rank = {"right": 0, "center": 1, "left": 2}
    ordered_sensors = sorted(
        sensor_names,
        key=lambda sc: (
            0 if sc == "RHP" else 1,
            side_rank.get(dev_map.get(sc, {}).get("side", "center"), 1),
            dev_map.get(sc, {}).get("joint", ""),
            dev_map.get(sc, {}).get("position", ""),
        ),
    )

    # Precompute stats per phase & sensor
    # Structure: payload[sensor][phase_idx] = {t, med_dur, n_active, cols: [{mean, min, max, q25, q75} x 6]}
    summary_rows = []
    phase_mats: dict[str, np.ndarray] = {}
    for _, _, lbl in TARGET_PHASES:
        mat = stack_3d_start_aligned(phase_segs[lbl])  # (N, max_T, 26, 6)
        phase_mats[lbl] = mat
        d = np.array(phase_durs[lbl])
        summary_rows.append(
            {
                "Phase": lbl,
                "N_lifts": len(d),
                "Min_s": round(float(d.min()), 2),
                "Med_s": round(float(np.median(d)), 2),
                "Mean_s": round(float(d.mean()), 2),
                "Max_s": round(float(d.max()), 2),
                "CV_%": round(float(100.0 * d.std() / d.mean()), 1),
                "Max_samples": mat.shape[1],
            }
        )

    print(f"\n=== Tier 1 Start-Aligned 5x6 Phase Grid ({len(t1_sets)} sets, {len(ordered_sensors)} sensors) ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    # Build compact JSON payload (rounded to 2 decimals for fast browser load)
    phase_meta = []
    for _, _, lbl in TARGET_PHASES:
        mat = phase_mats[lbl]
        n_active = np.sum(~np.isnan(mat[:, :, 0, 0]), axis=0).astype(int).tolist()
        t_arr = np.round(np.arange(mat.shape[1]) / 100.0, 2).tolist()
        phase_meta.append(
            {
                "label": lbl,
                "t": t_arr,
                "med_dur": round(float(np.median(phase_durs[lbl])), 2),
                "n_active": n_active,
            }
        )

    sensor_data = {}
    sensor_options = []
    for sc in ordered_sensors:
        s_idx = sensor_names.index(sc)
        anat = dev_map.get(sc, {}).get("anatomical_name", sc)
        sensor_options.append({"code": sc, "label": f"{sc} — {anat}"})
        per_phase = []
        for _, _, lbl in TARGET_PHASES:
            sub = phase_mats[lbl][:, :, s_idx, :]  # (N, max_T, 6)
            cols_payload = []
            for c in range(6):
                arr = sub[:, :, c]
                cols_payload.append(
                    {
                        "mean": np.round(np.nanmean(arr, axis=0), 2).tolist(),
                        "min": np.round(np.nanmin(arr, axis=0), 2).tolist(),
                        "max": np.round(np.nanmax(arr, axis=0), 2).tolist(),
                        "q25": np.round(np.nanpercentile(arr, 25, axis=0), 2).tolist(),
                        "q75": np.round(np.nanpercentile(arr, 75, axis=0), 2).tolist(),
                    }
                )
            per_phase.append(cols_payload)
        sensor_data[sc] = per_phase

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Tier 1 Start-Aligned Phase Envelopes (5 Phases × 6 Axes)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #FCFCFD;
      color: #2E2E38;
      margin: 0;
      padding: 14px 18px;
    }}
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 14px;
      background: #FFFFFF;
      border: 1px solid #EAEAF0;
      border-radius: 10px;
      padding: 10px 16px;
      margin-bottom: 12px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.03);
    }}
    .topbar h2 {{
      margin: 0;
      font-size: 16px;
      font-weight: 600;
    }}
    .topbar label {{
      font-size: 13px;
      font-weight: 600;
      color: #555;
    }}
    select {{
      font-size: 13.5px;
      padding: 6px 10px;
      border-radius: 7px;
      border: 1px solid #CFD4E2;
      background: #F8F9FC;
      color: #222;
      cursor: pointer;
    }}
    .badge {{
      font-size: 12px;
      color: #666;
      margin-left: auto;
    }}
    #plot {{
      width: 100%;
      height: 1220px;
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <h2>Tier 1 (20 Sets, 86 Lifts) — Start-Aligned Unwarped Phases</h2>
    <label for="sensorSelect">Sensor:</label>
    <select id="sensorSelect"></select>
    <span class="badge">Rows: 5 Phases &nbsp;|&nbsp; Cols: AX, AY, AZ (m/s²) &amp; GX, GY, GZ (deg/s) &nbsp;|&nbsp; Shaded: Min–Max &amp; IQR &nbsp;|&nbsp; Dashed: Median End</span>
  </div>
  <div id="plot"></div>

  <script>
    const PHASE_META = {json.dumps(phase_meta)};
    const SENSOR_OPTIONS = {json.dumps(sensor_options)};
    const SENSOR_DATA = {json.dumps(sensor_data)};
    const AX_LABELS = {json.dumps(AX_LABELS)};
    const AX_UNITS = {json.dumps(AX_UNITS)};
    const COL_PASTELS = {json.dumps(COL_PASTELS)};

    const sel = document.getElementById("sensorSelect");
    SENSOR_OPTIONS.forEach(opt => {{
      const el = document.createElement("option");
      el.value = opt.code;
      el.textContent = opt.label;
      sel.appendChild(el);
    }});

    function renderSensor(sensorCode) {{
      const perPhase = SENSOR_DATA[sensorCode];
      const traces = [];
      const annotations = [];
      const shapes = [];
      const nRows = PHASE_META.length;
      const nCols = 6;

      const layout = {{
        grid: {{ rows: nRows, columns: nCols, pattern: "independent", roworder: "top to bottom", xgap: 0.045, ygap: 0.08 }},
        paper_bgcolor: "#FCFCFD",
        plot_bgcolor: "#FFFFFF",
        margin: {{ t: 55, b: 45, l: 75, r: 20 }},
        showlegend: true,
        legend: {{ orientation: "h", yanchor: "bottom", y: 1.03, xanchor: "center", x: 0.5 }},
        hovermode: "closest",
      }};

      for (let r = 0; r < nRows; r++) {{
        const pm = PHASE_META[r];
        const t = pm.t;
        const tRev = [...t].reverse();
        const xEnv = t.concat(tRev);

        for (let c = 0; c < nCols; c++) {{
          const idx = r * nCols + c + 1;
          const xAxisName = idx === 1 ? "x" : "x" + idx;
          const yAxisName = idx === 1 ? "y" : "y" + idx;
          const xLayoutKey = idx === 1 ? "xaxis" : "xaxis" + idx;
          const yLayoutKey = idx === 1 ? "yaxis" : "yaxis" + idx;

          const stats = perPhase[r][c];
          const [fillMM, fillIQR, lineCol] = COL_PASTELS[c];
          const showLeg = (r === 0 && c === 0);

          // Min-Max outer envelope
          traces.push({{
            x: xEnv,
            y: stats.max.concat([...stats.min].reverse()),
            fill: "toself",
            fillcolor: fillMM,
            line: {{ color: "rgba(0,0,0,0)" }},
            hoverinfo: "skip",
            name: "Min–Max Envelope",
            showlegend: showLeg,
            xaxis: xAxisName,
            yaxis: yAxisName,
          }});

          // IQR inner band
          traces.push({{
            x: xEnv,
            y: stats.q75.concat([...stats.q25].reverse()),
            fill: "toself",
            fillcolor: fillIQR,
            line: {{ color: "rgba(0,0,0,0)" }},
            hoverinfo: "skip",
            name: "IQR (25–75%)",
            showlegend: showLeg,
            xaxis: xAxisName,
            yaxis: yAxisName,
          }});

          // Mean line
          const custom = t.map((_, k) => [pm.n_active[k], stats.min[k], stats.max[k]]);
          traces.push({{
            x: t,
            y: stats.mean,
            mode: "lines",
            line: {{ color: lineCol, width: 2.1 }},
            customdata: custom,
            hovertemplate:
              "t=%{{x:.2f}} s<br>Mean=%{{y:.2f}} " + AX_UNITS[c] +
              "<br>Min–Max=%{{customdata[1]:.2f}}–%{{customdata[2]:.2f}}" +
              "<br>Active lifts=%{{customdata[0]}}<extra></extra>",
            name: "Mean",
            showlegend: showLeg,
            xaxis: xAxisName,
            yaxis: yAxisName,
          }});

          // Median duration vertical dashed line
          shapes.push({{
            type: "line",
            xref: xAxisName,
            yref: yAxisName + " domain",
            x0: pm.med_dur,
            x1: pm.med_dur,
            y0: 0,
            y1: 1,
            line: {{ color: "#888888", width: 1.2, dash: "dash" }},
          }});

          layout[xLayoutKey] = {{
            gridcolor: "rgba(0,0,0,0.06)",
            zeroline: false,
            title: r === nRows - 1 ? {{ text: "t (s)", font: {{ size: 10 }} }} : undefined,
            tickfont: {{ size: 9.5 }},
          }};
          layout[yLayoutKey] = {{
            gridcolor: "rgba(0,0,0,0.06)",
            zerolinecolor: "rgba(0,0,0,0.14)",
            title: c === 0 ? {{ text: pm.label + "<br>(" + AX_UNITS[c] + ")", font: {{ size: 10.5 }} }} : undefined,
            tickfont: {{ size: 9.5 }},
          }};

          // Column headers on row 0
          if (r === 0) {{
            annotations.push({{
              text: "<b>" + sensorCode + " " + AX_LABELS[c] + "</b> (" + AX_UNITS[c] + ")",
              xref: xAxisName + " domain",
              yref: yAxisName + " domain",
              x: 0.5,
              y: 1.13,
              showarrow: false,
              font: {{ size: 11.5, color: "#333" }},
            }});
          }}
        }}
      }}

      layout.annotations = annotations;
      layout.shapes = shapes;
      Plotly.react("plot", traces, layout, {{ responsive: true }});
    }}

    sel.addEventListener("change", () => renderSensor(sel.value));
    renderSensor(SENSOR_OPTIONS[0].code);
  </script>
</body>
</html>
"""

    out_html = Path("sandbox/01_phase_start_aligned_eda.html").resolve()
    out_html.write_text(html, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024 * 1024)
    print(f"\nSaved interactive 5x6 sensor-selector HTML -> {out_html} ({size_mb:.2f} MB)")
    try:
        webbrowser.open(out_html.as_uri())
        print("Opened in default browser.")
    except Exception as exc:
        print(f"Could not auto-open browser ({exc}); open the HTML path above manually.")


if __name__ == "__main__":
    main()
