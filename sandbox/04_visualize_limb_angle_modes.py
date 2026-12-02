"""Interactive Pastel Time-Series Inspector for RSS Joint Angles & Segment Modes + Phase Markers.

Features:
  - Selector for all 13 Joints (flexion/extension, abduction/adduction, axial rotation + magnitude)
    AND all 18 Segments (Mode 1, Mode 2, Mode 3 + Reconstructed Angle, converted to deg)
  - Overlays exact consensus annotation markers (and ±1 SD shaded uncertainty bands) from
    `dataset/phase_markers_summary.csv` aligned via the exported `.meta.json` offset.

Usage:
  python3 sandbox/04_visualize_limb_angle_modes.py \
      --export-dir sandbox/exports/Biomech_set_0016_L1_first_pull_to_clean_0d4cba9a_export \
      --meta-json sandbox/exports/set_0016_L1_first_pull_to_clean.meta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import webbrowser

import numpy as np
import pandas as pd

import wearlab as wl

PHASE_BAND_COLORS = [
    "rgba(162, 207, 254, 0.14)",  # Pastel Sky
    "rgba(152, 216, 200, 0.14)",  # Pastel Mint
    "rgba(195, 177, 225, 0.14)",  # Pastel Lavender
    "rgba(244, 165, 174, 0.14)",  # Pastel Coral
    "rgba(251, 209, 162, 0.14)",  # Pastel Peach
]


def find_markers_in_window(set_id: str, exp_i0: int, exp_i1: int, fs_hz: float = 100.0) -> list[dict]:
    """Return all consensus phase markers for `set_id` falling inside [exp_i0, exp_i1]."""
    pm = wl.io.load_metadata().phase_markers
    sub = pm[(pm["set_id"] == set_id) & (pm["imu_idx"] >= exp_i0) & (pm["imu_idx"] <= exp_i1)].copy()
    sub = sub.sort_values("imu_idx")
    out = []
    for _, r in sub.iterrows():
        rel_idx = int(r["imu_idx"]) - exp_i0
        t_s = rel_idx / fs_hz
        sd_s = float(r["sd_ms"]) / 1000.0 if pd.notna(r["sd_ms"]) else 0.0
        out.append(
            {
                "lift_id": int(r["lift_id"]),
                "marker": str(r["marker_name"]),
                "label": f"L{int(r['lift_id'])}: {r['marker_name']}",
                "t_s": round(t_s, 3),
                "sd_s": round(sd_s, 3),
                "sd_ms": round(float(r["sd_ms"]), 1) if pd.notna(r["sd_ms"]) else 0.0,
                "row": rel_idx + 1,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Time-series inspector for RSS joint angles & segment modes with phase markers.")
    parser.add_argument(
        "--export-dir",
        default="sandbox/exports/Biomech_set_0016_L1_first_pull_to_clean_0d4cba9a_export",
        help="Path to extracted RSS export folder",
    )
    parser.add_argument(
        "--meta-json",
        default="sandbox/exports/set_0016_L1_first_pull_to_clean.meta.json",
        help="Path to companion .meta.json from 02_export / 03_runner (for exact marker alignment)",
    )
    args = parser.parse_args()

    exp_dir = Path(args.export_dir)
    lam_dir = exp_dir / "limb_angle_modes"
    jr_df = pd.read_csv(lam_dir / "joint_rotations.csv")
    sm_df = pd.read_csv(lam_dir / "segment_modes.csv")

    meta_info = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    set_id = meta_info["set_id"]
    exp_i0 = int(meta_info["exported_start_idx"])
    exp_i1 = int(meta_info["exported_end_idx"])

    markers = find_markers_in_window(set_id, exp_i0, exp_i1, fs_hz=100.0)
    t_arr = np.round(jr_df["time_seconds"].values, 3).tolist()

    # Collect all 13 joints
    joints = sorted(set(c.rsplit("_", 1)[0] for c in jr_df.columns if c.endswith("_qw")))
    # Collect all 18 segments
    segments = sorted(set(c.replace("_mode_1", "") for c in sm_df.columns if c.endswith("_mode_1")))

    series_data: dict[str, dict] = {}
    options = []

    for j in joints:
        key = f"joint::{j}"
        options.append({"key": key, "group": "Joints (13)", "label": f"[Joint] {j.replace('_', ' ')}"})
        series_data[key] = {
            "title": f"Joint: {j.replace('_', ' ').title()}",
            "unit": "deg",
            "traces": [
                {"name": "Flexion / Extension", "y": np.round(jr_df[f"{j}_flexion_extension_deg"].values, 2).tolist(), "color": "#D95F76", "dash": "solid"},
                {"name": "Abduction / Adduction", "y": np.round(jr_df[f"{j}_abduction_adduction_deg"].values, 2).tolist(), "color": "#4A90D9", "dash": "solid"},
                {"name": "Axial Rotation", "y": np.round(jr_df[f"{j}_axial_rotation_deg"].values, 2).tolist(), "color": "#3AA68E", "dash": "solid"},
                {"name": "Total Magnitude", "y": np.round(jr_df[f"{j}_magnitude_deg"].values, 2).tolist(), "color": "#9B89D9", "dash": "dot"},
            ],
        }

    for s in segments:
        key = f"segment::{s}"
        options.append({"key": key, "group": "Segments (18)", "label": f"[Segment] {s.replace('_', ' ')}"})
        series_data[key] = {
            "title": f"Segment: {s.replace('_', ' ').title()}",
            "unit": "deg (from rad)",
            "traces": [
                {"name": "Mode 1", "y": np.round(np.rad2deg(sm_df[f"{s}_mode_1"].values), 2).tolist(), "color": "#D95F76", "dash": "solid"},
                {"name": "Mode 2", "y": np.round(np.rad2deg(sm_df[f"{s}_mode_2"].values), 2).tolist(), "color": "#4A90D9", "dash": "solid"},
                {"name": "Mode 3", "y": np.round(np.rad2deg(sm_df[f"{s}_mode_3"].values), 2).tolist(), "color": "#3AA68E", "dash": "solid"},
                {"name": "Reconstructed Angle", "y": np.round(np.rad2deg(sm_df[f"{s}_reconstructed_angle"].values), 2).tolist(), "color": "#9B89D9", "dash": "dot"},
            ],
        }

    print(f"\n=== Joint & Segment Time-Series Inspector ({set_id} | {len(t_arr)} frames = {t_arr[-1]:.2f} s) ===")
    print(f"Loaded {len(joints)} joints & {len(segments)} segments.")
    print("Consensus annotation markers in exported window:")
    print(pd.DataFrame(markers).to_string(index=False))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Joint Angles &amp; Segment Modes + Markers — {exp_dir.name}</title>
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
    .topbar h2 {{ margin: 0; font-size: 16px; font-weight: 600; }}
    label {{ font-size: 13px; font-weight: 600; color: #555; }}
    select {{
      font-size: 13.5px;
      padding: 6px 10px;
      border-radius: 7px;
      border: 1px solid #CFD4E2;
      background: #F8F9FC;
      color: #222;
      min-width: 260px;
      cursor: pointer;
    }}
    .badge {{ font-size: 12px; color: #666; margin-left: auto; }}
    .card {{
      background: #FFFFFF;
      border: 1px solid #EAEAF0;
      border-radius: 10px;
      padding: 10px;
    }}
    #plot {{ width: 100%; height: 640px; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h2>{set_id} — Joint Rotations &amp; Segment Modes with Phase Markers</h2>
    <label for="itemSelect">Joint / Segment:</label>
    <select id="itemSelect"></select>
    <label><input type="checkbox" id="showSD" checked /> Show ±1 SD Marker Bands</label>
    <span class="badge">Window: {t_arr[-1]:.2f} s ({len(t_arr)} frames) &nbsp;|&nbsp; Markers: {len(markers)}</span>
  </div>
  <div class="card">
    <div id="plot"></div>
  </div>

  <script>
    const T = {json.dumps(t_arr)};
    const OPTIONS = {json.dumps(options)};
    const SERIES = {json.dumps(series_data)};
    const MARKERS = {json.dumps(markers)};
    const BAND_COLORS = {json.dumps(PHASE_BAND_COLORS)};

    const sel = document.getElementById("itemSelect");
    const groups = {{}};
    OPTIONS.forEach(o => {{
      if (!groups[o.group]) {{
        const og = document.createElement("optgroup");
        og.label = o.group;
        sel.appendChild(og);
        groups[o.group] = og;
      }}
      const el = document.createElement("option");
      el.value = o.key;
      el.textContent = o.label;
      groups[o.group].appendChild(el);
    }});
    sel.value = "joint::right_knee";

    function render() {{
      const item = SERIES[sel.value];
      const showSD = document.getElementById("showSD").checked;

      const traces = item.traces.map(tr => ({{
        x: T,
        y: tr.y,
        mode: "lines",
        name: tr.name,
        line: {{ color: tr.color, width: tr.dash === "dot" ? 1.8 : 2.5, dash: tr.dash }},
        hovertemplate: tr.name + ": %{{y:.2f}}° @ %{{x:.2f}}s<extra></extra>",
      }}));

      const shapes = [];
      const annotations = [];

      // Pastel phase spans between consecutive markers
      for (let i = 0; i < MARKERS.length - 1; i++) {{
        shapes.push({{
          type: "rect",
          xref: "x", yref: "paper",
          x0: MARKERS[i].t_s, x1: MARKERS[i + 1].t_s,
          y0: 0, y1: 1,
          fillcolor: BAND_COLORS[i % BAND_COLORS.length],
          line: {{ width: 0 }},
          layer: "below",
        }});
      }}

      // Marker vertical lines + ±1 SD bands + labels
      MARKERS.forEach((m, idx) => {{
        if (showSD && m.sd_s > 0) {{
          shapes.push({{
            type: "rect",
            xref: "x", yref: "paper",
            x0: Math.max(0, m.t_s - m.sd_s),
            x1: Math.min(T[T.length - 1], m.t_s + m.sd_s),
            y0: 0, y1: 1,
            fillcolor: "rgba(217, 95, 118, 0.16)",
            line: {{ width: 0 }},
            layer: "below",
          }});
        }}
        shapes.push({{
          type: "line",
          xref: "x", yref: "paper",
          x0: m.t_s, x1: m.t_s, y0: 0, y1: 1,
          line: {{ color: "#5C5C70", width: 1.5, dash: "dash" }},
        }});
        annotations.push({{
          x: m.t_s,
          y: 1.02 + (idx % 2) * 0.055,
          xref: "x", yref: "paper",
          text: "<b>" + m.marker + "</b> (" + m.t_s.toFixed(2) + "s, ±" + m.sd_ms.toFixed(0) + "ms)",
          showarrow: false,
          font: {{ size: 11, color: "#333344" }},
          bgcolor: "rgba(255,255,255,0.85)",
          bordercolor: "#DCDCE6",
          borderwidth: 1,
          borderpad: 3,
        }});
      }});

      const layout = {{
        title: {{ text: item.title, x: 0.01, y: 0.99, font: {{ size: 15, color: "#2E2E38" }} }},
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        margin: {{ t: 95, b: 50, l: 65, r: 25 }},
        hovermode: "x unified",
        xaxis: {{ title: "Time in Exported Window (s)", gridcolor: "rgba(0,0,0,0.06)" }},
        yaxis: {{ title: "Angle (" + item.unit + ")", gridcolor: "rgba(0,0,0,0.06)", zerolinecolor: "rgba(0,0,0,0.16)" }},
        legend: {{ orientation: "h", yanchor: "bottom", y: 1.11, xanchor: "right", x: 1.0 }},
        shapes,
        annotations,
      }};

      Plotly.react("plot", traces, layout, {{ responsive: true }});
    }}

    sel.addEventListener("change", render);
    document.getElementById("showSD").addEventListener("change", render);
    render();
  </script>
</body>
</html>
"""

    out_html = Path("sandbox/04_joint_segment_timeseries.html").resolve()
    out_html.write_text(html, encoding="utf-8")
    print(f"\nSaved interactive time-series inspector -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    try:
        webbrowser.open(out_html.as_uri())
        print("Opened in default browser.")
    except Exception as exc:
        print(f"Could not auto-open browser ({exc}); open {out_html} manually.")


if __name__ == "__main__":
    main()
