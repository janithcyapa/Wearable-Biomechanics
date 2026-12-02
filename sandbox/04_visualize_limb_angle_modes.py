"""Interactive Pastel Left vs. Right Time-Series Inspector for RSS Joints & Segment Modes + Phase Markers.

Features:
  - Select any bilateral Joint (Ankle, Knee, Hip, Shoulder, Elbow, Wrist, Mid Back)
    or Segment (Ankle-to-Foot, Knee-to-Ankle, Hip-to-Knee, Pelvis-to-Hip,
    Neck-to-Shoulder, Shoulder-to-Elbow, Elbow-to-Wrist, Wrist-to-Hand, Spine Lower/Upper)
  - Displays 2 aligned subplots: Top = Left (or Lower Spine), Bottom = Right (or Upper Spine)
  - Shared time axis + optional synced Y-axis scale for instant L/R symmetry inspection
  - Overlays exact consensus phase markers + toggleable ±1 SD shaded uncertainty bands.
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

JOINT_PAIRS = [
    ("joint::knee", "Knee (Left vs. Right)", "left_knee", "right_knee"),
    ("joint::hip", "Hip (Left vs. Right)", "left_hip", "right_hip"),
    ("joint::ankle", "Ankle (Left vs. Right)", "left_ankle", "right_ankle"),
    ("joint::shoulder", "Shoulder (Left vs. Right)", "left_shoulder", "right_shoulder"),
    ("joint::elbow", "Elbow (Left vs. Right)", "left_elbow", "right_elbow"),
    ("joint::wrist", "Wrist (Left vs. Right)", "left_wrist", "right_wrist"),
    ("joint::mid_back", "Mid Back (Center)", "mid_back", None),
]

SEGMENT_PAIRS = [
    ("seg::hip_to_knee", "Hip to Knee (Left vs. Right)", "left_hip_to_knee", "right_hip_to_knee"),
    ("seg::knee_to_ankle", "Knee to Ankle (Left vs. Right)", "left_knee_to_ankle", "right_knee_to_ankle"),
    ("seg::ankle_to_foot", "Ankle to Foot (Left vs. Right)", "left_ankle_to_foot", "right_ankle_to_foot"),
    ("seg::pelvis_to_hip", "Pelvis to Hip (Left vs. Right)", "pelvis_to_left_hip", "pelvis_to_right_hip"),
    ("seg::neck_to_shoulder", "Neck to Shoulder (Left vs. Right)", "neck_to_left_shoulder", "neck_to_right_shoulder"),
    ("seg::shoulder_to_elbow", "Shoulder to Elbow (Left vs. Right)", "left_shoulder_to_elbow", "right_shoulder_to_elbow"),
    ("seg::elbow_to_wrist", "Elbow to Wrist (Left vs. Right)", "left_elbow_to_wrist", "right_elbow_to_wrist"),
    ("seg::wrist_to_hand", "Wrist to Hand (Left vs. Right)", "left_wrist_to_hand", "right_wrist_to_hand"),
    ("seg::spine", "Spine (Lower vs. Upper)", "pelvis_to_lower_spine", "mid_to_upper_spine"),
]


def find_markers_in_window(set_id: str, exp_i0: int, exp_i1: int, fs_hz: float = 100.0) -> list[dict]:
    pm = wl.io.load_metadata().phase_markers
    sub = pm[(pm["set_id"] == set_id) & (pm["imu_idx"] >= exp_i0) & (pm["imu_idx"] <= exp_i1)].copy()
    sub = sub.sort_values("imu_idx")
    out = []
    for _, r in sub.iterrows():
        rel_idx = int(r["imu_idx"]) - exp_i0
        sd_ms = float(r["sd_ms"]) if pd.notna(r["sd_ms"]) else 0.0
        out.append(
            {
                "lift_id": int(r["lift_id"]),
                "marker": str(r["marker_name"]),
                "t_s": round(rel_idx / fs_hz, 3),
                "sd_s": round(sd_ms / 1000.0, 3),
                "sd_ms": round(sd_ms, 1),
            }
        )
    return out


def pack_joint(df: pd.DataFrame, name: str) -> dict:
    return {
        "subtitle": name.replace("_", " ").title(),
        "traces": [
            {"name": "Flexion / Extension", "y": np.round(df[f"{name}_flexion_extension_deg"].values, 2).tolist(), "color": "#D95F76", "dash": "solid"},
            {"name": "Abduction / Adduction", "y": np.round(df[f"{name}_abduction_adduction_deg"].values, 2).tolist(), "color": "#4A90D9", "dash": "solid"},
            {"name": "Axial Rotation", "y": np.round(df[f"{name}_axial_rotation_deg"].values, 2).tolist(), "color": "#3AA68E", "dash": "solid"},
            {"name": "Total Magnitude", "y": np.round(df[f"{name}_magnitude_deg"].values, 2).tolist(), "color": "#9B89D9", "dash": "dot"},
        ],
    }


def pack_segment(df: pd.DataFrame, name: str) -> dict:
    return {
        "subtitle": name.replace("_", " ").title(),
        "traces": [
            {"name": "Mode 1", "y": np.round(np.rad2deg(df[f"{name}_mode_1"].values), 2).tolist(), "color": "#D95F76", "dash": "solid"},
            {"name": "Mode 2", "y": np.round(np.rad2deg(df[f"{name}_mode_2"].values), 2).tolist(), "color": "#4A90D9", "dash": "solid"},
            {"name": "Mode 3", "y": np.round(np.rad2deg(df[f"{name}_mode_3"].values), 2).tolist(), "color": "#3AA68E", "dash": "solid"},
            {"name": "Reconstructed Angle", "y": np.round(np.rad2deg(df[f"{name}_reconstructed_angle"].values), 2).tolist(), "color": "#9B89D9", "dash": "dot"},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Left vs. Right time-series inspector for RSS joints & segment modes.")
    parser.add_argument(
        "--export-dir",
        default="sandbox/exports/Biomech_set_0016_L1_first_pull_to_clean_0d4cba9a_export",
    )
    parser.add_argument(
        "--meta-json",
        default="sandbox/exports/set_0016_L1_first_pull_to_clean.meta.json",
    )
    args = parser.parse_args()

    exp_dir = Path(args.export_dir)
    lam_dir = exp_dir / "limb_angle_modes"
    jr_df = pd.read_csv(lam_dir / "joint_rotations.csv")
    sm_df = pd.read_csv(lam_dir / "segment_modes.csv")

    meta_info = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    set_id = meta_info["set_id"]
    markers = find_markers_in_window(set_id, int(meta_info["exported_start_idx"]), int(meta_info["exported_end_idx"]))
    t_arr = np.round(jr_df["time_seconds"].values, 3).tolist()

    options = []
    pair_data: dict[str, dict] = {}

    for key, label, left_name, right_name in SEGMENT_PAIRS:
        options.append({"key": key, "group": "Segments (Left vs. Right)", "label": label})
        pair_data[key] = {
            "title": label,
            "unit": "deg (from rad)",
            "left": pack_segment(sm_df, left_name),
            "right": pack_segment(sm_df, right_name) if right_name else None,
        }

    for key, label, left_name, right_name in JOINT_PAIRS:
        options.append({"key": key, "group": "Joints (Left vs. Right)", "label": label})
        pair_data[key] = {
            "title": label,
            "unit": "deg",
            "left": pack_joint(jr_df, left_name),
            "right": pack_joint(jr_df, right_name) if right_name else None,
        }

    print(f"\n=== Left vs. Right Time-Series Inspector ({set_id} | {len(t_arr)} frames = {t_arr[-1]:.2f} s) ===")
    print(f"Loaded {len(SEGMENT_PAIRS)} segment pairs & {len(JOINT_PAIRS)} joint pairs | Markers: {[m['marker'] for m in markers]}")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Left vs. Right Modes &amp; Joint Angles — {exp_dir.name}</title>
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
      min-width: 280px;
      cursor: pointer;
    }}
    .badge {{ font-size: 12px; color: #666; margin-left: auto; }}
    .card {{
      background: #FFFFFF;
      border: 1px solid #EAEAF0;
      border-radius: 10px;
      padding: 10px;
    }}
    #plot {{ width: 100%; height: 780px; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h2>{set_id} — Left vs. Right Segment Modes &amp; Joint Rotations</h2>
    <label for="pairSelect">Select Segment / Joint:</label>
    <select id="pairSelect"></select>
    <label><input type="checkbox" id="showSD" checked /> ±1 SD Marker Bands</label>
    <label><input type="checkbox" id="syncY" checked /> Sync Left/Right Y-Scale</label>
    <span class="badge">Window: {t_arr[-1]:.2f} s ({len(t_arr)} frames)</span>
  </div>
  <div class="card">
    <div id="plot"></div>
  </div>

  <script>
    const T = {json.dumps(t_arr)};
    const OPTIONS = {json.dumps(options)};
    const PAIRS = {json.dumps(pair_data)};
    const MARKERS = {json.dumps(markers)};
    const BAND_COLORS = {json.dumps(PHASE_BAND_COLORS)};

    const sel = document.getElementById("pairSelect");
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
    sel.value = "seg::hip_to_knee";

    function addMarkers(shapes, annotations, xAxisName, yDomainRef, showLabels, showSD) {{
      for (let i = 0; i < MARKERS.length - 1; i++) {{
        shapes.push({{
          type: "rect", xref: xAxisName, yref: yDomainRef,
          x0: MARKERS[i].t_s, x1: MARKERS[i + 1].t_s, y0: 0, y1: 1,
          fillcolor: BAND_COLORS[i % BAND_COLORS.length], line: {{ width: 0 }}, layer: "below",
        }});
      }}
      MARKERS.forEach((m, idx) => {{
        if (showSD && m.sd_s > 0) {{
          shapes.push({{
            type: "rect", xref: xAxisName, yref: yDomainRef,
            x0: Math.max(0, m.t_s - m.sd_s), x1: Math.min(T[T.length - 1], m.t_s + m.sd_s),
            y0: 0, y1: 1,
            fillcolor: "rgba(217, 95, 118, 0.16)", line: {{ width: 0 }}, layer: "below",
          }});
        }}
        shapes.push({{
          type: "line", xref: xAxisName, yref: yDomainRef,
          x0: m.t_s, x1: m.t_s, y0: 0, y1: 1,
          line: {{ color: "#5C5C70", width: 1.4, dash: "dash" }},
        }});
        if (showLabels) {{
          annotations.push({{
            x: m.t_s, y: 1.03 + (idx % 2) * 0.055,
            xref: xAxisName, yref: yDomainRef,
            text: "<b>" + m.marker + "</b> (" + m.t_s.toFixed(2) + "s, ±" + m.sd_ms.toFixed(0) + "ms)",
            showarrow: false, font: {{ size: 10.5, color: "#333344" }},
            bgcolor: "rgba(255,255,255,0.88)", bordercolor: "#DCDCE6", borderwidth: 1, borderpad: 2.5,
          }});
        }}
      }});
    }}

    function render() {{
      const pair = PAIRS[sel.value];
      const showSD = document.getElementById("showSD").checked;
      const syncY = document.getElementById("syncY").checked;
      const hasRight = Boolean(pair.right);

      const traces = [];
      const shapes = [];
      const annotations = [];

      // Left (or single) traces on row 1 (x, y)
      pair.left.traces.forEach(tr => {{
        traces.push({{
          x: T, y: tr.y, mode: "lines", name: tr.name, legendgroup: tr.name,
          line: {{ color: tr.color, width: tr.dash === "dot" ? 1.8 : 2.4, dash: tr.dash }},
          hovertemplate: tr.name + ": %{{y:.2f}}° @ %{{x:.2f}}s<extra></extra>",
          xaxis: "x", yaxis: "y",
        }});
      }});

      if (hasRight) {{
        pair.right.traces.forEach(tr => {{
          traces.push({{
            x: T, y: tr.y, mode: "lines", name: tr.name, legendgroup: tr.name, showlegend: false,
            line: {{ color: tr.color, width: tr.dash === "dot" ? 1.8 : 2.4, dash: tr.dash }},
            hovertemplate: tr.name + ": %{{y:.2f}}° @ %{{x:.2f}}s<extra></extra>",
            xaxis: "x2", yaxis: "y2",
          }});
        }});
      }}

      let yRange = undefined;
      if (hasRight && syncY) {{
        const allVals = [
          ...pair.left.traces.flatMap(tr => tr.y),
          ...pair.right.traces.flatMap(tr => tr.y),
        ];
        const mn = Math.min(...allVals);
        const mx = Math.max(...allVals);
        const pad = Math.max(2, (mx - mn) * 0.08);
        yRange = [mn - pad, mx + pad];
      }}

      addMarkers(shapes, annotations, "x", "y domain", true, showSD);
      annotations.push({{
        text: "<b>" + pair.left.subtitle + "</b>",
        xref: "x domain", yref: "y domain", x: 0.005, y: 0.98, xanchor: "left", yanchor: "top",
        showarrow: false, font: {{ size: 12.5, color: "#333344" }},
        bgcolor: "rgba(255,255,255,0.85)", borderpad: 3,
      }});

      const layout = {{
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        margin: {{ t: 95, b: 48, l: 65, r: 25 }},
        hovermode: "x unified",
        legend: {{ orientation: "h", yanchor: "bottom", y: 1.10, xanchor: "right", x: 1.0 }},
        shapes,
        annotations,
      }};

      if (hasRight) {{
        addMarkers(shapes, annotations, "x2", "y2 domain", false, showSD);
        annotations.push({{
          text: "<b>" + pair.right.subtitle + "</b>",
          xref: "x2 domain", yref: "y2 domain", x: 0.005, y: 0.98, xanchor: "left", yanchor: "top",
          showarrow: false, font: {{ size: 12.5, color: "#333344" }},
          bgcolor: "rgba(255,255,255,0.85)", borderpad: 3,
        }});
        layout.xaxis = {{ anchor: "y", showticklabels: false, gridcolor: "rgba(0,0,0,0.06)", matches: "x2" }};
        layout.yaxis = {{ domain: [0.54, 1.0], title: "Angle (" + pair.unit + ")", range: yRange, gridcolor: "rgba(0,0,0,0.06)", zerolinecolor: "rgba(0,0,0,0.16)" }};
        layout.xaxis2 = {{ anchor: "y2", title: "Time in Exported Window (s)", gridcolor: "rgba(0,0,0,0.06)" }};
        layout.yaxis2 = {{ domain: [0.0, 0.46], title: "Angle (" + pair.unit + ")", range: yRange, gridcolor: "rgba(0,0,0,0.06)", zerolinecolor: "rgba(0,0,0,0.16)" }};
      }} else {{
        layout.xaxis = {{ title: "Time in Exported Window (s)", gridcolor: "rgba(0,0,0,0.06)" }};
        layout.yaxis = {{ title: "Angle (" + pair.unit + ")", gridcolor: "rgba(0,0,0,0.06)", zerolinecolor: "rgba(0,0,0,0.16)" }};
      }}

      Plotly.react("plot", traces, layout, {{ responsive: true }});
    }}

    sel.addEventListener("change", render);
    document.getElementById("showSD").addEventListener("change", render);
    document.getElementById("syncY").addEventListener("change", render);
    render();
  </script>
</body>
</html>
"""

    out_html = Path("sandbox/04_joint_segment_timeseries.html").resolve()
    out_html.write_text(html, encoding="utf-8")
    print(f"Saved Left vs. Right inspector -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    try:
        webbrowser.open(out_html.as_uri())
        print("Opened in default browser.")
    except Exception as exc:
        print(f"Could not auto-open browser ({exc}); open {out_html} manually.")


if __name__ == "__main__":
    main()
