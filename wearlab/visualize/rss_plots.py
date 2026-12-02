"""Pastel Left vs. Right Joint & Segment Mode Time-Series HTML Plotter for Clean RSS Bundles.

Features:
  - 2 subplots by default: Left (top) vs. Right (bottom) RSS Joint Rotations / Segment Modes
  - Checkbox "Show Raw Accel & Gyro (6 plots)" expands to 6 synced subplots:
      Left RSS | Left Raw Accel (AX,AY,AZ) | Left Raw Gyro (GX,GY,GZ) |
      Right RSS | Right Raw Accel (AX,AY,AZ) | Right Raw Gyro (GX,GY,GZ)
  - Synced time axis, optional synced L/R Y-scale, and aligned consensus phase markers + ±1 SD bands.
"""

from __future__ import annotations

import json
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

from wearlab.data.bundle import CleanBundle, load_clean_bundle

PHASE_BAND_COLORS = [
    "rgba(162, 207, 254, 0.14)",  # Pastel Sky
    "rgba(152, 216, 200, 0.14)",  # Pastel Mint
    "rgba(195, 177, 225, 0.14)",  # Pastel Lavender
    "rgba(244, 165, 174, 0.14)",  # Pastel Coral
    "rgba(251, 209, 162, 0.14)",  # Pastel Peach
]

# Exact rss-human-v2 primary IMU short-code mapping per segment & joint
SEGMENT_TO_SENSOR = {
    "pelvis_to_lower_spine": "LS",
    "mid_to_upper_spine": "US",
    "neck_to_right_shoulder": "RSP",
    "neck_to_left_shoulder": "LSP",
    "right_shoulder_to_elbow": "RSD",
    "left_shoulder_to_elbow": "LSD",
    "right_elbow_to_wrist": "RED",
    "left_elbow_to_wrist": "LED",
    "right_wrist_to_hand": "RWD",
    "left_wrist_to_hand": "LWD",
    "pelvis_to_right_hip": "RHP",
    "pelvis_to_left_hip": "LHP",
    "right_hip_to_knee": "RHD",
    "left_hip_to_knee": "LHD",
    "right_knee_to_ankle": "RKD",
    "left_knee_to_ankle": "LKD",
    "right_ankle_to_foot": "RAD",
    "left_ankle_to_foot": "LAD",
}

JOINT_TO_SENSOR = {
    "left_ankle": "LAD",
    "right_ankle": "RAD",
    "left_knee": "LKD",
    "right_knee": "RKD",
    "left_hip": "LHD",
    "right_hip": "RHD",
    "left_shoulder": "LSD",
    "right_shoulder": "RSD",
    "left_elbow": "LED",
    "right_elbow": "RED",
    "left_wrist": "LWD",
    "right_wrist": "RWD",
    "mid_back": "US",
}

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


def _pack_raw(raw_df: pd.DataFrame, sensor: str | None) -> tuple[list[dict] | None, list[dict] | None]:
    if not sensor or f"{sensor}_AX" not in raw_df.columns:
        return None, None
    acc = [
        {"name": f"{sensor} AX", "y": np.round(raw_df[f"{sensor}_AX"].values, 2).tolist(), "color": "#D95F76", "dash": "solid"},
        {"name": f"{sensor} AY", "y": np.round(raw_df[f"{sensor}_AY"].values, 2).tolist(), "color": "#4A90D9", "dash": "solid"},
        {"name": f"{sensor} AZ", "y": np.round(raw_df[f"{sensor}_AZ"].values, 2).tolist(), "color": "#3AA68E", "dash": "solid"},
    ]
    gyr = [
        {"name": f"{sensor} GX", "y": np.round(raw_df[f"{sensor}_GX"].values, 2).tolist(), "color": "#D98A3C", "dash": "solid"},
        {"name": f"{sensor} GY", "y": np.round(raw_df[f"{sensor}_GY"].values, 2).tolist(), "color": "#7D63B8", "dash": "solid"},
        {"name": f"{sensor} GZ", "y": np.round(raw_df[f"{sensor}_GZ"].values, 2).tolist(), "color": "#3D8EB9", "dash": "solid"},
    ]
    return acc, gyr


def _pack_joint(jr_df: pd.DataFrame, raw_df: pd.DataFrame, name: str) -> dict:
    sensor = JOINT_TO_SENSOR.get(name)
    acc, gyr = _pack_raw(raw_df, sensor)
    return {
        "subtitle": name.replace("_", " ").title(),
        "sensor": sensor,
        "traces": [
            {"name": "Flexion / Extension", "y": np.round(jr_df[f"{name}_flexion_extension_deg"].values, 2).tolist(), "color": "#D95F76", "dash": "solid"},
            {"name": "Abduction / Adduction", "y": np.round(jr_df[f"{name}_abduction_adduction_deg"].values, 2).tolist(), "color": "#4A90D9", "dash": "solid"},
            {"name": "Axial Rotation", "y": np.round(jr_df[f"{name}_axial_rotation_deg"].values, 2).tolist(), "color": "#3AA68E", "dash": "solid"},
            {"name": "Total Magnitude", "y": np.round(jr_df[f"{name}_magnitude_deg"].values, 2).tolist(), "color": "#9B89D9", "dash": "dot"},
        ],
        "acc": acc,
        "gyr": gyr,
    }


def _pack_segment(sm_df: pd.DataFrame, raw_df: pd.DataFrame, name: str) -> dict:
    sensor = SEGMENT_TO_SENSOR.get(name)
    acc, gyr = _pack_raw(raw_df, sensor)
    return {
        "subtitle": name.replace("_", " ").title(),
        "sensor": sensor,
        "traces": [
            {"name": "Mode 1", "y": np.round(np.rad2deg(sm_df[f"{name}_mode_1"].values), 2).tolist(), "color": "#D95F76", "dash": "solid"},
            {"name": "Mode 2", "y": np.round(np.rad2deg(sm_df[f"{name}_mode_2"].values), 2).tolist(), "color": "#4A90D9", "dash": "solid"},
            {"name": "Mode 3", "y": np.round(np.rad2deg(sm_df[f"{name}_mode_3"].values), 2).tolist(), "color": "#3AA68E", "dash": "solid"},
            {"name": "Reconstructed Angle", "y": np.round(np.rad2deg(sm_df[f"{name}_reconstructed_angle"].values), 2).tolist(), "color": "#9B89D9", "dash": "dot"},
        ],
        "acc": acc,
        "gyr": gyr,
    }


def plot_bundle_timeseries(
    bundle_or_dir: CleanBundle | str | Path,
    out_html: str | Path | None = None,
    open_browser: bool = False,
) -> Path:
    """Generate an interactive pastel Left vs. Right HTML plot (with optional 6-plot raw Accel/Gyro view)."""
    bundle = bundle_or_dir if isinstance(bundle_or_dir, CleanBundle) else load_clean_bundle(bundle_or_dir)
    jr_df = bundle.joint_rotations
    sm_df = bundle.segment_modes
    raw_df = bundle.raw_imu
    pm_df = bundle.phase_markers

    t_arr = np.round(jr_df["time_seconds"].values, 3).tolist()
    markers = [
        {
            "lift_id": int(r["lift_id"]),
            "marker": str(r["marker_name"]),
            "t_s": round(float(r["local_time_s"]), 3),
            "sd_s": round(float(r["sd_ms"]) / 1000.0, 3) if pd.notna(r["sd_ms"]) else 0.0,
            "sd_ms": round(float(r["sd_ms"]), 1) if pd.notna(r["sd_ms"]) else 0.0,
        }
        for _, r in pm_df.iterrows()
    ]

    options = []
    pair_data: dict[str, dict] = {}
    for key, label, left_name, right_name in SEGMENT_PAIRS:
        if f"{left_name}_mode_1" not in sm_df.columns:
            continue
        options.append({"key": key, "group": "Segments (Left vs. Right)", "label": label})
        pair_data[key] = {
            "title": label,
            "unit": "deg (from rad)",
            "left": _pack_segment(sm_df, raw_df, left_name),
            "right": _pack_segment(sm_df, raw_df, right_name) if (right_name and f"{right_name}_mode_1" in sm_df.columns) else None,
        }

    for key, label, left_name, right_name in JOINT_PAIRS:
        if f"{left_name}_flexion_extension_deg" not in jr_df.columns:
            continue
        options.append({"key": key, "group": "Joints (Left vs. Right)", "label": label})
        pair_data[key] = {
            "title": label,
            "unit": "deg",
            "left": _pack_joint(jr_df, raw_df, left_name),
            "right": _pack_joint(jr_df, raw_df, right_name) if (right_name and f"{right_name}_flexion_extension_deg" in jr_df.columns) else None,
        }

    title_str = f"{bundle.root.name} ({bundle.metadata.get('participant', {}).get('name', bundle.set_id)})"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title_str} — Left vs. Right Modes, Joint Angles &amp; Raw IMU</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #FCFCFD; color: #2E2E38; margin: 0; padding: 14px 18px; }}
    .topbar {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; background: #FFFFFF; border: 1px solid #EAEAF0; border-radius: 10px; padding: 10px 16px; margin-bottom: 12px; box-shadow: 0 1px 4px rgba(0,0,0,0.03); }}
    .topbar h2 {{ margin: 0; font-size: 16px; font-weight: 600; }}
    label {{ font-size: 13px; font-weight: 600; color: #555; }}
    select {{ font-size: 13.5px; padding: 6px 10px; border-radius: 7px; border: 1px solid #CFD4E2; background: #F8F9FC; color: #222; min-width: 280px; cursor: pointer; }}
    .badge {{ font-size: 12px; color: #666; margin-left: auto; }}
    .card {{ background: #FFFFFF; border: 1px solid #EAEAF0; border-radius: 10px; padding: 10px; }}
    #plot {{ width: 100%; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h2>{title_str}</h2>
    <label for="pairSelect">Select Segment / Joint:</label>
    <select id="pairSelect"></select>
    <label><input type="checkbox" id="showRaw" /> Show Raw Accel &amp; Gyro (6 plots)</label>
    <label><input type="checkbox" id="showSD" checked /> ±1 SD Marker Bands</label>
    <label><input type="checkbox" id="syncY" checked /> Sync Left/Right Y-Scale</label>
    <span class="badge">Window: {t_arr[-1]:.2f} s ({len(t_arr)} frames) &nbsp;|&nbsp; Markers: {len(markers)}</span>
  </div>
  <div class="card"><div id="plot"></div></div>
  <script>
    const T = {json.dumps(t_arr)};
    const OPTIONS = {json.dumps(options)};
    const PAIRS = {json.dumps(pair_data)};
    const MARKERS = {json.dumps(markers)};
    const BAND_COLORS = {json.dumps(PHASE_BAND_COLORS)};

    const sel = document.getElementById("pairSelect");
    const groups = {{}};
    OPTIONS.forEach(o => {{
      if (!groups[o.group]) {{ const og = document.createElement("optgroup"); og.label = o.group; sel.appendChild(og); groups[o.group] = og; }}
      const el = document.createElement("option"); el.value = o.key; el.textContent = o.label; groups[o.group].appendChild(el);
    }});
    if (PAIRS["seg::hip_to_knee"]) sel.value = "seg::hip_to_knee";

    function addMarkers(shapes, annotations, xAxisName, yDomainRef, showLabels, showSD) {{
      for (let i = 0; i < MARKERS.length - 1; i++) {{
        shapes.push({{ type: "rect", xref: xAxisName, yref: yDomainRef, x0: MARKERS[i].t_s, x1: MARKERS[i + 1].t_s, y0: 0, y1: 1, fillcolor: BAND_COLORS[i % BAND_COLORS.length], line: {{ width: 0 }}, layer: "below" }});
      }}
      MARKERS.forEach((m, idx) => {{
        if (showSD && m.sd_s > 0) {{
          shapes.push({{ type: "rect", xref: xAxisName, yref: yDomainRef, x0: Math.max(0, m.t_s - m.sd_s), x1: Math.min(T[T.length - 1], m.t_s + m.sd_s), y0: 0, y1: 1, fillcolor: "rgba(217, 95, 118, 0.16)", line: {{ width: 0 }}, layer: "below" }});
        }}
        shapes.push({{ type: "line", xref: xAxisName, yref: yDomainRef, x0: m.t_s, x1: m.t_s, y0: 0, y1: 1, line: {{ color: "#5C5C70", width: 1.3, dash: "dash" }} }});
        if (showLabels) {{
          annotations.push({{ x: m.t_s, y: 1.03 + (idx % 2) * 0.045, xref: xAxisName, yref: yDomainRef, text: "<b>" + m.marker + "</b> (" + m.t_s.toFixed(2) + "s)", showarrow: false, font: {{ size: 10, color: "#333344" }}, bgcolor: "rgba(255,255,255,0.88)", bordercolor: "#DCDCE6", borderwidth: 1, borderpad: 2 }});
        }}
      }});
    }}

    function yBounds(listOfTraceArrays) {{
      const vals = listOfTraceArrays.filter(Boolean).flatMap(arr => arr.flatMap(t => t.y));
      if (!vals.length) return undefined;
      const mn = Math.min(...vals), mx = Math.max(...vals), pad = Math.max(1.5, (mx - mn) * 0.08);
      return [mn - pad, mx + pad];
    }}

    function render() {{
      const pair = PAIRS[sel.value];
      const showRaw = document.getElementById("showRaw").checked;
      const showSD = document.getElementById("showSD").checked;
      const syncY = document.getElementById("syncY").checked;
      const hasRight = Boolean(pair.right);

      // Build ordered panel specs: [{{ title, unit, traces, syncGroup }}]
      const panels = [];
      panels.push({{ title: pair.left.subtitle + " — RSS", unit: pair.unit, traces: pair.left.traces, group: "rss", legendKey: "rss" }});
      if (showRaw && pair.left.acc) {{
        panels.push({{ title: pair.left.subtitle + " (" + pair.left.sensor + ") — Raw Accel", unit: "m/s²", traces: pair.left.acc, group: "acc", legendKey: "acc" }});
        panels.push({{ title: pair.left.subtitle + " (" + pair.left.sensor + ") — Raw Gyro", unit: "deg/s", traces: pair.left.gyr, group: "gyr", legendKey: "gyr" }});
      }}
      if (hasRight) {{
        panels.push({{ title: pair.right.subtitle + " — RSS", unit: pair.unit, traces: pair.right.traces, group: "rss", legendKey: "rss" }});
        if (showRaw && pair.right.acc) {{
          panels.push({{ title: pair.right.subtitle + " (" + pair.right.sensor + ") — Raw Accel", unit: "m/s²", traces: pair.right.acc, group: "acc", legendKey: "acc" }});
          panels.push({{ title: pair.right.subtitle + " (" + pair.right.sensor + ") — Raw Gyro", unit: "deg/s", traces: pair.right.gyr, group: "gyr", legendKey: "gyr" }});
        }}
      }}

      const nP = panels.length;
      const plotEl = document.getElementById("plot");
      plotEl.style.height = (nP <= 2 ? 780 : nP * 245) + "px";

      const syncedRanges = {{}};
      if (hasRight && syncY) {{
        syncedRanges.rss = yBounds([pair.left.traces, pair.right.traces]);
        if (showRaw) {{
          syncedRanges.acc = yBounds([pair.left.acc, pair.right.acc]);
          syncedRanges.gyr = yBounds([pair.left.gyr, pair.right.gyr]);
        }}
      }}

      const traces = [], shapes = [], annotations = [];
      const seenGroups = new Set();
      const gap = nP <= 2 ? 0.08 : 0.032;
      const h = (1.0 - gap * (nP - 1)) / nP;
      const lastXName = nP === 1 ? "x" : "x" + nP;

      const layout = {{
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        margin: {{ t: nP <= 2 ? 95 : 85, b: 48, l: 68, r: 25 }},
        hovermode: "x unified",
        legend: {{ orientation: "h", yanchor: "bottom", y: 1.045, xanchor: "right", x: 1.0, font: {{ size: 11 }} }},
        shapes,
        annotations,
      }};

      panels.forEach((p, idx) => {{
        const k = idx + 1;
        const xRef = k === 1 ? "x" : "x" + k;
        const yRef = k === 1 ? "y" : "y" + k;
        const xKey = k === 1 ? "xaxis" : "xaxis" + k;
        const yKey = k === 1 ? "yaxis" : "yaxis" + k;
        const yTop = 1.0 - idx * (h + gap);
        const yBot = Math.max(0.0, yTop - h);

        const showLeg = !seenGroups.has(p.legendKey);
        seenGroups.add(p.legendKey);

        p.traces.forEach(tr => {{
          const cleanName = p.group === "rss" ? tr.name : tr.name.split(" ").slice(-1)[0];
          traces.push({{
            x: T, y: tr.y, mode: "lines", name: cleanName, legendgroup: cleanName, showlegend: showLeg,
            line: {{ color: tr.color, width: tr.dash === "dot" ? 1.7 : 2.2, dash: tr.dash }},
            hovertemplate: tr.name + ": %{{y:.2f}} " + p.unit + " @ %{{x:.2f}}s<extra></extra>",
            xaxis: xRef, yaxis: yRef,
          }});
        }});

        addMarkers(shapes, annotations, xRef, yRef + " domain", idx === 0, showSD);
        annotations.push({{
          text: "<b>" + p.title + "</b>",
          xref: xRef + " domain", yref: yRef + " domain", x: 0.005, y: 0.97, xanchor: "left", yanchor: "top",
          showarrow: false, font: {{ size: 11.5, color: "#333344" }},
          bgcolor: "rgba(255,255,255,0.88)", borderpad: 2.5,
        }});

        const isLast = (idx === nP - 1);
        layout[xKey] = {{
          anchor: yRef,
          showticklabels: isLast,
          title: isLast ? "Time (s)" : undefined,
          gridcolor: "rgba(0,0,0,0.06)",
          matches: isLast ? undefined : lastXName,
        }};
        layout[yKey] = {{
          domain: [yBot, yTop],
          title: p.unit,
          range: syncedRanges[p.group],
          gridcolor: "rgba(0,0,0,0.06)",
          zerolinecolor: "rgba(0,0,0,0.16)",
        }};
      }});

      Plotly.react("plot", traces, layout, {{ responsive: true }});
    }}

    sel.addEventListener("change", render);
    document.getElementById("showRaw").addEventListener("change", render);
    document.getElementById("showSD").addEventListener("change", render);
    document.getElementById("syncY").addEventListener("change", render);
    render();
  </script>
</body>
</html>
"""

    out_path = Path(out_html) if out_html else (bundle.root / "plot.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    if open_browser:
        try:
            webbrowser.open(out_path.resolve().as_uri())
        except Exception:
            pass
    return out_path
