"""Interactive 3D Body Motion Visualizer for RSS `limb_angle_modes/`.

Visualizes:
  1. 3D Animated Human Skeleton (18 segments driven by `segment_quaternions.csv`)
  2. 3D Principal Rotation Axis Arrows (`segment_axes.csv` Modes 1, 2, 3 at each segment midpoint)
  3. Synchronized `segment_modes.csv` time-series curves (Mode 1, 2, 3 + Reconstructed Angle)
     with segment dropdown selector and live moving time cursor.

Usage:
  python3 sandbox/04_visualize_limb_angle_modes.py \
      --export-dir sandbox/exports/Biomech_set_0016_L1_first_pull_to_clean_0d4cba9a_export
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import webbrowser

import numpy as np
import pandas as pd

# Anatomical kinematic tree: (segment_name, parent_joint, child_joint, rest_vector_xyz_m, body_group)
# Coordinates: +X = Right, +Y = Forward, +Z = Up
KINEMATIC_TREE = [
    # Spine
    ("pelvis_to_lower_spine", "pelvis", "lower_spine", [0.0, 0.0, 0.22], "spine"),
    ("mid_to_upper_spine", "lower_spine", "neck", [0.0, 0.0, 0.28], "spine"),
    # Right arm
    ("neck_to_right_shoulder", "neck", "right_shoulder", [0.18, 0.0, 0.0], "right"),
    ("right_shoulder_to_elbow", "right_shoulder", "right_elbow", [0.0, 0.0, -0.30], "right"),
    ("right_elbow_to_wrist", "right_elbow", "right_wrist", [0.0, 0.0, -0.26], "right"),
    ("right_wrist_to_hand", "right_wrist", "right_hand", [0.0, 0.0, -0.10], "right"),
    # Left arm
    ("neck_to_left_shoulder", "neck", "left_shoulder", [-0.18, 0.0, 0.0], "left"),
    ("left_shoulder_to_elbow", "left_shoulder", "left_elbow", [0.0, 0.0, -0.30], "left"),
    ("left_elbow_to_wrist", "left_elbow", "left_wrist", [0.0, 0.0, -0.26], "left"),
    ("left_wrist_to_hand", "left_wrist", "left_hand", [0.0, 0.0, -0.10], "left"),
    # Right leg
    ("pelvis_to_right_hip", "pelvis", "right_hip", [0.11, 0.0, -0.05], "right"),
    ("right_hip_to_knee", "right_hip", "right_knee", [0.0, 0.0, -0.42], "right"),
    ("right_knee_to_ankle", "right_knee", "right_ankle", [0.0, 0.0, -0.40], "right"),
    ("right_ankle_to_foot", "right_ankle", "right_foot", [0.0, 0.16, -0.05], "right"),
    # Left leg
    ("pelvis_to_left_hip", "pelvis", "left_hip", [-0.11, 0.0, -0.05], "left"),
    ("left_hip_to_knee", "left_hip", "left_knee", [0.0, 0.0, -0.42], "left"),
    ("left_knee_to_ankle", "left_knee", "left_ankle", [0.0, 0.0, -0.40], "left"),
    ("left_ankle_to_foot", "left_ankle", "left_foot", [0.0, 0.16, -0.05], "left"),
]


def quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to 3x3 active rotation matrix."""
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def compute_skeleton_frames(
    sq_df: pd.DataFrame,
    axes_map: dict[tuple[str, int], np.ndarray],
    frame_indices: np.ndarray,
    arrow_len: float = 0.14,
) -> list[dict]:
    """Compute 3D joint positions, bone lines, and rotated Mode 1/2/3 axis arrows per frame."""
    frames_out = []
    for f_idx in frame_indices:
        row = sq_df.iloc[int(f_idx)]
        joints: dict[str, np.ndarray] = {"pelvis": np.array([0.0, 0.0, 0.0])}

        bones_by_group = {"spine": [], "right": [], "left": []}
        arrows = {1: {"x": [], "y": [], "z": [], "u": [], "v": [], "w": [], "text": []},
                  2: {"x": [], "y": [], "z": [], "u": [], "v": [], "w": [], "text": []},
                  3: {"x": [], "y": [], "z": [], "u": [], "v": [], "w": [], "text": []}}

        for seg, parent, child, rest_vec, grp in KINEMATIC_TREE:
            p0 = joints[parent]
            qw = float(row.get(f"{seg}_qw", 1.0))
            qx = float(row.get(f"{seg}_qx", 0.0))
            qy = float(row.get(f"{seg}_qy", 0.0))
            qz = float(row.get(f"{seg}_qz", 0.0))
            R = quat_to_rotmat(qw, qx, qy, qz)
            v = R @ np.array(rest_vec, dtype=np.float64)
            p1 = p0 + v
            joints[child] = p1
            bones_by_group[grp].append((p0, p1))

            mid = 0.5 * (p0 + p1)
            for m in (1, 2, 3):
                ax_local = axes_map.get((seg, m))
                if ax_local is None:
                    continue
                ax_rot = R @ ax_local
                scale = arrow_len if m == 1 else arrow_len * 0.72
                vec = ax_rot * scale
                arrows[m]["x"].append(round(float(mid[0]), 4))
                arrows[m]["y"].append(round(float(mid[1]), 4))
                arrows[m]["z"].append(round(float(mid[2]), 4))
                arrows[m]["u"].append(round(float(vec[0]), 4))
                arrows[m]["v"].append(round(float(vec[1]), 4))
                arrows[m]["w"].append(round(float(vec[2]), 4))
                arrows[m]["text"].append(f"{seg} M{m}")

        def pack_bones(pairs):
            xs, ys, zs = [], [], []
            for a, b in pairs:
                xs.extend([round(float(a[0]), 4), round(float(b[0]), 4), None])
                ys.extend([round(float(a[1]), 4), round(float(b[1]), 4), None])
                zs.extend([round(float(a[2]), 4), round(float(b[2]), 4), None])
            return {"x": xs, "y": ys, "z": zs}

        j_names = list(joints.keys())
        j_xyz = np.array([joints[k] for k in j_names])
        frames_out.append(
            {
                "t": round(float(row["time_seconds"]), 3),
                "frame": int(row["frame"]),
                "spine": pack_bones(bones_by_group["spine"]),
                "right": pack_bones(bones_by_group["right"]),
                "left": pack_bones(bones_by_group["left"]),
                "joints": {
                    "x": np.round(j_xyz[:, 0], 4).tolist(),
                    "y": np.round(j_xyz[:, 1], 4).tolist(),
                    "z": np.round(j_xyz[:, 2], 4).tolist(),
                    "names": j_names,
                },
                "arrows": arrows,
            }
        )
    return frames_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize 3D body motion, segment axes, and segment modes from RSS export.")
    parser.add_argument(
        "--export-dir",
        default="sandbox/exports/Biomech_set_0016_L1_first_pull_to_clean_0d4cba9a_export",
        help="Path to extracted RSS export folder",
    )
    parser.add_argument("--stride", type=int, default=4, help="Frame stride for smooth 3D playback (default: 4 -> 25 fps)")
    parser.add_argument("--arrow-len", type=float, default=0.14, help="Arrow length in meters for Mode 1 axis (default: 0.14)")
    args = parser.parse_args()

    exp_dir = Path(args.export_dir)
    lam_dir = exp_dir / "limb_angle_modes"
    sq_df = pd.read_csv(lam_dir / "segment_quaternions.csv")
    sm_df = pd.read_csv(lam_dir / "segment_modes.csv")
    sa_df = pd.read_csv(lam_dir / "segment_axes.csv")

    axes_map = {
        (str(r["segment"]), int(r["mode"])): np.array([r["x"], r["y"], r["z"]], dtype=np.float64)
        for _, r in sa_df.iterrows()
    }

    n_total = len(sq_df)
    frame_indices = np.arange(0, n_total, max(1, args.stride))
    if frame_indices[-1] != n_total - 1:
        frame_indices = np.append(frame_indices, n_total - 1)

    frames_payload = compute_skeleton_frames(sq_df, axes_map, frame_indices, arrow_len=args.arrow_len)

    # Pack segment_modes.csv for interactive right-hand pastel chart
    segments = [seg for seg, *_ in KINEMATIC_TREE]
    t_full = np.round(sm_df["time_seconds"].values, 3).tolist()
    modes_payload = {}
    summary_rows = []
    for seg in segments:
        m1 = np.rad2deg(sm_df[f"{seg}_mode_1"].values)
        m2 = np.rad2deg(sm_df[f"{seg}_mode_2"].values)
        m3 = np.rad2deg(sm_df[f"{seg}_mode_3"].values)
        rec = np.rad2deg(sm_df[f"{seg}_reconstructed_angle"].values)
        modes_payload[seg] = {
            "m1": np.round(m1, 2).tolist(),
            "m2": np.round(m2, 2).tolist(),
            "m3": np.round(m3, 2).tolist(),
            "rec": np.round(rec, 2).tolist(),
        }
        summary_rows.append(
            {
                "Segment": seg,
                "Mode1_ROM_deg": round(float(m1.max() - m1.min()), 1),
                "Mode2_ROM_deg": round(float(m2.max() - m2.min()), 1),
                "Mode3_ROM_deg": round(float(m3.max() - m3.min()), 1),
                "Recon_ROM_deg": round(float(rec.max() - rec.min()), 1),
            }
        )

    print(f"\n=== 3D Limb Angle Modes Summary ({exp_dir.name}) ===")
    print(f"Total frames: {n_total} ({t_full[-1]:.2f} s) | Animated keyframes: {len(frames_payload)} (stride={args.stride})")
    print(pd.DataFrame(summary_rows).sort_values("Mode1_ROM_deg", ascending=False).to_string(index=False))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>3D Body Motion + Segment Axes + Modes — {exp_dir.name}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #FCFCFD;
      color: #2E2E38;
      margin: 0;
      padding: 12px 16px;
    }}
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      background: #FFFFFF;
      border: 1px solid #EAEAF0;
      border-radius: 10px;
      padding: 10px 16px;
      margin-bottom: 12px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.03);
    }}
    .topbar h2 {{ margin: 0; font-size: 15.5px; font-weight: 600; }}
    button {{
      padding: 6px 14px;
      border-radius: 7px;
      border: 1px solid #CBD5E1;
      background: #EEF2FF;
      color: #3730A3;
      font-weight: 600;
      cursor: pointer;
    }}
    button:hover {{ background: #E0E7FF; }}
    select, input[type="range"] {{ cursor: pointer; }}
    select {{
      padding: 5px 9px;
      border-radius: 7px;
      border: 1px solid #CFD4E2;
      background: #F8F9FC;
      font-size: 13px;
    }}
    label {{ font-size: 12.5px; font-weight: 600; color: #555; }}
    .grid {{
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 12px;
      height: 760px;
    }}
    .card {{
      background: #FFFFFF;
      border: 1px solid #EAEAF0;
      border-radius: 10px;
      padding: 8px;
      display: flex;
      flex-direction: column;
    }}
    #plot3d, #plotModes {{ flex: 1; width: 100%; }}
    .legend-hint {{ font-size: 12px; color: #666; margin-left: auto; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h2>3D Body Motion &amp; Segment Axes — {exp_dir.name}</h2>
    <button id="playBtn">▶ Play</button>
    <label for="frameSlider">Time:</label>
    <input id="frameSlider" type="range" min="0" max="{len(frames_payload) - 1}" value="0" style="width:220px;" />
    <span id="timeReadout" style="font-variant-numeric:tabular-nums;font-size:13px;font-weight:600;min-width:70px;">0.00 s</span>
    <label><input type="checkbox" id="showM1" checked /> Mode 1 Axes</label>
    <label><input type="checkbox" id="showM23" /> Mode 2 &amp; 3 Axes</label>
    <span class="legend-hint">Bones: Lavender=Spine · Sky=Right · Mint=Left &nbsp;|&nbsp; Arrows: Coral=M1 · Sky=M2 · Mint=M3</span>
  </div>

  <div class="grid">
    <div class="card">
      <div id="plot3d"></div>
    </div>
    <div class="card">
      <div style="display:flex;align-items:center;gap:10px;padding:4px 8px 6px;">
        <label for="segSelect">Segment Modes:</label>
        <select id="segSelect"></select>
        <span style="font-size:11.5px;color:#777;">(deg, converted from rad)</span>
      </div>
      <div id="plotModes"></div>
    </div>
  </div>

  <script>
    const FRAMES = {json.dumps(frames_payload)};
    const T_FULL = {json.dumps(t_full)};
    const SEGMENTS = {json.dumps(segments)};
    const MODES = {json.dumps(modes_payload)};

    const segSelect = document.getElementById("segSelect");
    SEGMENTS.forEach(s => {{
      const o = document.createElement("option");
      o.value = s;
      o.textContent = s.replaceAll("_", " ");
      segSelect.appendChild(o);
    }});
    segSelect.value = "right_hip_to_knee";

    let curIdx = 0;
    let playing = false;
    let timer = null;
    let cameraState = {{ eye: {{ x: 1.55, y: 1.35, z: 0.75 }} }};

    function arrowShafts(a) {{
      const xs = [], ys = [], zs = [];
      for (let i = 0; i < a.x.length; i++) {{
        xs.push(a.x[i], a.x[i] + a.u[i], null);
        ys.push(a.y[i], a.y[i] + a.v[i], null);
        zs.push(a.z[i], a.z[i] + a.w[i], null);
      }}
      return {{ x: xs, y: ys, z: zs }};
    }}

    function buildArrowTraces(a, name, colorHex, show) {{
      if (!show) return [];
      const s = arrowShafts(a);
      return [
        {{
          type: "scatter3d", mode: "lines",
          x: s.x, y: s.y, z: s.z,
          line: {{ color: colorHex, width: 3.5 }},
          name: name + " (axis)", hoverinfo: "skip", showlegend: true
        }},
        {{
          type: "cone",
          x: a.x.map((v, i) => v + a.u[i]),
          y: a.y.map((v, i) => v + a.v[i]),
          z: a.z.map((v, i) => v + a.w[i]),
          u: a.u, v: a.v, w: a.w,
          sizemode: "absolute", sizeref: 0.045, anchor: "tip",
          colorscale: [[0, colorHex], [1, colorHex]],
          showscale: false, name: name, text: a.text,
          hovertemplate: "%{{text}}<extra></extra>", showlegend: false
        }}
      ];
    }}

    function render3D(idx) {{
      const f = FRAMES[idx];
      const showM1 = document.getElementById("showM1").checked;
      const showM23 = document.getElementById("showM23").checked;

      const traces = [
        {{
          type: "scatter3d", mode: "lines",
          x: f.spine.x, y: f.spine.y, z: f.spine.z,
          line: {{ color: "#9B89D9", width: 8 }}, name: "Spine"
        }},
        {{
          type: "scatter3d", mode: "lines",
          x: f.right.x, y: f.right.y, z: f.right.z,
          line: {{ color: "#6BA8E5", width: 7 }}, name: "Right Side"
        }},
        {{
          type: "scatter3d", mode: "lines",
          x: f.left.x, y: f.left.y, z: f.left.z,
          line: {{ color: "#5EC4AC", width: 7 }}, name: "Left Side"
        }},
        {{
          type: "scatter3d", mode: "markers",
          x: f.joints.x, y: f.joints.y, z: f.joints.z,
          marker: {{ size: 4.5, color: "#4A4A5A", line: {{ color: "#FFF", width: 1 }} }},
          text: f.joints.names, hovertemplate: "%{{text}}<extra></extra>", name: "Joints"
        }},
        ...buildArrowTraces(f.arrows[1], "Mode 1", "#E06D7C", showM1),
        ...buildArrowTraces(f.arrows[2], "Mode 2", "#6BA8E5", showM23),
        ...buildArrowTraces(f.arrows[3], "Mode 3", "#5EC4AC", showM23),
      ];

      const layout = {{
        margin: {{ l: 0, r: 0, t: 10, b: 0 }},
        paper_bgcolor: "#FFFFFF",
        legend: {{ orientation: "h", y: 0.99, x: 0.5, xanchor: "center", font: {{ size: 11 }} }},
        scene: {{
          aspectmode: "cube",
          xaxis: {{ range: [-1.05, 1.05], title: "X (Right, m)", backgroundcolor: "#FAFBFD", gridcolor: "#E8ECF2" }},
          yaxis: {{ range: [-1.05, 1.05], title: "Y (Fwd, m)", backgroundcolor: "#FAFBFD", gridcolor: "#E8ECF2" }},
          zaxis: {{ range: [-1.05, 1.05], title: "Z (Up, m)", backgroundcolor: "#FAFBFD", gridcolor: "#E8ECF2" }},
          camera: cameraState,
        }},
        uirevision: "keep-camera",
      }};

      Plotly.react("plot3d", traces, layout, {{ responsive: true }});
    }}

    function renderModes(seg, tNow) {{
      const d = MODES[seg];
      const traces = [
        {{ x: T_FULL, y: d.m1, mode: "lines", name: "Mode 1", line: {{ color: "#E06D7C", width: 2.3 }} }},
        {{ x: T_FULL, y: d.m2, mode: "lines", name: "Mode 2", line: {{ color: "#6BA8E5", width: 1.9 }} }},
        {{ x: T_FULL, y: d.m3, mode: "lines", name: "Mode 3", line: {{ color: "#5EC4AC", width: 1.9 }} }},
        {{ x: T_FULL, y: d.rec, mode: "lines", name: "Reconstructed", line: {{ color: "#9B89D9", width: 2.0, dash: "dot" }} }},
      ];
      const layout = {{
        margin: {{ l: 55, r: 16, t: 16, b: 45 }},
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        xaxis: {{ title: "Time (s)", gridcolor: "rgba(0,0,0,0.06)" }},
        yaxis: {{ title: "Angle (deg)", gridcolor: "rgba(0,0,0,0.06)", zerolinecolor: "rgba(0,0,0,0.15)" }},
        legend: {{ orientation: "h", y: 1.08, x: 0.5, xanchor: "center" }},
        shapes: [{{
          type: "line", x0: tNow, x1: tNow, y0: 0, y1: 1, yref: "paper",
          line: {{ color: "#444", width: 1.8, dash: "dash" }}
        }}],
      }};
      Plotly.react("plotModes", traces, layout, {{ responsive: true }});
    }}

    function updateFrame(idx) {{
      curIdx = idx;
      document.getElementById("frameSlider").value = idx;
      document.getElementById("timeReadout").textContent = FRAMES[idx].t.toFixed(2) + " s";
      render3D(idx);
      renderModes(segSelect.value, FRAMES[idx].t);
    }}

    document.getElementById("frameSlider").addEventListener("input", e => updateFrame(Number(e.target.value)));
    document.getElementById("showM1").addEventListener("change", () => render3D(curIdx));
    document.getElementById("showM23").addEventListener("change", () => render3D(curIdx));
    segSelect.addEventListener("change", () => renderModes(segSelect.value, FRAMES[curIdx].t));

    document.getElementById("playBtn").addEventListener("click", () => {{
      playing = !playing;
      document.getElementById("playBtn").textContent = playing ? "⏸ Pause" : "▶ Play";
      if (playing) {{
        timer = setInterval(() => {{
          updateFrame((curIdx + 1) % FRAMES.length);
        }}, 60);
      }} else {{
        clearInterval(timer);
      }}
    }});

    const plot3dEl = document.getElementById("plot3d");
    updateFrame(0);
    plot3dEl.on("plotly_relayout", ev => {{
      if (ev && ev["scene.camera"]) cameraState = ev["scene.camera"];
    }});
  </script>
</body>
</html>
"""

    out_html = Path("sandbox/04_limb_angle_modes_3d.html").resolve()
    out_html.write_text(html, encoding="utf-8")
    print(f"\nSaved interactive 3D body visualizer -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    try:
        webbrowser.open(out_html.as_uri())
        print("Opened in default browser.")
    except Exception as exc:
        print(f"Could not auto-open browser ({exc}); open {out_html} manually.")


if __name__ == "__main__":
    main()
