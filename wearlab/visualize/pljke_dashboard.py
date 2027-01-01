"""Interactive Pastel Plotly Dashboard for Controlled PL-JKE Comparisons.

Builds a single self-contained HTML explorer covering:
  - Study 1 : Skill Grade (A vs. B vs. C at 20 kg) + P0002 Day 1 -> Day 2 progression
  - Study 2 : Caliber- & Load-Matched Gender (3 M vs. 3 F at 20 kg)
  - Study 3 : Paired Within-Athlete Barbell Load (20 vs. 30 kg, 20 vs. 40 kg)
  - Study 4 : Male-Only Height Control (20 kg, Shorter <=1.70m vs. Taller >=1.72m)
"""

from __future__ import annotations

import json
import webbrowser
from pathlib import Path

import numpy as np

from wearlab.biomech.pljke import (
    AXES,
    PHASE_NAMES,
    apply_shape_sign_fix,
    compute_physical_velocity,
    load_pljke_dataset,
)

PHASE_INFO = [
    ("first_pull", "First Pull", 0.0, 14.0, "#A2CFFE", "#4A90D9"),
    ("second_pull", "2nd", 14.0, 17.5, "#F4A5AE", "#D95F76"),
    ("clean", "Clean", 17.5, 48.5, "#98D8C8", "#3AA68E"),
    ("jerk_split", "Jerk Split", 48.5, 73.0, "#C3B1E1", "#7D63B8"),
    ("jerk_recovery", "Jerk Recovery", 73.0, 100.0, "#FBD1A2", "#D98A3C"),
]

JOINT_GROUPS = [
    ("hip", "Hip (Lead vs. Trail)", "lead_hip", "trail_hip"),
    ("knee", "Knee (Lead vs. Trail)", "lead_knee", "trail_knee"),
    ("ankle", "Ankle (Lead vs. Trail)", "lead_ankle", "trail_ankle"),
    ("shoulder", "Shoulder (Lead vs. Trail)", "lead_shoulder", "trail_shoulder"),
    ("elbow", "Elbow (Lead vs. Trail)", "lead_elbow", "trail_elbow"),
    ("wrist", "Wrist (Lead vs. Trail)", "lead_wrist", "trail_wrist"),
    ("mid_back", "Mid-Back (Center)", "mid_back", None),
]
AXIS_LABELS = {
    "flexion_extension_deg": "Flexion / Extension",
    "abduction_adduction_deg": "Abduction / Adduction",
    "axial_rotation_deg": "Axial Rotation",
}
CLEAN_AXES_BY_GROUP = {
    "mid_back": AXES,
    "hip": AXES,
    "shoulder": AXES,
    "knee": ["flexion_extension_deg"],
    "elbow": ["flexion_extension_deg"],
    "ankle": ["flexion_extension_deg"],
    "wrist": ["flexion_extension_deg"],
}

MATCHED_M = ["P0008", "P0014", "P0015"]
MATCHED_F = ["P0019", "P0018", "P0003"]
PAIRED_30 = ["P0002", "P0010", "P0014", "P0015", "P0018", "P0019"]
PAIRED_40 = ["P0008", "P0009", "P0010", "P0014", "P0015"]


def _count_sign_mismatches(stack: np.ndarray, channels: list[str]) -> int:
    med = np.median(stack[:, 0:485, :], axis=0)
    cnt = 0
    for c, ch in enumerate(channels):
        if not ch.endswith("flexion_extension_deg"):
            continue
        for i in range(stack.shape[0]):
            s = stack[i, 0:485, c]
            if np.std(s) > 1e-4 and np.std(med[:, c]) > 1e-4:
                if float(np.corrcoef(s, med[:, c])[0, 1]) < -0.35:
                    cnt += 1
    return cnt


def _pack_group_stats(stack: np.ndarray, mask: np.ndarray, step: int = 8) -> dict:
    sub = stack[mask, ::step, :]
    n = int(sub.shape[0])
    mean = np.mean(sub, axis=0)
    se = np.std(sub, axis=0, ddof=1) / np.sqrt(max(n, 1)) if n > 1 else np.zeros_like(mean)
    pcts = np.percentile(sub, [0.5, 2.5, 17.5, 25.0, 75.0, 82.5, 97.5, 99.5], axis=0)
    return {
        "n": n,
        "mean": np.round(mean, 1).T.tolist(),
        "se": np.round(se, 2).T.tolist(),
        "p0_5": np.round(pcts[0], 1).T.tolist(),
        "p2_5": np.round(pcts[1], 1).T.tolist(),
        "p17_5": np.round(pcts[2], 1).T.tolist(),
        "p25": np.round(pcts[3], 1).T.tolist(),
        "p75": np.round(pcts[4], 1).T.tolist(),
        "p82_5": np.round(pcts[5], 1).T.tolist(),
        "p97_5": np.round(pcts[6], 1).T.tolist(),
        "p99_5": np.round(pcts[7], 1).T.tolist(),
    }


def build_pljke_comparison_dashboard(
    pljke_dir: str | Path,
    out_html: str | Path | None = None,
    open_browser: bool = False,
) -> Path:
    """Build the unified controlled comparison HTML dashboard from dataset/pljke/."""
    pljke_dir = Path(pljke_dir)
    out_html = Path(out_html) if out_html is not None else (pljke_dir / "comparison_dashboard.html")

    idx_df, stack_asis, meta = load_pljke_dataset(pljke_dir)
    channels = meta["channels_all_39"]
    t_raw_mat = idx_df[[f"T_{p}" for p in PHASE_NAMES]].to_numpy(dtype=np.float32)

    mis_before = _count_sign_mismatches(stack_asis, channels)
    stack_fixed, n_flipped = apply_shape_sign_fix(stack_asis, channels)
    mis_after = _count_sign_mismatches(stack_fixed, channels)

    vel_asis = compute_physical_velocity(stack_asis, t_raw_mat)
    vel_fixed = compute_physical_velocity(stack_fixed, t_raw_mat)

    is_20 = (idx_df["load_kg"] == 20.0).to_numpy()
    not_p12 = (idx_df["participant_id"] != "P0012").to_numpy()

    masks = {
        "G_A": is_20 & not_p12 & (idx_df["athlete_grade"] == "A").to_numpy(),
        "G_B": is_20 & not_p12 & (idx_df["athlete_grade"] == "B").to_numpy(),
        "G_C": is_20 & not_p12 & (idx_df["athlete_grade"] == "C").to_numpy(),
        "P2_D1": is_20 & (idx_df["participant_id"] == "P0002").to_numpy() & (idx_df["athlete_grade"] == "C").to_numpy(),
        "P2_D2": is_20 & (idx_df["participant_id"] == "P0002").to_numpy() & (idx_df["athlete_grade"] == "B").to_numpy(),
        "SEX_M": is_20 & idx_df["participant_id"].isin(MATCHED_M).to_numpy(),
        "SEX_F": is_20 & idx_df["participant_id"].isin(MATCHED_F).to_numpy(),
        "L20_vs30": is_20 & idx_df["participant_id"].isin(PAIRED_30).to_numpy() & ~(
            (idx_df["participant_id"] == "P0002") & (idx_df["athlete_grade"] == "C")
        ).to_numpy(),
        "L30": (idx_df["load_kg"] == 30.0).to_numpy() & idx_df["participant_id"].isin(PAIRED_30).to_numpy(),
        "L20_vs40": is_20 & idx_df["participant_id"].isin(PAIRED_40).to_numpy(),
        "L40": (idx_df["load_kg"] == 40.0).to_numpy() & idx_df["participant_id"].isin(PAIRED_40).to_numpy(),
        "H_SHORT": is_20 & not_p12 & (idx_df["sex"] == "M").to_numpy() & (idx_df["height_m"] <= 1.705).to_numpy(),
        "H_TALL": is_20 & not_p12 & (idx_df["sex"] == "M").to_numpy() & (idx_df["height_m"] > 1.705).to_numpy(),
    }

    step = 8
    pct_grid = np.round(np.linspace(0.0, 100.0, meta["total_points"])[::step], 2).tolist()
    packed = {"asis": {"angle": {}, "vel": {}}, "fixed": {"angle": {}, "vel": {}}}
    for gkey, m in masks.items():
        packed["asis"]["angle"][gkey] = _pack_group_stats(stack_asis, m, step=step)
        packed["asis"]["vel"][gkey] = _pack_group_stats(vel_asis, m, step=step)
        packed["fixed"]["angle"][gkey] = _pack_group_stats(stack_fixed, m, step=step)
        packed["fixed"]["vel"][gkey] = _pack_group_stats(vel_fixed, m, step=step)

    payload = {
        "pct": pct_grid,
        "channels": channels,
        "axes": AXES,
        "axis_labels": AXIS_LABELS,
        "clean_axes": CLEAN_AXES_BY_GROUP,
        "joint_groups": [{"key": k, "label": l, "left": lj, "right": rj} for k, l, lj, rj in JOINT_GROUPS],
        "phases": [{"key": p[0], "label": p[1], "x0": p[2], "x1": p[3], "fill": p[4], "line": p[5]} for p in PHASE_INFO],
        "data": packed,
        "sign_info": {"mis_before": mis_before, "mis_after": mis_after, "n_flipped": n_flipped},
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>WearLab PL-JKE Controlled Comparison Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0;
    --text: #1e293b; --muted: #64748b; --accent: #4A90D9;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 18px 22px 32px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 10px; margin-bottom: 12px; }}
  h1 {{ margin: 0; font-size: 20px; }}
  .sub {{ color: var(--muted); font-size: 13px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }}
  .tab-btn {{ padding: 8px 15px; border: 1px solid var(--border); background: #fff; color: var(--text); border-radius: 999px; font-size: 13px; font-weight: 600; cursor: pointer; }}
  .tab-btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px; font-size: 13px; }}
  .ctrl {{ display: flex; align-items: center; gap: 6px; }}
  label {{ font-weight: 600; color: #334155; }}
  select {{ padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 8px; background: #fff; color: var(--text); font-size: 13px; }}
  .seg-btn {{ display: inline-flex; border: 1px solid #cbd5e1; border-radius: 8px; overflow: hidden; }}
  .seg-btn button {{ padding: 6px 12px; border: none; background: #fff; color: #334155; font-size: 12.5px; font-weight: 600; cursor: pointer; }}
  .seg-btn button.active {{ background: #2B8A73; color: #fff; }}
  .seg-btn button.active-warn {{ background: #D98A3C; color: #fff; }}
  .info-bar {{ margin-top: 10px; padding-top: 8px; border-top: 1px dashed var(--border); font-size: 12.5px; color: #475569; display: flex; flex-wrap: wrap; gap: 14px; }}
  .pill {{ padding: 2px 9px; border-radius: 999px; font-weight: 600; font-size: 12px; background: #f1f5f9; color: #0f172a; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>WearLab <code>PL-JKE</code> — Unified Controlled Comparison Dashboard</h1>
    <div class="sub">Source: <code>dataset/pljke/</code> ({len(idx_df)} Complete Lifts &bull; Split-Role Lead vs. Trail) &bull; Controlled Studies 1–4</div>
  </div>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="setStudy('grade', this)">1. Skill Grade (A vs B vs C · 20 kg)</button>
  <button class="tab-btn" onclick="setStudy('p0002', this)">1b. P0002 Progression (Day 1 C &rarr; Day 2 B)</button>
  <button class="tab-btn" onclick="setStudy('sex', this)">2. Gender (3M vs 3F · 20 kg)</button>
  <button class="tab-btn" onclick="setStudy('load30', this)">3a. Paired Load (20 vs 30 kg)</button>
  <button class="tab-btn" onclick="setStudy('load40', this)">3b. Paired Load (20 vs 40 kg)</button>
  <button class="tab-btn" onclick="setStudy('height', this)">4. Male Height (&le;1.70 vs &ge;1.72 m)</button>
</div>

<div class="panel">
  <div class="controls">
    <div class="ctrl">
      <label>Sign-Flip Fix:</label>
      <div class="seg-btn">
        <button id="btn-sign-asis" class="active-warn" onclick="setSignMode('asis')">As-Is ({mis_before} flags)</button>
        <button id="btn-sign-fixed" onclick="setSignMode('fixed')">Shape-Aligned ({mis_after} flags)</button>
      </div>
    </div>
    <div class="ctrl">
      <label>Signal:</label>
      <div class="seg-btn">
        <button id="btn-sig-angle" class="active" onclick="setSigMode('angle')">Angle &theta; (&deg;)</button>
        <button id="btn-sig-vel" onclick="setSigMode('vel')">Velocity &theta;&#775; (&deg;/s)</button>
      </div>
    </div>
    <div class="ctrl">
      <label for="sel-band">Band:</label>
      <select id="sel-band" onchange="render()">
        <option value="ci95" selected>95% CI of Mean (Recommended)</option>
        <option value="ci99">99% CI of Mean</option>
        <option value="iqr50">IQR (50% Central: 25–75%)</option>
        <option value="pct65">65% Central Band (17.5–82.5%)</option>
        <option value="pct95">95% Data Range (2.5–97.5%)</option>
        <option value="pct99">99% Data Range (0.5–99.5%)</option>
        <option value="none">None (Means Only)</option>
      </select>
    </div>
    <div class="ctrl">
      <label for="sel-joint">Joint:</label>
      <select id="sel-joint" onchange="render()"></select>
    </div>
    <label style="font-weight:500; cursor:pointer;"><input type="checkbox" id="chk-clean" checked onchange="render()" /> Clean 23 DOFs</label>
    <label style="font-weight:500; cursor:pointer;"><input type="checkbox" id="chk-sync" checked onchange="render()" /> Sync Y-Axis</label>
  </div>
  <div class="info-bar" id="study-info"></div>
</div>

<div class="panel">
  <div id="plot-main"></div>
</div>

<script>
const D = {json.dumps(payload, separators=(',', ':'))};
const CH_IDX = Object.fromEntries(D.channels.map((c, i) => [c, i]));

let currentStudy = 'grade';
let signMode = 'asis';
let sigMode = 'angle';

const STUDIES = {{
  grade: {{
    desc: 'Study 1: Fixed 20 kg load (excl. P0012 n=1). Grade A (5 athletes, 50 lifts) · Grade B (5 sessions, 49 lifts) · Grade C (6 sessions, 56 lifts).',
    series: [
      {{ key: 'G_A', label: 'Grade A — Competitive', fill: 'rgba(152,216,200,0.40)', line: '#2B8A73' }},
      {{ key: 'G_B', label: 'Grade B — Trained',     fill: 'rgba(162,207,254,0.40)', line: '#4A90D9' }},
      {{ key: 'G_C', label: 'Grade C — Novice',      fill: 'rgba(244,165,174,0.40)', line: '#D95F76' }},
    ],
  }},
  p0002: {{
    desc: 'Study 1b: Same-Athlete Longitudinal Progression (P0002 Thevindu at 20 kg) — Day 1 [set_0003, Grade C, n=6] vs. Day 2 [set_0030..31, Grade B, n=9].',
    series: [
      {{ key: 'P2_D1', label: 'P0002 Day 1 (Grade C)', fill: 'rgba(244,165,174,0.42)', line: '#D95F76' }},
      {{ key: 'P2_D2', label: 'P0002 Day 2 (Grade B)', fill: 'rgba(152,216,200,0.42)', line: '#2B8A73' }},
    ],
  }},
  sex: {{
    desc: 'Study 2: Caliber- & Load-Matched Gender (20 kg, exact 3×10 = 30 vs 30 lifts) — Males (P0008, P0014, P0015) vs. Females (P0019, P0018, P0003).',
    series: [
      {{ key: 'SEX_M', label: 'Matched Males (3×10)',   fill: 'rgba(162,207,254,0.42)', line: '#4A90D9' }},
      {{ key: 'SEX_F', label: 'Matched Females (3×10)', fill: 'rgba(244,165,174,0.42)', line: '#D95F76' }},
    ],
  }},
  load30: {{
    desc: 'Study 3a: Paired Within-Athlete Load (20 vs 30 kg) — 6 athletes who lifted both (P0002[B], P0010, P0014, P0015, P0018, P0019).',
    series: [
      {{ key: 'L20_vs30', label: '20 kg Baseline (same 6)', fill: 'rgba(162,207,254,0.42)', line: '#4A90D9' }},
      {{ key: 'L30',      label: '30 kg Load (same 6)',     fill: 'rgba(251,209,162,0.45)', line: '#D98A3C' }},
    ],
  }},
  load40: {{
    desc: 'Study 3b: Paired Within-Athlete Load (20 vs 40 kg) — 5 athletes who lifted both (P0008, P0009, P0010, P0014, P0015).',
    series: [
      {{ key: 'L20_vs40', label: '20 kg Baseline (same 5)', fill: 'rgba(162,207,254,0.42)', line: '#4A90D9' }},
      {{ key: 'L40',      label: '40 kg Load (same 5)',     fill: 'rgba(195,177,225,0.45)', line: '#7D63B8' }},
    ],
  }},
  height: {{
    desc: 'Study 4: Male-Only Height Control (20 kg, excl. P0012) — Shorter Males ≤1.70 m (55 lifts) vs. Taller Males ≥1.72 m (70 lifts).',
    series: [
      {{ key: 'H_SHORT', label: 'Shorter Males (≤1.70 m)', fill: 'rgba(251,209,162,0.42)', line: '#D98A3C' }},
      {{ key: 'H_TALL',  label: 'Taller Males (≥1.72 m)',  fill: 'rgba(195,177,225,0.42)', line: '#7D63B8' }},
    ],
  }},
}};

function hexRgba(h, a) {{ return `rgba(${{parseInt(h.slice(1,3),16)}},${{parseInt(h.slice(3,5),16)}},${{parseInt(h.slice(5,7),16)}},${{a}})`; }}

const jSel = document.getElementById('sel-joint');
D.joint_groups.forEach(j => {{ const o = document.createElement('option'); o.value = j.key; o.textContent = j.label; jSel.appendChild(o); }});
jSel.value = 'hip';

function setStudy(st, btn) {{
  currentStudy = st;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  render();
}}

function setSignMode(m) {{
  signMode = m;
  document.getElementById('btn-sign-asis').className = (m === 'asis') ? 'active-warn' : '';
  document.getElementById('btn-sign-fixed').className = (m === 'fixed') ? 'active' : '';
  render();
}}

function setSigMode(m) {{
  sigMode = m;
  document.getElementById('btn-sig-angle').className = (m === 'angle') ? 'active' : '';
  document.getElementById('btn-sig-vel').className = (m === 'vel') ? 'active' : '';
  render();
}}

function getBand(st, ci, bandMode) {{
  const mean = st.mean[ci];
  const se = st.se[ci];
  if (bandMode === 'ci95') return [mean.map((m, i) => m - 1.96 * se[i]), mean.map((m, i) => m + 1.96 * se[i])];
  if (bandMode === 'ci99') return [mean.map((m, i) => m - 2.576 * se[i]), mean.map((m, i) => m + 2.576 * se[i])];
  if (bandMode === 'iqr50') return [st.p25[ci], st.p75[ci]];
  if (bandMode === 'pct65') return [st.p17_5[ci], st.p82_5[ci]];
  if (bandMode === 'pct95') return [st.p2_5[ci], st.p97_5[ci]];
  if (bandMode === 'pct99') return [st.p0_5[ci], st.p99_5[ci]];
  return null;
}}

function render() {{
  const study = STUDIES[currentStudy];
  const bandMode = document.getElementById('sel-band').value;
  const jKey = jSel.value;
  const cleanOnly = document.getElementById('chk-clean').checked;
  const syncY = document.getElementById('chk-sync').checked;
  const jg = D.joint_groups.find(j => j.key === jKey);
  const isPaired = jg.right !== null;
  const cols = isPaired ? [jg.left, jg.right] : [jg.left];
  const colNames = isPaired ? ['LEAD (Front)', 'TRAIL (Back)'] : ['MID-BACK'];
  const axes = cleanOnly ? D.clean_axes[jKey] : D.axes;
  const unit = sigMode === 'angle' ? '°' : '°/s';
  const groupData = D.data[signMode][sigMode];
  const x = D.pct;

  document.getElementById('study-info').innerHTML = `
    <span>${{study.desc}}</span>
    <span class="pill">Mode: ${{signMode === 'asis' ? 'As-Is (dataset/pljke/)' : 'Shape-Aligned Sign Fix'}}</span>
    <span class="pill">Signal: ${{sigMode === 'angle' ? 'Angle θ (°)' : 'Velocity θ̇ (°/s)'}}</span>
  `;

  const traces = [];
  axes.forEach((ax, r) => {{
    cols.forEach((jn, c) => {{
      const s = r * cols.length + c + 1;
      const xaxis = s === 1 ? 'x' : 'x' + s, yaxis = s === 1 ? 'y' : 'y' + s;
      const ci = CH_IDX[`${{jn}}_${{ax}}`];
      study.series.forEach(sr => {{
        const st = groupData[sr.key];
        const band = getBand(st, ci, bandMode);
        if (band) {{
          traces.push({{
            x: x.concat([...x].reverse()),
            y: band[1].concat([...band[0]].reverse()),
            fill: 'toself', fillcolor: sr.fill, line: {{ width: 0 }},
            legendgroup: sr.key, showlegend: false, hoverinfo: 'skip', xaxis, yaxis,
          }});
        }}
        traces.push({{
          x, y: st.mean[ci], type: 'scatter', mode: 'lines',
          line: {{ color: sr.line, width: 2.5 }},
          name: `${{sr.label}} (n=${{st.n}})`,
          legendgroup: sr.key, showlegend: (r === 0 && c === 0), xaxis, yaxis,
        }});
      }});
    }});
  }});

  const nRows = axes.length, nSub = nRows * cols.length;
  const shapes = [], annotations = [];
  for (let s = 1; s <= nSub; s++) {{
    const xref = s === 1 ? 'x' : 'x' + s, yref = s === 1 ? 'y domain' : 'y' + s + ' domain';
    D.phases.forEach((p, idx) => {{
      shapes.push({{ type: 'rect', xref, yref, x0: p.x0, x1: p.x1, y0: 0, y1: 1, fillcolor: hexRgba(p.fill, 0.12), line: {{ width: 0 }}, layer: 'below' }});
      if (idx > 0) shapes.push({{ type: 'line', xref, yref, x0: p.x0, x1: p.x0, y0: 0, y1: 1, line: {{ color: p.key === 'jerk_split' ? '#64748b' : '#94a3b8', width: p.key === 'jerk_split' ? 1.6 : 1, dash: p.key === 'jerk_split' ? 'solid' : 'dot' }}, layer: 'below' }});
    }});
  }}
  (isPaired ? [1, 2] : [1]).forEach(s => {{
    const xref = s === 1 ? 'x' : 'x' + s, yref = s === 1 ? 'y domain' : 'y' + s + ' domain';
    D.phases.forEach(p => annotations.push({{ x: (p.x0 + p.x1) / 2, y: 1.04, xref, yref, text: p.label, showarrow: false, font: {{ size: 10, color: p.line }} }}));
  }});

  const layout = {{
    grid: {{ rows: nRows, columns: cols.length, pattern: 'independent', ygap: 0.12, xgap: 0.06 }},
    height: nRows === 1 ? 420 : 790,
    margin: {{ t: 66, b: 46, l: 64, r: 22 }},
    paper_bgcolor: '#fff', plot_bgcolor: '#fff',
    legend: {{ orientation: 'h', y: nRows === 1 ? 1.18 : 1.09, x: 0.5, xanchor: 'center' }},
    shapes, annotations, hovermode: 'x unified',
  }};
  axes.forEach((ax, r) => {{
    cols.forEach((_, c) => {{
      const s = r * cols.length + c + 1;
      const xk = s === 1 ? 'xaxis' : 'xaxis' + s, yk = s === 1 ? 'yaxis' : 'yaxis' + s;
      layout[xk] = {{ range: [0, 100], showgrid: false, title: r === nRows - 1 ? 'Phase-Locked Technique Progress (%)' : '' }};
      layout[yk] = {{ title: c === 0 ? `${{D.axis_labels[ax]}} (${{unit}})` : '', gridcolor: '#f1f5f9', zerolinecolor: '#cbd5e1' }};
      if (isPaired && syncY && c === 1) layout[yk].matches = (r * 2 + 1) === 1 ? 'y' : 'y' + (r * 2 + 1);
      if (r === 0 && isPaired) annotations.push({{ x: 0.5, y: nRows === 1 ? 1.13 : 1.13, xref: (s===1?'x':'x'+s)+' domain', yref: (s===1?'y':'y'+s)+' domain', text: `<b>${{colNames[c]}} ${{jg.key.toUpperCase()}}</b>`, showarrow: false, font: {{ size: 12, color: '#0f172a' }} }});
    }});
  }});
  Plotly.newPlot('plot-main', traces, layout, {{ responsive: true }});
}}

render();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    if open_browser:
        webbrowser.open(out_html.as_uri())
    return out_html
