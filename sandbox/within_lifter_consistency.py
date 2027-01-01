#!/usr/bin/env python3
"""
Within-Lifter Consistency (Unbiased RMSD) Explorer — Single Pastel Plotly HTML
==============================================================================
Compares every lift ONLY against its own athlete-session mean (zero height,
limb-length, or mounting offset bias) using unbiased sample RMSD (ddof=1):

  RMSD(a, c, p) = sqrt( mean_{m in p} [ Var_{ddof=1}( E_{l in a}[m, c] ) ] )

Covers 3 focused tabs (all with Shape-Aligned vs. As-Is & Angle vs. Velocity toggles):
  1. Grade A vs. B vs. C Self-Consistency (20 kg controlled, 16 sessions, 155 lifts)
  2. Same-Person Different Loads (20 kg vs. 30 kg vs. 40 kg — within-load RMSD + drift from own 20 kg mean)
  3. P0002 Thevindu Longitudinal Case Study (Day 1 Grade C [n=6] vs. Day 2 Grade B [n=9] at 20 kg)

Outputs:
  - Concise quantitative summary tables to stdout
  - Interactive Pastel HTML: sandbox/within_lifter_consistency.html (opened in browser)
"""

from __future__ import annotations

import json
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

from wearlab.biomech.pljke import (
    CLEAN_23_CHANNELS_LT,
    PHASE_BOUNDS,
    PHASE_NAMES,
    apply_shape_sign_fix,
    compute_physical_velocity,
    load_pljke_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PLJKE_DIR = REPO_ROOT / "dataset" / "pljke"
SANDBOX_DIR = REPO_ROOT / "sandbox"

PHASE_LABELS = ["First Pull", "2nd Pull", "Clean", "Jerk Split", "Jerk Recovery"]
JOINT_BUCKETS = {
    "Hip": ["lead_hip_flexion_extension_deg", "trail_hip_flexion_extension_deg"],
    "Knee": ["lead_knee_flexion_extension_deg", "trail_knee_flexion_extension_deg"],
    "Ankle": ["lead_ankle_flexion_extension_deg", "trail_ankle_flexion_extension_deg"],
    "Mid-Back": ["mid_back_flexion_extension_deg"],
    "Shoulder": ["lead_shoulder_flexion_extension_deg", "trail_shoulder_flexion_extension_deg"],
    "Elbow": ["lead_elbow_flexion_extension_deg", "trail_elbow_flexion_extension_deg"],
    "Wrist": ["lead_wrist_flexion_extension_deg", "trail_wrist_flexion_extension_deg"],
}
LOWER_CORE_CHS = [
    "lead_hip_flexion_extension_deg", "trail_hip_flexion_extension_deg",
    "lead_knee_flexion_extension_deg", "trail_knee_flexion_extension_deg",
    "lead_ankle_flexion_extension_deg", "trail_ankle_flexion_extension_deg",
    "mid_back_flexion_extension_deg",
]


def session_rmsd_metrics(sub_stack: np.ndarray, ch_idx: dict[str, int], clean23_idxs: list[int]) -> dict:
    """
    Compute unbiased (ddof=1) within-session RMSD from a (N, 1000, 39) lift stack:
      - overall_c23 : scalar RMSD across all 1000 pts & 23 clean DOFs
      - lower_core  : scalar RMSD across 7 lower-body + trunk flexion channels
      - by_phase    : [5] RMSD per phase (Clean 23 DOFs)
      - by_joint    : dict[joint_name -> scalar RMSD]
      - per_ch_phase: [23][5] matrix for heatmap
    """
    # Unbiased pointwise variance across the N lifts: shape (1000, 39)
    var_pt = np.var(sub_stack, axis=0, ddof=1)
    overall_c23 = float(np.sqrt(np.mean(var_pt[:, clean23_idxs])))
    lower_idxs = [ch_idx[c] for c in LOWER_CORE_CHS]
    lower_core = float(np.sqrt(np.mean(var_pt[:, lower_idxs])))

    by_phase = []
    for p_i in range(5):
        b0, b1 = PHASE_BOUNDS[p_i], PHASE_BOUNDS[p_i + 1]
        by_phase.append(round(float(np.sqrt(np.mean(var_pt[b0:b1, clean23_idxs]))), 2))

    by_joint = {}
    for jname, clist in JOINT_BUCKETS.items():
        jidxs = [ch_idx[c] for c in clist]
        by_joint[jname] = round(float(np.sqrt(np.mean(var_pt[:, jidxs]))), 2)

    per_ch_phase = np.zeros((len(clean23_idxs), 5), dtype=np.float64)
    for k, ci in enumerate(clean23_idxs):
        for p_i in range(5):
            b0, b1 = PHASE_BOUNDS[p_i], PHASE_BOUNDS[p_i + 1]
            per_ch_phase[k, p_i] = np.sqrt(np.mean(var_pt[b0:b1, ci]))

    return {
        "n": int(sub_stack.shape[0]),
        "overall_c23": round(overall_c23, 2),
        "lower_core": round(lower_core, 2),
        "by_phase": by_phase,
        "by_joint": by_joint,
        "per_ch_phase": np.round(per_ch_phase, 2).tolist(),
    }


def compute_all_views(idx_df: pd.DataFrame, stack: np.ndarray, ch_idx: dict[str, int], clean23_idxs: list[int]) -> dict:
    """Compute Tab 1 (Grade A/B/C), Tab 2 (Same-Person Loads), and Tab 3 (P0002 C->B)."""
    # --- TAB 1: Grade A vs B vs C at 20 kg (excl. P0012 n=1) ---
    d20 = idx_df[(idx_df["load_kg"] == 20.0) & (idx_df["participant_id"] != "P0012")]
    grade_sessions = []
    for (grade, pid), grp in d20.groupby(["athlete_grade", "participant_id"]):
        ii = grp.index.to_numpy()
        if len(ii) < 3:
            continue
        m = session_rmsd_metrics(stack[ii], ch_idx, clean23_idxs)
        s_mat = grp[[f"s_{p}" for p in PHASE_NAMES]].to_numpy()
        tempo_sd = round(float(np.sqrt(np.mean(np.var(s_mat, axis=0, ddof=1)))), 3)
        short_name = grp["name"].iloc[0].split()[0]
        label = f"{short_name} ({pid})" if pid != "P0002" else f"Thevindu ({pid} {'D1' if grade=='C' else 'D2'})"
        grade_sessions.append({
            "grade": grade,
            "pid": pid,
            "label": label,
            "sex": grp["sex"].iloc[0],
            "tempo_sd": tempo_sd,
            **m,
        })

    # Grade-level averages (athlete-balanced: 1 session = 1 vote)
    grade_avg = {}
    for g in ("A", "B", "C"):
        gs = [s for s in grade_sessions if s["grade"] == g]
        grade_avg[g] = {
            "n_sessions": len(gs),
            "overall_c23": round(float(np.mean([s["overall_c23"] for s in gs])), 2),
            "lower_core": round(float(np.mean([s["lower_core"] for s in gs])), 2),
            "tempo_sd": round(float(np.mean([s["tempo_sd"] for s in gs])), 3),
            "by_phase": np.round(np.mean([s["by_phase"] for s in gs], axis=0), 2).tolist(),
            "by_joint": {
                jn: round(float(np.mean([s["by_joint"][jn] for s in gs])), 2)
                for jn in JOINT_BUCKETS
            },
            "per_ch_phase": np.round(np.mean([s["per_ch_phase"] for s in gs], axis=0), 2).tolist(),
        }

    # --- TAB 2: Same-Person Different Loads (20 vs 30 vs 40 kg) ---
    load_athletes = []
    # Group by (pid, grade) so P0002 Day 2 (B: 20 & 30 kg) is cleanly paired within Day 2!
    for (pid, grade), grp in idx_df.groupby(["participant_id", "athlete_grade"]):
        loads = sorted(grp["load_kg"].unique())
        if len(loads) < 2 or 20.0 not in loads:
            continue
        ii_20 = grp[grp["load_kg"] == 20.0].index.to_numpy()
        mean_20 = np.mean(stack[ii_20], axis=0)  # (1000, 39)
        m20 = session_rmsd_metrics(stack[ii_20], ch_idx, clean23_idxs)
        rec = {
            "pid": pid,
            "grade": grade,
            "name": f"{grp['name'].iloc[0].split()[0]} ({pid}, Gr {grade})",
            "loads": {},
        }
        rec["loads"]["20"] = {"rmsd_c23": m20["overall_c23"], "rmsd_lower": m20["lower_core"], "drift_c23": 0.0, "drift_lower": 0.0, "n": m20["n"]}
        lower_idxs = [ch_idx[c] for c in LOWER_CORE_CHS]
        for ld in loads:
            if ld == 20.0:
                continue
            ii_ld = grp[grp["load_kg"] == ld].index.to_numpy()
            if len(ii_ld) < 2:
                continue
            m_ld = session_rmsd_metrics(stack[ii_ld], ch_idx, clean23_idxs)
            mean_ld = np.mean(stack[ii_ld], axis=0)
            drift_c23 = float(np.sqrt(np.mean((mean_ld[:, clean23_idxs] - mean_20[:, clean23_idxs]) ** 2)))
            drift_lower = float(np.sqrt(np.mean((mean_ld[:, lower_idxs] - mean_20[:, lower_idxs]) ** 2)))
            rec["loads"][str(int(ld))] = {
                "rmsd_c23": m_ld["overall_c23"],
                "rmsd_lower": m_ld["lower_core"],
                "drift_c23": round(drift_c23, 2),
                "drift_lower": round(drift_lower, 2),
                "n": m_ld["n"],
            }
        load_athletes.append(rec)

    # --- TAB 3: P0002 Thevindu Day 1 (C) vs Day 2 (B) at 20 kg ---
    p2_c = [s for s in grade_sessions if s["pid"] == "P0002" and s["grade"] == "C"][0]
    p2_b = [s for s in grade_sessions if s["pid"] == "P0002" and s["grade"] == "B"][0]
    ii_c = d20[(d20["participant_id"] == "P0002") & (d20["athlete_grade"] == "C")].index.to_numpy()
    ii_b = d20[(d20["participant_id"] == "P0002") & (d20["athlete_grade"] == "B")].index.to_numpy()
    p2_shift_c23 = round(float(np.sqrt(np.mean((np.mean(stack[ii_b], axis=0)[:, clean23_idxs] - np.mean(stack[ii_c], axis=0)[:, clean23_idxs]) ** 2))), 2)

    return {
        "grade_sessions": grade_sessions,
        "grade_avg": grade_avg,
        "load_athletes": load_athletes,
        "p0002": {"day1_C": p2_c, "day2_B": p2_b, "mean_shift_c23": p2_shift_c23},
    }


def main() -> None:
    idx_df, stack_asis, meta = load_pljke_dataset(PLJKE_DIR)
    channels = meta["channels_all_39"]
    ch_idx = {c: i for i, c in enumerate(channels)}
    clean23_idxs = [ch_idx[c] for c in CLEAN_23_CHANNELS_LT]
    t_raw_mat = idx_df[[f"T_{p}" for p in PHASE_NAMES]].to_numpy(dtype=np.float32)

    stack_fixed, _ = apply_shape_sign_fix(stack_asis, channels)
    vel_asis = compute_physical_velocity(stack_asis, t_raw_mat)
    vel_fixed = compute_physical_velocity(stack_fixed, t_raw_mat)

    views = {
        "fixed": {
            "angle": compute_all_views(idx_df, stack_fixed, ch_idx, clean23_idxs),
            "vel": compute_all_views(idx_df, vel_fixed, ch_idx, clean23_idxs),
        },
        "asis": {
            "angle": compute_all_views(idx_df, stack_asis, ch_idx, clean23_idxs),
            "vel": compute_all_views(idx_df, vel_asis, ch_idx, clean23_idxs),
        },
    }

    # Print crisp quantitative report (Shape-Aligned default)
    va = views["fixed"]["angle"]
    vv = views["fixed"]["vel"]
    print("=" * 84)
    print("Within-Lifter Consistency (Unbiased RMSD, ddof=1) — Shape-Aligned")
    print("=" * 84)
    print("1) Grade A vs. B vs. C at 20 kg (Athlete-Balanced Means — Lower = More Consistent)")
    print(f"{'Grade':<8} {'Sessions':>8} | {'Angle C23':>10} {'Angle Lower':>12} | {'Vel C23':>10} {'Vel Lower':>11} | {'Tempo SD':>9}")
    print("-" * 84)
    for g in ("A", "B", "C"):
        a, v = va["grade_avg"][g], vv["grade_avg"][g]
        print(
            f"Grade {g:<2} {a['n_sessions']:>8d} | "
            f"{a['overall_c23']:>9.2f}° {a['lower_core']:>11.2f}° | "
            f"{v['overall_c23']:>8.1f}°/s {v['lower_core']:>9.1f}°/s | "
            f"{a['tempo_sd']:>9.3f}"
        )
    print("-" * 84)
    print("2) Same-Person Different Loads (Within-Load RMSD & Drift from Own 20 kg Mean, Clean 23)")
    print(f"{'Athlete':<26} | {'20kg RMSD':>10} | {'30kg RMSD (Drift)':>18} | {'40kg RMSD (Drift)':>18}")
    print("-" * 84)
    for rec in va["load_athletes"]:
        l20 = rec["loads"]["20"]
        s30 = f"{rec['loads']['30']['rmsd_c23']:5.1f}° ({rec['loads']['30']['drift_c23']:5.1f}°)" if "30" in rec["loads"] else "—"
        s40 = f"{rec['loads']['40']['rmsd_c23']:5.1f}° ({rec['loads']['40']['drift_c23']:5.1f}°)" if "40" in rec["loads"] else "—"
        print(f"{rec['name']:<26} | {l20['rmsd_c23']:>9.1f}° | {s30:>18} | {s40:>18}")
    print("-" * 84)
    p2a, p2v = va["p0002"], vv["p0002"]
    print("3) P0002 Thevindu Longitudinal (20 kg): Day 1 (Grade C, n=6) -> Day 2 (Grade B, n=9)")
    print(f"   Angle C23 RMSD : {p2a['day1_C']['overall_c23']:.2f}° -> {p2a['day2_B']['overall_c23']:.2f}°  (Lower-Core: {p2a['day1_C']['lower_core']:.2f}° -> {p2a['day2_B']['lower_core']:.2f}°)")
    print(f"   Vel   C23 RMSD : {p2v['day1_C']['overall_c23']:.1f}°/s -> {p2v['day2_B']['overall_c23']:.1f}°/s  (Lower-Core: {p2v['day1_C']['lower_core']:.1f}°/s -> {p2v['day2_B']['lower_core']:.1f}°/s)")
    print(f"   Tempo SD       : {p2a['day1_C']['tempo_sd']:.3f} -> {p2a['day2_B']['tempo_sd']:.3f}")
    print("=" * 84)

    payload = {
        "phase_labels": PHASE_LABELS,
        "joint_names": list(JOINT_BUCKETS.keys()),
        "clean23_labels": [
            c.replace("_deg", "").replace("_flexion_extension", " flex").replace("_abduction_adduction", " abd").replace("_axial_rotation", " ax")
            for c in CLEAN_23_CHANNELS_LT
        ],
        "views": views,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>WearLab Within-Lifter Consistency (RMSD) Explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg: #f8fafc; --card: #fff; --border: #e2e8f0; --text: #1e293b; --muted: #64748b; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 18px 22px 32px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; background: var(--bg); color: var(--text); }}
  h1 {{ margin: 0 0 4px; font-size: 20px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 12px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }}
  .tab-btn {{ padding: 8px 16px; border: 1px solid var(--border); background: #fff; color: var(--text); border-radius: 999px; font-size: 13px; font-weight: 600; cursor: pointer; }}
  .tab-btn.active {{ background: #2B8A73; color: #fff; border-color: #2B8A73; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; font-size: 13px; }}
  .seg-btn {{ display: inline-flex; border: 1px solid #cbd5e1; border-radius: 8px; overflow: hidden; }}
  .seg-btn button {{ padding: 6px 12px; border: none; background: #fff; color: #334155; font-size: 12.5px; font-weight: 600; cursor: pointer; }}
  .seg-btn button.active {{ background: #4A90D9; color: #fff; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 1050px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .view {{ display: none; }} .view.active {{ display: block; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }}
  .kpi {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
</style>
</head>
<body>
  <h1>Within-Lifter Consistency (Unbiased RMSD, <code>ddof=1</code>)</h1>
  <div class="sub">Compares each lift strictly against its own athlete-session mean &bull; Zero body-size, height, or mounting bias &bull; Lower RMSD = tighter motor control</div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('grade', this)">1. Grade A vs. B vs. C (20 kg)</button>
    <button class="tab-btn" onclick="switchTab('load', this)">2. Same-Person Different Loads (20 / 30 / 40 kg)</button>
    <button class="tab-btn" onclick="switchTab('p0002', this)">3. P0002 Progression (Day 1 C &rarr; Day 2 B)</button>
  </div>

  <div class="panel">
    <div class="controls">
      <div><b>Sign Mode:</b>
        <span class="seg-btn">
          <button id="btn-fixed" class="active" onclick="setSign('fixed')">Shape-Aligned (Recommended)</button>
          <button id="btn-asis" onclick="setSign('asis')">As-Is</button>
        </span>
      </div>
      <div><b>Signal:</b>
        <span class="seg-btn">
          <button id="btn-angle" class="active" onclick="setSig('angle')">Angle RMSD (&deg;)</button>
          <button id="btn-vel" onclick="setSig('vel')">Velocity RMSD (&deg;/s)</button>
        </span>
      </div>
      <div><b>Scope:</b>
        <span class="seg-btn">
          <button id="btn-c23" class="active" onclick="setScope('overall_c23')">All 23 Clean DOFs</button>
          <button id="btn-low" onclick="setScope('lower_core')">Lower-Body + Trunk (7 Flex)</button>
        </span>
      </div>
    </div>
  </div>

  <!-- TAB 1: GRADE A / B / C -->
  <div id="view-grade" class="view active">
    <div class="grid-2">
      <div class="panel"><div id="plot-grade-box" style="min-height:420px;"></div></div>
      <div class="panel"><div id="plot-grade-phase" style="min-height:420px;"></div></div>
    </div>
    <div class="grid-2">
      <div class="panel"><div id="plot-grade-joint" style="min-height:400px;"></div></div>
      <div class="panel"><div id="plot-grade-heat" style="min-height:460px;"></div></div>
    </div>
  </div>

  <!-- TAB 2: SAME-PERSON LOADS -->
  <div id="view-load" class="view">
    <div class="grid-2">
      <div class="panel"><div id="plot-load-rmsd" style="min-height:440px;"></div></div>
      <div class="panel"><div id="plot-load-drift" style="min-height:440px;"></div></div>
    </div>
  </div>

  <!-- TAB 3: P0002 PROGRESSION -->
  <div id="view-p0002" class="view">
    <div class="kpi-row" id="p2-kpis"></div>
    <div class="grid-2">
      <div class="panel"><div id="plot-p2-phase" style="min-height:420px;"></div></div>
      <div class="panel"><div id="plot-p2-joint" style="min-height:420px;"></div></div>
    </div>
  </div>

<script>
const D = {json.dumps(payload, separators=(',', ':'))};
let tab = 'grade', signMode = 'fixed', sigMode = 'angle', scope = 'overall_c23';

const GPAL = {{
  A: {{ fill: 'rgba(152,216,200,0.65)', line: '#2B8A73', name: 'Grade A (5 athletes)' }},
  B: {{ fill: 'rgba(162,207,254,0.65)', line: '#4A90D9', name: 'Grade B (5 sessions)' }},
  C: {{ fill: 'rgba(244,165,174,0.65)', line: '#D95F76', name: 'Grade C (6 sessions)' }},
}};

function switchTab(t, btn) {{
  tab = t;
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('view-' + t).classList.add('active');
  btn.classList.add('active');
  render();
}}
function setSign(m) {{
  signMode = m;
  document.getElementById('btn-fixed').className = m==='fixed'?'active':'';
  document.getElementById('btn-asis').className = m==='asis'?'active':'';
  render();
}}
function setSig(m) {{
  sigMode = m;
  document.getElementById('btn-angle').className = m==='angle'?'active':'';
  document.getElementById('btn-vel').className = m==='vel'?'active':'';
  render();
}}
function setScope(s) {{
  scope = s;
  document.getElementById('btn-c23').className = s==='overall_c23'?'active':'';
  document.getElementById('btn-low').className = s==='lower_core'?'active':'';
  render();
}}

function render() {{
  const V = D.views[signMode][sigMode];
  const unit = sigMode === 'angle' ? '°' : '°/s';
  if (tab === 'grade') renderGrade(V, unit);
  if (tab === 'load') renderLoad(V, unit);
  if (tab === 'p0002') renderP0002(V, unit);
}}

function renderGrade(V, unit) {{
  // 1. Athlete-level box + labeled scatter by Grade
  const boxTraces = ['A', 'B', 'C'].map(g => {{
    const rows = V.grade_sessions.filter(r => r.grade === g);
    return {{
      type: 'box', name: GPAL[g].name,
      y: rows.map(r => r[scope]),
      text: rows.map(r => `${{r.label}} (n=${{r.n}}): ${{r[scope]}}${{unit}}`),
      boxpoints: 'all', jitter: 0.35, pointpos: -1.5,
      fillcolor: GPAL[g].fill, line: {{ color: GPAL[g].line, width: 1.8 }},
      marker: {{ color: GPAL[g].line, size: 9, line: {{ color: '#fff', width: 1 }} }},
    }};
  }});
  Plotly.newPlot('plot-grade-box', boxTraces, {{
    title: {{ text: `Athlete Self-Consistency RMSD by Grade (20 kg, Lower = Tighter)`, font: {{ size: 13.5 }} }},
    yaxis: {{ title: `Within-Lifter RMSD (${{unit}})`, gridcolor: '#f1f5f9' }},
    showlegend: false, height: 420, margin: {{ t: 46, b: 44, l: 60, r: 16 }},
  }}, {{ responsive: true }});

  // 2. Phase-by-phase RMSD by Grade
  const phTraces = ['A', 'B', 'C'].map(g => ({{
    type: 'bar', name: `Grade ${{g}}`,
    x: D.phase_labels, y: V.grade_avg[g].by_phase,
    marker: {{ color: GPAL[g].fill, line: {{ color: GPAL[g].line, width: 1.6 }} }},
  }}));
  Plotly.newPlot('plot-grade-phase', phTraces, {{
    title: {{ text: `Phase-by-Phase Within-Lifter RMSD (Clean 23 DOFs)`, font: {{ size: 13.5 }} }},
    barmode: 'group',
    yaxis: {{ title: `Mean RMSD (${{unit}})`, gridcolor: '#f1f5f9' }},
    legend: {{ orientation: 'h', y: 1.13, x: 0.5, xanchor: 'center' }},
    height: 420, margin: {{ t: 54, b: 44, l: 60, r: 16 }},
  }}, {{ responsive: true }});

  // 3. Joint-by-joint RMSD by Grade
  const jTraces = ['A', 'B', 'C'].map(g => ({{
    type: 'bar', name: `Grade ${{g}}`,
    x: D.joint_names, y: D.joint_names.map(jn => V.grade_avg[g].by_joint[jn]),
    marker: {{ color: GPAL[g].fill, line: {{ color: GPAL[g].line, width: 1.6 }} }},
  }}));
  Plotly.newPlot('plot-grade-joint', jTraces, {{
    title: {{ text: `Per-Joint Flexion Within-Lifter RMSD by Grade`, font: {{ size: 13.5 }} }},
    barmode: 'group',
    yaxis: {{ title: `Mean RMSD (${{unit}})`, gridcolor: '#f1f5f9' }},
    legend: {{ orientation: 'h', y: 1.13, x: 0.5, xanchor: 'center' }},
    height: 420, margin: {{ t: 54, b: 44, l: 60, r: 16 }},
  }}, {{ responsive: true }});

  // 4. Heatmap of Grade C minus Grade A RMSD (+ means Grade C is MORE variable than Grade A!)
  const matA = V.grade_avg.A.per_ch_phase;
  const matC = V.grade_avg.C.per_ch_phase;
  const diff = matC.map((row, r) => row.map((v, c) => +(v - matA[r][c]).toFixed(1)));
  Plotly.newPlot('plot-grade-heat', [{{
    type: 'heatmap', z: diff, x: D.phase_labels, y: D.clean23_labels,
    colorscale: [[0, '#98D8C8'], [0.5, '#ffffff'], [1, '#F4A5AE']],
    zmid: 0,
    hovertemplate: '%{{y}} · %{{x}}<br>Grade C − Grade A RMSD: %{{z:+.1f}} ' + unit + '<extra></extra>',
  }}], {{
    title: {{ text: `RMSD Gap: Grade C − Grade A (Coral = Grade C Less Consistent)`, font: {{ size: 13 }} }},
    height: 460, margin: {{ t: 46, b: 44, l: 150, r: 20 }},
    yaxis: {{ autorange: 'reversed', tickfont: {{ size: 9.5 }} }},
  }}, {{ responsive: true }});
}}

function renderLoad(V, unit) {{
  const keyR = scope === 'overall_c23' ? 'rmsd_c23' : 'rmsd_lower';
  const keyD = scope === 'overall_c23' ? 'drift_c23' : 'drift_lower';
  const names = V.load_athletes.map(a => a.name);

  const lColors = {{
    '20': {{ fill: 'rgba(162,207,254,0.70)', line: '#4A90D9', lbl: '20 kg (Baseline)' }},
    '30': {{ fill: 'rgba(251,209,162,0.75)', line: '#D98A3C', lbl: '30 kg' }},
    '40': {{ fill: 'rgba(195,177,225,0.75)', line: '#7D63B8', lbl: '40 kg' }},
  }};

  const trR = ['20', '30', '40'].map(ld => ({{
    type: 'bar', name: lColors[ld].lbl, x: names,
    y: V.load_athletes.map(a => a.loads[ld] ? a.loads[ld][keyR] : null),
    marker: {{ color: lColors[ld].fill, line: {{ color: lColors[ld].line, width: 1.6 }} }},
  }}));
  Plotly.newPlot('plot-load-rmsd', trR, {{
    title: {{ text: `Same-Person Repeatability Across Loads (Within-Load RMSD, Lower = Tighter)`, font: {{ size: 13.5 }} }},
    barmode: 'group',
    yaxis: {{ title: `Within-Load RMSD (${{unit}})`, gridcolor: '#f1f5f9' }},
    xaxis: {{ tickangle: -20 }},
    legend: {{ orientation: 'h', y: 1.13, x: 0.5, xanchor: 'center' }},
    height: 440, margin: {{ t: 56, b: 86, l: 60, r: 16 }},
  }}, {{ responsive: true }});

  const trD = ['30', '40'].map(ld => ({{
    type: 'bar', name: `${{ld}} kg Drift from Own 20 kg Mean`, x: names,
    y: V.load_athletes.map(a => a.loads[ld] ? a.loads[ld][keyD] : null),
    marker: {{ color: lColors[ld].fill, line: {{ color: lColors[ld].line, width: 1.6 }} }},
  }}));
  Plotly.newPlot('plot-load-drift', trD, {{
    title: {{ text: `Technique Shift Under Load: RMSD(Mean_Heavy − Mean_20kg)`, font: {{ size: 13.5 }} }},
    barmode: 'group',
    yaxis: {{ title: `Technique Drift from Own 20 kg (${{unit}})`, gridcolor: '#f1f5f9' }},
    xaxis: {{ tickangle: -20 }},
    legend: {{ orientation: 'h', y: 1.13, x: 0.5, xanchor: 'center' }},
    height: 440, margin: {{ t: 56, b: 86, l: 60, r: 16 }},
  }}, {{ responsive: true }});
}}

function renderP0002(V, unit) {{
  const c = V.p0002.day1_C, b = V.p0002.day2_B;
  const pctDrop = (100 * (b[scope] - c[scope]) / c[scope]).toFixed(1);
  const tempoDrop = (100 * (b.tempo_sd - c.tempo_sd) / c.tempo_sd).toFixed(1);
  document.getElementById('p2-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Day 1 (Grade C, n=${{c.n}}) RMSD</div><div class="val" style="color:#D95F76;">${{c[scope]}}${{unit}}</div></div>
    <div class="kpi"><div class="lbl">Day 2 (Grade B, n=${{b.n}}) RMSD</div><div class="val" style="color:#2B8A73;">${{b[scope]}}${{unit}} (${{pctDrop}}%)</div></div>
    <div class="kpi"><div class="lbl">Tempo Consistency SD (C &rarr; B)</div><div class="val">${{c.tempo_sd}} &rarr; ${{b.tempo_sd}} (${{tempoDrop}}%)</div></div>
    <div class="kpi"><div class="lbl">Mean Technique Shift (Day 1 vs 2)</div><div class="val">${{V.p0002.mean_shift_c23}}${{unit}}</div></div>
  `;

  Plotly.newPlot('plot-p2-phase', [
    {{ type: 'bar', name: 'Day 1 — Grade C (n=6)', x: D.phase_labels, y: c.by_phase, marker: {{ color: 'rgba(244,165,174,0.72)', line: {{ color: '#D95F76', width: 1.8 }} }} }},
    {{ type: 'bar', name: 'Day 2 — Grade B (n=9)', x: D.phase_labels, y: b.by_phase, marker: {{ color: 'rgba(152,216,200,0.72)', line: {{ color: '#2B8A73', width: 1.8 }} }} }},
  ], {{
    title: {{ text: 'P0002 Thevindu — Phase-by-Phase Consistency (Day 1 C vs. Day 2 B)', font: {{ size: 13.5 }} }},
    barmode: 'group', yaxis: {{ title: `Within-Session RMSD (${{unit}})`, gridcolor: '#f1f5f9' }},
    legend: {{ orientation: 'h', y: 1.13, x: 0.5, xanchor: 'center' }},
    height: 420, margin: {{ t: 54, b: 44, l: 60, r: 16 }},
  }}, {{ responsive: true }});

  Plotly.newPlot('plot-p2-joint', [
    {{ type: 'bar', name: 'Day 1 — Grade C (n=6)', x: D.joint_names, y: D.joint_names.map(jn => c.by_joint[jn]), marker: {{ color: 'rgba(244,165,174,0.72)', line: {{ color: '#D95F76', width: 1.8 }} }} }},
    {{ type: 'bar', name: 'Day 2 — Grade B (n=9)', x: D.joint_names, y: D.joint_names.map(jn => b.by_joint[jn]), marker: {{ color: 'rgba(152,216,200,0.72)', line: {{ color: '#2B8A73', width: 1.8 }} }} }},
  ], {{
    title: {{ text: 'P0002 Thevindu — Per-Joint Flexion Consistency (Day 1 C vs. Day 2 B)', font: {{ size: 13.5 }} }},
    barmode: 'group', yaxis: {{ title: `Within-Session RMSD (${{unit}})`, gridcolor: '#f1f5f9' }},
    legend: {{ orientation: 'h', y: 1.13, x: 0.5, xanchor: 'center' }},
    height: 420, margin: {{ t: 54, b: 44, l: 60, r: 16 }},
  }}, {{ responsive: true }});
}}

render();
</script>
</body>
</html>
"""
    out_html = SANDBOX_DIR / "within_lifter_consistency.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"HTML Explorer  : {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    webbrowser.open(out_html.as_uri())


if __name__ == "__main__":
    main()
