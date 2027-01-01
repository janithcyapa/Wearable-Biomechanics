#!/usr/bin/env python3
"""
Build Curated CSV + JSON PL-JKE Analysis Dataset & Comparison Dashboard
=======================================================================
Uses wearlab.biomech.pljke + wearlab.visualize.pljke_dashboard to create:

  dataset/pljke/
  ├── metadata.json                # Global constants (phases, M, T_ref, channels)
  ├── index.csv                    # 189 lifts: grade, sex, height, mass, load, lead_leg, tempo, warp
  ├── comparison_dashboard.html    # Interactive Pastel Controlled Comparison Dashboard
  └── lifts/
      └── <set_id>_lift_<nn>.csv   # 1 CSV per lift (1000 rows: grid_idx, pct, phase, + 39 Lead/Trail angles)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from wearlab.biomech.pljke import (
    CHANNELS_LT,
    CLEAN_23_CHANNELS_LT,
    PHASE_BOUNDS,
    PHASE_NAMES,
    PHASES,
    TOTAL_POINTS,
    build_lift_raw_pljke,
    canonicalize_signs,
    map_to_lead_trail,
)
from wearlab.visualize import build_pljke_comparison_dashboard

REPO_ROOT = Path(__file__).resolve().parent.parent
RSS_DIR = REPO_ROOT / "dataset" / "rss"
PARTICIPANT_CSV = REPO_ROOT / "dataset" / "participant_summary.csv"
OUT_DIR = REPO_ROOT / "dataset" / "pljke"
LIFTS_DIR = OUT_DIR / "lifts"

PHASE_COL = np.concatenate([np.full(m, pname, dtype=object) for pname, _, _, m, _, _ in PHASES])
GRID_IDX_COL = np.arange(TOTAL_POINTS, dtype=np.int32)
PCT_COL = np.round(np.linspace(0.0, 100.0, TOTAL_POINTS), 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LIFTS_DIR.mkdir(parents=True, exist_ok=True)

    rss_idx = pd.read_csv(RSS_DIR / "index.csv")
    p_df = pd.read_csv(PARTICIPANT_CSV)[
        ["participant_id", "age_years", "height_m", "body_mass_kg", "bmi_kg_m2", "experience_years", "best_weight_kg"]
    ]
    merged = rss_idx.merge(p_df, on="participant_id", how="left")
    merged = merged.sort_values(["athlete_grade", "set_id", "lift_id"]).reset_index(drop=True)

    rows = []
    e_raw_list = []
    for _, r in merged.iterrows():
        res = build_lift_raw_pljke(RSS_DIR / r["folder"], int(r["lift_id"]))
        if res is None:
            continue
        rows.append({
            "lift_key": str(r["folder"]),
            "set_id": str(r["set_id"]),
            "lift_id": int(r["lift_id"]),
            "participant_id": str(r["participant_id"]),
            "name": str(r["name"]),
            "athlete_grade": str(r["athlete_grade"]),
            "sex": str(r["sex"]),
            "split_lead_leg": str(r["split_lead_leg"]),
            "age_years": float(r["age_years"]),
            "height_m": float(r["height_m"]),
            "body_mass_kg": float(r["body_mass_kg"]),
            "bmi_kg_m2": float(r["bmi_kg_m2"]),
            "experience_years": float(r["experience_years"]),
            "best_weight_kg": float(r["best_weight_kg"]) if pd.notna(r["best_weight_kg"]) else np.nan,
            "load_kg": float(r["load_kg"]),
            "s": res["s"],
            "T_raw": res["T_raw"],
            "overall_tempo": float(np.mean(res["s"])),
            "total_warp": float(np.linalg.norm(res["s"])),
        })
        e_raw_list.append(res["E"])

    stack_raw = np.stack(e_raw_list, axis=0)
    stack_lr, _ = canonicalize_signs(stack_raw)
    stack_lt = map_to_lead_trail(stack_lr, [r["split_lead_leg"] for r in rows])

    total_bytes = 0
    flat_index = []
    for i, r in enumerate(rows):
        lift_df = pd.DataFrame(np.round(stack_lt[i], 3), columns=CHANNELS_LT)
        lift_df.insert(0, "phase", PHASE_COL)
        lift_df.insert(0, "pct", PCT_COL)
        lift_df.insert(0, "grid_idx", GRID_IDX_COL)
        out_csv = LIFTS_DIR / f"{r['lift_key']}.csv"
        lift_df.to_csv(out_csv, index=False)
        total_bytes += out_csv.stat().st_size

        fr = {
            "lift_key": r["lift_key"],
            "file": f"lifts/{r['lift_key']}.csv",
            "set_id": r["set_id"],
            "lift_id": r["lift_id"],
            "participant_id": r["participant_id"],
            "name": r["name"],
            "athlete_grade": r["athlete_grade"],
            "sex": r["sex"],
            "split_lead_leg": r["split_lead_leg"],
            "age_years": r["age_years"],
            "height_m": r["height_m"],
            "body_mass_kg": r["body_mass_kg"],
            "bmi_kg_m2": r["bmi_kg_m2"],
            "experience_years": r["experience_years"],
            "best_weight_kg": r["best_weight_kg"],
            "load_kg": r["load_kg"],
            "overall_tempo": round(r["overall_tempo"], 4),
            "total_warp": round(r["total_warp"], 4),
        }
        for k, pname in enumerate(PHASE_NAMES):
            fr[f"T_{pname}"] = int(r["T_raw"][k])
            fr[f"s_{pname}"] = round(float(r["s"][k]), 4)
        flat_index.append(fr)

    idx_out = pd.DataFrame(flat_index)
    idx_out.to_csv(OUT_DIR / "index.csv", index=False)

    meta = {
        "schema": "wearlab_pljke_csv_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_lifts": len(rows),
        "representation": "split_role_lead_trail_rss_joint_angles_deg",
        "preprocessing": [
            "unwrap_360deg_continuous",
            "plln_pchip_proportional_1000pt",
            "phase_anchored_sign_canonicalization",
            "split_role_lead_trail_remapping",
        ],
        "fs_hz": 100.0,
        "total_points": TOTAL_POINTS,
        "phases": [
            {"name": p[0], "m_pts": p[3], "t_ref_samples": p[4], "start_idx": PHASE_BOUNDS[k], "end_idx": PHASE_BOUNDS[k + 1]}
            for k, p in enumerate(PHASES)
        ],
        "channels_all_39": CHANNELS_LT,
        "channels_clean_23": CLEAN_23_CHANNELS_LT,
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    dash_html = build_pljke_comparison_dashboard(OUT_DIR, open_browser=False)

    print("=" * 76)
    print("Curated PL-JKE Dataset & Dashboard Built Successfully")
    print("=" * 76)
    print(f"Folder      : {OUT_DIR}")
    print(f"Lift CSVs   : {len(rows)} files ({total_bytes / (1024 * 1024):.2f} MB)")
    print(f"Dashboard   : {dash_html} ({dash_html.stat().st_size / (1024 * 1024):.2f} MB)")
    print("=" * 76)


if __name__ == "__main__":
    main()
