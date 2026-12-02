"""Build a minimal, human-readable CSV + JSON bundle from an RSS export + original H5 raw data & metadata.

Creates ONE flat folder with only 7 clean files (drops poincare/, transfer_entropy/, analysis.json):
  1. metadata.json            All metadata & provenance (set, tier, participant, export_window, manifest, rss_metrics, ssa_diagnostics, profiles)
  2. phase_markers.csv        Aligned consensus phase markers (local_imu_idx, local_time_s, global_imu_idx, sd_ms)
  3. raw_imu.csv              Raw 26-sensor IMU (frame, local_time_s, global_time_s, <SENSOR>_AX..GZ)
  4. joint_rotations.csv      13 anatomical joints (angles in deg + quaternions)
  5. segment_modes.csv        18 segments (mode_1..3 + reconstructed_angle)
  6. segment_quaternions.csv  18 segments (quaternions + reconstructed coefficients)
  7. segment_axes.csv         18 segments x 3 principal rotation axes (x, y, z)

Usage:
  python3 sandbox/05_build_clean_bundle.py \
      --export-dir sandbox/exports/Biomech_set_0016_L1_first_pull_to_clean_0d4cba9a_export \
      --meta-json sandbox/exports/set_0016_L1_first_pull_to_clean.meta.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import wearlab as wl


def _to_python(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    return obj


def build_clean_bundle(
    export_dir: Path,
    meta_json_path: Path,
    out_dir: Path,
    data_dir: str | Path = "dataset",
) -> Path:
    lam_dir = export_dir / "limb_angle_modes"
    rr_dir = export_dir / "run_record"

    export_window = json.loads(meta_json_path.read_text(encoding="utf-8"))
    set_id = export_window["set_id"]

    jr_df = pd.read_csv(lam_dir / "joint_rotations.csv")
    T_rss = len(jr_df)
    exp_i0 = int(export_window.get("exported_start_idx", 0))
    exp_i1 = int(export_window.get("exported_end_idx", exp_i0 + T_rss))

    bundle = wl.io.load_metadata(data_dir)
    raw_h5_path = bundle.root / "sets" / f"{set_id}.h5"

    with h5py.File(raw_h5_path, "r") as f_raw:
        raw_accel = f_raw["imu_data/accel"][exp_i0:exp_i1]
        raw_gyro = f_raw["imu_data/gyro"][exp_i0:exp_i1]
        raw_time = f_raw["imu_data/time_s"][exp_i0:exp_i1]
        sensor_names = [s.decode() if isinstance(s, bytes) else str(s) for s in f_raw["imu_data/sensor_names"][:]]
        axis_names = [a.decode() if isinstance(a, bytes) else str(a) for a in f_raw["imu_data/axis_names"][:]]
        set_meta = {k: _to_python(v) for k, v in f_raw["metadata"].attrs.items()}
        part_meta = {k: _to_python(v) for k, v in f_raw["participant_metadata"].attrs.items()}

    if len(raw_accel) != T_rss:
        raise ValueError(f"Frame count mismatch: raw slice {len(raw_accel)} vs RSS {T_rss}.")

    # Enrich set & participant metadata from CSVs (adds tier + participant name)
    set_row = bundle.sets[bundle.sets["set_id"] == set_id].iloc[0]
    if "tier" in set_row:
        set_meta["tier"] = int(set_row["tier"])
    pid = set_meta["participant_id"]
    p_rows = bundle.participants[bundle.participants["participant_id"] == pid]
    if len(p_rows) and "name" in p_rows.columns:
        part_meta["name"] = str(p_rows.iloc[0]["name"])

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Combined metadata.json (all metadata + important run_record info in 1 file)
    combined_meta = {
        "schema": "wearlab_clean_rss_bundle_v1",
        "set": set_meta,
        "participant": part_meta,
        "export_window": export_window,
        "rss_manifest": json.loads((rr_dir / "manifest.json").read_text(encoding="utf-8")),
        "rss_metrics": json.loads((rr_dir / "rss_metrics.json").read_text(encoding="utf-8")),
        "ssa_diagnostics": json.loads((rr_dir / "ssa_diagnostics.json").read_text(encoding="utf-8")),
        "profiles": json.loads((rr_dir / "profiles.json").read_text(encoding="utf-8")),
    }
    (out_dir / "metadata.json").write_text(json.dumps(combined_meta, indent=2), encoding="utf-8")

    # 2. Aligned phase_markers.csv
    pm = bundle.phase_markers
    pm_sub = pm[(pm["set_id"] == set_id) & (pm["imu_idx"] >= exp_i0) & (pm["imu_idx"] <= exp_i1)].sort_values("imu_idx")
    pm_out = pd.DataFrame(
        {
            "lift_id": pm_sub["lift_id"].astype(int).values,
            "marker_name": pm_sub["marker_name"].astype(str).values,
            "local_imu_idx": (pm_sub["imu_idx"].values - exp_i0).astype(int),
            "local_time_s": np.round((pm_sub["imu_idx"].values - exp_i0) / 100.0, 3),
            "global_imu_idx": pm_sub["imu_idx"].astype(int).values,
            "sd_ms": np.round(pm_sub["sd_ms"].values, 1),
            "n_annotators": pm_sub["n_annotators"].astype(int).values,
        }
    )
    pm_out.to_csv(out_dir / "phase_markers.csv", index=False)

    # 3. Clean raw_imu.csv (readable short codes: RKP_AX .. US_GZ)
    raw_cols: dict[str, np.ndarray] = {
        "frame": np.arange(T_rss, dtype=np.int64),
        "local_time_s": np.round(jr_df["time_seconds"].values, 4),
        "global_time_s": np.round(raw_time, 4),
    }
    for s_i, sc in enumerate(sensor_names):
        for a_i, ax in enumerate(axis_names):
            raw_cols[f"{sc}_A{ax}"] = raw_accel[:, s_i, a_i]
        for a_i, ax in enumerate(axis_names):
            raw_cols[f"{sc}_G{ax}"] = raw_gyro[:, s_i, a_i]
    pd.DataFrame(raw_cols).to_csv(out_dir / "raw_imu.csv", index=False, float_format="%.4f")

    # 4-7. Copy the 4 core limb_angle_modes CSVs cleanly to top level
    for fname in ("joint_rotations.csv", "segment_modes.csv", "segment_quaternions.csv", "segment_axes.csv"):
        shutil.copy2(lam_dir / fname, out_dir / fname)

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build minimal 7-file CSV + JSON bundle from RSS export + raw H5.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--export-dir", help="Extracted RSS export folder")
    src.add_argument("--zip", dest="zip_path", help="RSS export .zip file")
    parser.add_argument("--meta-json", required=True, help="Companion .meta.json from 02_export / 03_runner")
    parser.add_argument("--out-dir", default=None, help="Output folder (default: sandbox/exports/<name>_clean)")
    args = parser.parse_args()

    meta_path = Path(args.meta_json)
    if args.zip_path:
        zp = Path(args.zip_path)
        out_dir = Path(args.out_dir) if args.out_dir else zp.with_name(zp.stem + "_clean")
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(tmp)
            build_clean_bundle(Path(tmp), meta_path, out_dir)
    else:
        ed = Path(args.export_dir)
        out_dir = Path(args.out_dir) if args.out_dir else ed.with_name(ed.name + "_clean")
        build_clean_bundle(ed, meta_path, out_dir)

    print(f"\nBuilt Clean Bundle -> {out_dir}/")
    for p in sorted(out_dir.iterdir()):
        print(f"  {p.name:28s} {p.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
