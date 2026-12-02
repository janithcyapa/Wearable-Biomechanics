"""Build a self-contained Enriched HDF5 combining Raw IMU + Original Metadata + RSS Limb Angle Modes + Run Record.

Includes:
  - /imu_data/               Raw accel (T,26,3), gyro (T,26,3), time_s, sample_idx, sensor_names, axis_names
  - /metadata                Original set metadata + tier + export window provenance
  - /participant_metadata    Original participant metadata (age, sex, height, mass, exp, PB, etc.)
  - /phase_markers/          Consensus markers aligned to this HDF5's local [0..T) indices (+ original global indices)
  - /rss/joint_rotations/    13 joints: flexion_extension_deg, abduction_adduction_deg, axial_rotation_deg,
                             magnitude_deg (T,13) + quaternion_wxyz (T,13,4)
  - /rss/segment_modes/      18 segments: modes_rad (T,18,3), reconstructed_angle_rad (T,18)
  - /rss/segment_quaternions/ 18 segments: quaternion_wxyz (T,18,4), reconstructed_coeff_xyz (T,18,3)
  - /rss/segment_axes/       18 segments: axes_xyz (18,3,3)
  - /rss/run_record/         Key provenance & QC JSONs (manifest, rss_metrics, ssa_diagnostics, profiles, export_window)

Drops: poincare/, transfer_entropy/, and redundant analysis.json.

Usage:
  python3 sandbox/05_build_enriched_h5.py \
      --export-dir sandbox/exports/Biomech_set_0016_L1_first_pull_to_clean_0d4cba9a_export \
      --meta-json sandbox/exports/set_0016_L1_first_pull_to_clean.meta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import zipfile

import h5py
import numpy as np
import pandas as pd

import wearlab as wl


def _write_str_array(grp: h5py.Group, name: str, values: list[str]) -> None:
    dt = h5py.string_dtype(encoding="utf-8")
    grp.create_dataset(name, data=np.array(values, dtype=object), dtype=dt)


def _copy_attrs(dst: h5py.Group, src_attrs: dict) -> None:
    for k, v in src_attrs.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        dst.attrs[k] = v


def build_enriched_h5(
    export_dir: Path,
    meta_json_path: Path | None,
    out_h5: Path,
    data_dir: str | Path = "dataset",
) -> Path:
    lam_dir = export_dir / "limb_angle_modes"
    rr_dir = export_dir / "run_record"

    jr_df = pd.read_csv(lam_dir / "joint_rotations.csv")
    sm_df = pd.read_csv(lam_dir / "segment_modes.csv")
    sq_df = pd.read_csv(lam_dir / "segment_quaternions.csv")
    sa_df = pd.read_csv(lam_dir / "segment_axes.csv")

    manifest = json.loads((rr_dir / "manifest.json").read_text(encoding="utf-8"))
    rss_metrics = json.loads((rr_dir / "rss_metrics.json").read_text(encoding="utf-8"))
    ssa_diag = json.loads((rr_dir / "ssa_diagnostics.json").read_text(encoding="utf-8"))
    profiles = json.loads((rr_dir / "profiles.json").read_text(encoding="utf-8"))

    export_window = json.loads(meta_json_path.read_text(encoding="utf-8")) if meta_json_path and meta_json_path.exists() else {}
    set_id = export_window.get("set_id")
    if not set_id:
        raise ValueError("Could not determine `set_id` — pass --meta-json or ensure it contains `set_id`.")

    bundle = wl.io.load_metadata(data_dir)
    raw_h5_path = bundle.root / "sets" / f"{set_id}.h5"
    T_rss = len(jr_df)

    exp_i0 = int(export_window.get("exported_start_idx", 0))
    exp_i1 = int(export_window.get("exported_end_idx", exp_i0 + T_rss))

    with h5py.File(raw_h5_path, "r") as f_raw:
        raw_accel = f_raw["imu_data/accel"][exp_i0:exp_i1]
        raw_gyro = f_raw["imu_data/gyro"][exp_i0:exp_i1]
        raw_time = f_raw["imu_data/time_s"][exp_i0:exp_i1]
        raw_sample_idx = f_raw["imu_data/sample_idx"][exp_i0:exp_i1]
        sensor_names = [s.decode() if isinstance(s, bytes) else str(s) for s in f_raw["imu_data/sensor_names"][:]]
        axis_names = [a.decode() if isinstance(a, bytes) else str(a) for a in f_raw["imu_data/axis_names"][:]]
        raw_meta_attrs = dict(f_raw["metadata"].attrs)
        raw_part_attrs = dict(f_raw["participant_metadata"].attrs)

    if len(raw_accel) != T_rss:
        raise ValueError(f"Frame count mismatch: raw slice has {len(raw_accel)} frames vs RSS CSV {T_rss} frames.")

    # Joint & segment canonical name lists
    joints = sorted(set(c.rsplit("_", 1)[0] for c in jr_df.columns if c.endswith("_qw")))
    segments = sorted(set(c.replace("_mode_1", "") for c in sm_df.columns if c.endswith("_mode_1")))

    # Pack typed numeric tensors for RSS outputs
    j_flex = np.column_stack([jr_df[f"{j}_flexion_extension_deg"].values for j in joints]).astype(np.float32)
    j_abd = np.column_stack([jr_df[f"{j}_abduction_adduction_deg"].values for j in joints]).astype(np.float32)
    j_ax = np.column_stack([jr_df[f"{j}_axial_rotation_deg"].values for j in joints]).astype(np.float32)
    j_mag = np.column_stack([jr_df[f"{j}_magnitude_deg"].values for j in joints]).astype(np.float32)
    j_quat = np.stack(
        [jr_df[[f"{j}_qw", f"{j}_qx", f"{j}_qy", f"{j}_qz"]].values for j in joints], axis=1
    ).astype(np.float32)  # (T, 13, 4)

    s_modes = np.stack(
        [sm_df[[f"{s}_mode_1", f"{s}_mode_2", f"{s}_mode_3"]].values for s in segments], axis=1
    ).astype(np.float32)  # (T, 18, 3)
    s_recon = np.column_stack([sm_df[f"{s}_reconstructed_angle"].values for s in segments]).astype(np.float32)

    s_quat = np.stack(
        [sq_df[[f"{s}_qw", f"{s}_qx", f"{s}_qy", f"{s}_qz"]].values for s in segments], axis=1
    ).astype(np.float32)  # (T, 18, 4)
    s_coeff = np.stack(
        [
            sq_df[
                [f"{s}_reconstructed_coefficient_x", f"{s}_reconstructed_coefficient_y", f"{s}_reconstructed_coefficient_z"]
            ].values
            for s in segments
        ],
        axis=1,
    ).astype(np.float32)  # (T, 18, 3)

    s_axes = np.zeros((len(segments), 3, 3), dtype=np.float32)
    for _, r in sa_df.iterrows():
        seg_name = str(r["segment"])
        if seg_name in segments:
            si = segments.index(seg_name)
            mi = int(r["mode"]) - 1
            s_axes[si, mi, :] = [float(r["x"]), float(r["y"]), float(r["z"])]

    # Phase markers inside exported window
    pm = bundle.phase_markers
    pm_sub = pm[(pm["set_id"] == set_id) & (pm["imu_idx"] >= exp_i0) & (pm["imu_idx"] <= exp_i1)].sort_values("imu_idx")

    # Enrich metadata with tier & participant CSV info
    set_row = bundle.sets[bundle.sets["set_id"] == set_id].iloc[0]
    if "tier" in set_row:
        raw_meta_attrs["tier"] = int(set_row["tier"])

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.attrs["schema"] = "wearlab_enriched_rss_v1"
        f.attrs["set_id"] = set_id
        f.attrs["run_id"] = str(manifest.get("run_id", ""))
        f.attrs["session_id"] = str(manifest.get("session_id", ""))
        f.attrs["n_samples"] = T_rss
        f.attrs["fs_hz"] = float(raw_meta_attrs.get("imu_fs_hz", 100.0))

        # 1. Raw IMU data
        g_imu = f.create_group("imu_data")
        g_imu.create_dataset("accel", data=raw_accel.astype(np.float32), compression="gzip", compression_opts=4)
        g_imu.create_dataset("gyro", data=raw_gyro.astype(np.float32), compression="gzip", compression_opts=4)
        g_imu.create_dataset("time_s", data=raw_time.astype(np.float64))
        g_imu.create_dataset("local_time_s", data=jr_df["time_seconds"].values.astype(np.float64))
        g_imu.create_dataset("sample_idx", data=raw_sample_idx.astype(np.int32))
        _write_str_array(g_imu, "sensor_names", sensor_names)
        _write_str_array(g_imu, "axis_names", axis_names)

        # 2. Metadata & Participant metadata
        g_meta = f.create_group("metadata")
        _copy_attrs(g_meta, raw_meta_attrs)
        g_meta.attrs["exported_start_idx"] = exp_i0
        g_meta.attrs["exported_end_idx"] = exp_i1

        g_part = f.create_group("participant_metadata")
        _copy_attrs(g_part, raw_part_attrs)

        # 3. Aligned consensus phase markers
        g_pm = f.create_group("phase_markers/consensus")
        g_pm.create_dataset("lift_id", data=pm_sub["lift_id"].values.astype(np.int32))
        _write_str_array(g_pm, "marker_name", pm_sub["marker_name"].astype(str).tolist())
        g_pm.create_dataset("global_imu_idx", data=pm_sub["imu_idx"].values.astype(np.int32))
        g_pm.create_dataset("local_imu_idx", data=(pm_sub["imu_idx"].values - exp_i0).astype(np.int32))
        g_pm.create_dataset("local_time_s", data=((pm_sub["imu_idx"].values - exp_i0) / 100.0).astype(np.float64))
        g_pm.create_dataset("sd_ms", data=pm_sub["sd_ms"].values.astype(np.float64))
        g_pm.create_dataset("n_annotators", data=pm_sub["n_annotators"].values.astype(np.int32))

        # 4. RSS outputs (limb_angle_modes/)
        g_rss = f.create_group("rss")
        g_rss.attrs["run_id"] = str(manifest.get("run_id", ""))
        g_rss.attrs["mapping_profile"] = str(profiles.get("mapping_profile", {}).get("id", ""))
        g_rss.attrs["mounting_profile"] = str(profiles.get("mounting_profile", {}).get("id", ""))

        g_jr = g_rss.create_group("joint_rotations")
        _write_str_array(g_jr, "joint_names", joints)
        g_jr.create_dataset("flexion_extension_deg", data=j_flex, compression="gzip", compression_opts=4)
        g_jr.create_dataset("abduction_adduction_deg", data=j_abd, compression="gzip", compression_opts=4)
        g_jr.create_dataset("axial_rotation_deg", data=j_ax, compression="gzip", compression_opts=4)
        g_jr.create_dataset("magnitude_deg", data=j_mag, compression="gzip", compression_opts=4)
        g_jr.create_dataset("quaternion_wxyz", data=j_quat, compression="gzip", compression_opts=4)

        g_sm = g_rss.create_group("segment_modes")
        _write_str_array(g_sm, "segment_names", segments)
        g_sm.create_dataset("modes_rad", data=s_modes, compression="gzip", compression_opts=4)
        g_sm.create_dataset("reconstructed_angle_rad", data=s_recon, compression="gzip", compression_opts=4)

        g_sq = g_rss.create_group("segment_quaternions")
        _write_str_array(g_sq, "segment_names", segments)
        g_sq.create_dataset("quaternion_wxyz", data=s_quat, compression="gzip", compression_opts=4)
        g_sq.create_dataset("reconstructed_coeff_xyz", data=s_coeff, compression="gzip", compression_opts=4)

        g_sa = g_rss.create_group("segment_axes")
        _write_str_array(g_sa, "segment_names", segments)
        g_sa.create_dataset("axes_xyz", data=s_axes)

        # 5. Important run_record JSONs (drops poincare/, transfer_entropy/, analysis.json)
        g_rr = g_rss.create_group("run_record")
        str_dt = h5py.string_dtype(encoding="utf-8")
        g_rr.create_dataset("manifest_json", data=json.dumps(manifest), dtype=str_dt)
        g_rr.create_dataset("rss_metrics_json", data=json.dumps(rss_metrics), dtype=str_dt)
        g_rr.create_dataset("ssa_diagnostics_json", data=json.dumps(ssa_diag), dtype=str_dt)
        g_rr.create_dataset("profiles_json", data=json.dumps(profiles), dtype=str_dt)
        g_rr.create_dataset("export_window_json", data=json.dumps(export_window), dtype=str_dt)

    return out_h5


def main() -> None:
    parser = argparse.ArgumentParser(description="Build enriched HDF5 from RSS export + original H5 raw data & metadata.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--export-dir", help="Extracted RSS export directory")
    src.add_argument("--zip", dest="zip_path", help="RSS export .zip file (extracted to temp dir automatically)")
    parser.add_argument("--meta-json", required=True, help="Companion .meta.json from 02_export / 03_runner")
    parser.add_argument("--out", default=None, help="Output .h5 path (default: sandbox/exports/<export_name>_enriched.h5)")
    args = parser.parse_args()

    meta_path = Path(args.meta_json)
    if args.zip_path:
        zp = Path(args.zip_path)
        out_h5 = Path(args.out) if args.out else zp.with_name(zp.stem + "_enriched.h5")
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(tmp)
            build_enriched_h5(Path(tmp), meta_path, out_h5)
    else:
        ed = Path(args.export_dir)
        out_h5 = Path(args.out) if args.out else ed.with_name(ed.name + "_enriched.h5")
        build_enriched_h5(ed, meta_path, out_h5)

    size_kb = out_h5.stat().st_size / 1024
    print(f"\nBuilt Enriched HDF5 -> {out_h5} ({size_kb:.1f} KB)")
    with h5py.File(out_h5, "r") as f:
        print("Root attrs:", dict(f.attrs))
        def show(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  DS  /{name:42s} shape={str(obj.shape):16s} dtype={obj.dtype}")
            else:
                attrs = f" attrs={list(obj.attrs.keys())}" if len(obj.attrs) else ""
                print(f"  GRP /{name}{attrs}")
        f.visititems(show)


if __name__ == "__main__":
    main()
