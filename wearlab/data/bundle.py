"""Build and load minimal 7-file CSV + JSON clean RSS bundles."""

from __future__ import annotations

from dataclasses import dataclass
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from wearlab.io.dataset import load_metadata


@dataclass
class CleanBundle:
    """Loaded minimal 7-file RSS + raw IMU clean bundle."""

    root: Path
    metadata: dict
    phase_markers: pd.DataFrame
    raw_imu: pd.DataFrame
    joint_rotations: pd.DataFrame
    segment_modes: pd.DataFrame
    segment_quaternions: pd.DataFrame
    segment_axes: pd.DataFrame

    @property
    def set_id(self) -> str:
        return str(self.metadata["set"]["set_id"])

    @property
    def n_samples(self) -> int:
        return len(self.joint_rotations)


def _to_python(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    return obj


def build_clean_bundle(
    rss_export_source: str | Path,
    export_window: dict,
    out_dir: str | Path,
    data_dir: str | Path = "dataset",
) -> Path:
    """Package raw H5 IMU + metadata + aligned markers + RSS limb_angle_modes into 7 flat files.

    `rss_export_source` may be either an extracted RSS export directory or a `.zip` file.
    """
    src = Path(rss_export_source)
    if src.is_file() and src.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(tmp)
            return build_clean_bundle(Path(tmp), export_window, out_dir, data_dir=data_dir)

    lam_dir = src / "limb_angle_modes"
    rr_dir = src / "run_record"
    set_id = export_window["set_id"]

    jr_df = pd.read_csv(lam_dir / "joint_rotations.csv")
    T_rss = len(jr_df)
    exp_i0 = int(export_window.get("exported_start_idx", 0))
    exp_i1 = int(export_window.get("exported_end_idx", exp_i0 + T_rss))

    bundle = load_metadata(data_dir)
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

    set_row = bundle.sets[bundle.sets["set_id"] == set_id].iloc[0]
    if "tier" in set_row:
        set_meta["tier"] = int(set_row["tier"])
    pid = set_meta["participant_id"]
    p_rows = bundle.participants[bundle.participants["participant_id"] == pid]
    if len(p_rows) and "name" in p_rows.columns:
        part_meta["name"] = str(p_rows.iloc[0]["name"])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Combined metadata.json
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
    (out_path / "metadata.json").write_text(json.dumps(combined_meta, indent=2), encoding="utf-8")

    # 2. Aligned phase_markers.csv
    pm = bundle.phase_markers
    pm_sub = pm[(pm["set_id"] == set_id) & (pm["imu_idx"] >= exp_i0) & (pm["imu_idx"] <= exp_i1)].sort_values("imu_idx")
    pd.DataFrame(
        {
            "lift_id": pm_sub["lift_id"].astype(int).values,
            "marker_name": pm_sub["marker_name"].astype(str).values,
            "local_imu_idx": (pm_sub["imu_idx"].values - exp_i0).astype(int),
            "local_time_s": np.round((pm_sub["imu_idx"].values - exp_i0) / 100.0, 3),
            "global_imu_idx": pm_sub["imu_idx"].astype(int).values,
            "sd_ms": np.round(pm_sub["sd_ms"].values, 1),
            "n_annotators": pm_sub["n_annotators"].astype(int).values,
        }
    ).to_csv(out_path / "phase_markers.csv", index=False)

    # 3. Clean raw_imu.csv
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
    pd.DataFrame(raw_cols).to_csv(out_path / "raw_imu.csv", index=False, float_format="%.4f")

    # 4-7. Core RSS limb_angle_modes CSVs
    for fname in ("joint_rotations.csv", "segment_modes.csv", "segment_quaternions.csv", "segment_axes.csv"):
        shutil.copy2(lam_dir / fname, out_path / fname)

    return out_path


def load_clean_bundle(bundle_dir: str | Path) -> CleanBundle:
    """Load a 7-file clean RSS bundle folder back into memory."""
    root = Path(bundle_dir)
    return CleanBundle(
        root=root,
        metadata=json.loads((root / "metadata.json").read_text(encoding="utf-8")),
        phase_markers=pd.read_csv(root / "phase_markers.csv"),
        raw_imu=pd.read_csv(root / "raw_imu.csv"),
        joint_rotations=pd.read_csv(root / "joint_rotations.csv"),
        segment_modes=pd.read_csv(root / "segment_modes.csv"),
        segment_quaternions=pd.read_csv(root / "segment_quaternions.csv"),
        segment_axes=pd.read_csv(root / "segment_axes.csv"),
    )


def list_bundles(rss_root: str | Path = "dataset/rss") -> list[Path]:
    """Return sorted list of valid clean RSS bundle directories under `rss_root`."""
    p = Path(rss_root)
    if not p.exists():
        return []
    return sorted(d for d in p.iterdir() if d.is_dir() and (d / "metadata.json").exists())
