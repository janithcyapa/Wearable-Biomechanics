"""Tier-aware HDF5 & CSV loaders for wearable multi-IMU datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import h5py
import numpy as np
import pandas as pd

from wearlab.imu.kinematics import interp_nans_matrix


@dataclass(frozen=True)
class DatasetBundle:
    """Loaded metadata tables for a wearable dataset root."""

    root: Path
    sets: pd.DataFrame
    participants: pd.DataFrame
    devices: pd.DataFrame
    phase_markers: pd.DataFrame

    @property
    def merged_sets(self) -> pd.DataFrame:
        """Sets joined with participant metadata and relative load (% PB)."""
        df = self.sets.merge(self.participants, on="participant_id", how="left")
        if "load_kg" in df.columns and "best_weight_kg" in df.columns:
            df["rel_load_pct"] = 100.0 * df["load_kg"] / df["best_weight_kg"]
        return df


@dataclass
class SetRecording:
    """Single multi-IMU recording loaded from an HDF5 set file."""

    set_id: str
    time_s: np.ndarray        # (T,)
    accel: np.ndarray         # (T, S, 3) in m/s^2
    gyro: np.ndarray          # (T, S, 3) in deg/s
    sensor_names: list[str]   # length S
    axis_names: list[str]     # length 3
    fs_hz: float = 100.0

    @property
    def n_samples(self) -> int:
        return int(self.accel.shape[0])

    @property
    def n_sensors(self) -> int:
        return int(self.accel.shape[1])

    def sensor_index(self, short_code: str) -> int:
        return self.sensor_names.index(short_code)

    def flat_accel(self) -> np.ndarray:
        """Return accel reshaped to (T, S*3)."""
        return self.accel.reshape(self.n_samples, -1)

    def flat_gyro(self) -> np.ndarray:
        """Return gyro reshaped to (T, S*3)."""
        return self.gyro.reshape(self.n_samples, -1)

    def flat_all(self) -> np.ndarray:
        """Return concatenated [accel, gyro] reshaped to (T, S*6)."""
        return np.hstack([self.flat_accel(), self.flat_gyro()])


def _resolve_root(data_dir: str | Path = "dataset") -> Path:
    p = Path(data_dir)
    if p.exists():
        return p
    alt = Path("..") / data_dir
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Dataset directory not found at '{p}' or '{alt}'.")


def load_metadata(data_dir: str | Path = "dataset") -> DatasetBundle:
    """Load sets, participants, devices, and phase markers CSVs."""
    root = _resolve_root(data_dir)
    return DatasetBundle(
        root=root,
        sets=pd.read_csv(root / "sets_summary.csv"),
        participants=pd.read_csv(root / "participant_summary.csv"),
        devices=pd.read_csv(root / "device_summary.csv"),
        phase_markers=pd.read_csv(root / "phase_markers_summary.csv"),
    )


def list_sets(
    data_dir: str | Path = "dataset",
    tier: Optional[int | Iterable[int]] = None,
    participant_id: Optional[str | Iterable[str]] = None,
    video_only: bool = False,
) -> pd.DataFrame:
    """Filter sets by tier (1/2/3), participant_id, or reference video availability."""
    df = load_metadata(data_dir).merged_sets
    if tier is not None:
        tiers = [tier] if isinstance(tier, int) else list(tier)
        df = df[df["tier"].isin(tiers)]
    if participant_id is not None:
        pids = [participant_id] if isinstance(participant_id, str) else list(participant_id)
        df = df[df["participant_id"].isin(pids)]
    if video_only and "reference_video_available" in df.columns:
        df = df[df["reference_video_available"] == True]  # noqa: E712
    return df.reset_index(drop=True)


def load_set(
    set_id: str,
    data_dir: str | Path = "dataset",
    interpolate_nans: bool = False,
    dtype: np.dtype = np.float64,
) -> SetRecording:
    """Load a single set HDF5 file into a SetRecording."""
    root = _resolve_root(data_dir)
    fp = root / "sets" / f"{set_id}.h5"
    with h5py.File(fp, "r") as f:
        time_s = f["imu_data/time_s"][:].astype(np.float64)
        accel = f["imu_data/accel"][:].astype(dtype)
        gyro = f["imu_data/gyro"][:].astype(dtype)
        sensors = [s.decode() for s in f["imu_data/sensor_names"][:]]
        axes = [a.decode() for a in f["imu_data/axis_names"][:]]

    if interpolate_nans:
        T, S, C = accel.shape
        accel = interp_nans_matrix(accel.reshape(T, S * C)).reshape(T, S, C)
        gyro = interp_nans_matrix(gyro.reshape(T, S * C)).reshape(T, S, C)

    dt = float(np.median(np.diff(time_s))) if len(time_s) > 1 else 0.01
    fs_hz = round(1.0 / dt, 2) if dt > 0 else 100.0
    return SetRecording(
        set_id=set_id,
        time_s=time_s,
        accel=accel,
        gyro=gyro,
        sensor_names=sensors,
        axis_names=axes,
        fs_hz=fs_hz,
    )


def sensor_health(rec: SetRecording, flat_std_thresh: float = 1e-4) -> pd.DataFrame:
    """Audit every sensor in a SetRecording for missing (all-NaN), partial-NaN, or flatline faults."""
    rows = []
    for i, name in enumerate(rec.sensor_names):
        ai, gi = rec.accel[:, i, :], rec.gyro[:, i, :]
        all_nan = bool(np.isnan(ai).all() or np.isnan(gi).all())
        any_nan = bool(np.isnan(ai).any() or np.isnan(gi).any())
        std_a = float(np.nanstd(ai)) if not np.isnan(ai).all() else np.nan
        std_g = float(np.nanstd(gi)) if not np.isnan(gi).all() else np.nan
        is_flat = (not all_nan) and ((std_a < flat_std_thresh) or (std_g < flat_std_thresh))
        if all_nan:
            status = "missing"
        elif any_nan:
            status = "partial_nan"
        elif is_flat:
            status = "flatline"
        else:
            status = "ok"
        rows.append(
            {
                "sensor": name,
                "status": status,
                "nan_frames": int(np.isnan(ai).any(axis=1).sum()),
                "std_accel": std_a,
                "std_gyro": std_g,
            }
        )
    return pd.DataFrame(rows)
