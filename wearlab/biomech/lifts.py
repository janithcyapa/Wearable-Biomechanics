"""Clean & Jerk lift extraction, phase segmentation, and time-normalization."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from wearlab.io.dataset import SetRecording

CANONICAL_PHASES: list[tuple[str, str, str]] = [
    ("setup", "first_pull", "1. Setup"),
    ("first_pull", "second_pull", "2. 1st Pull"),
    ("second_pull", "clean", "3. 2nd Pull"),
    ("clean", "intermediate_rest", "4. Clean/Catch"),
    ("intermediate_rest", "jerk_split", "5. Jerk Dip/Drive"),
    ("jerk_split", "jerk_recovery", "6. Jerk Split"),
    ("jerk_recovery", "overhead_hold", "7. Recovery"),
    ("overhead_hold", "descend", "8. Overhead Hold"),
    ("descend", "post_rest", "9. Descend"),
]


def resample_segment(seg: np.ndarray, n_points: int = 100) -> np.ndarray:
    """Resample a (T, C) segment to a fixed normalized time grid (n_points, C)."""
    t_orig = np.linspace(0.0, 1.0, seg.shape[0])
    t_new = np.linspace(0.0, 1.0, n_points)
    return np.column_stack([np.interp(t_new, t_orig, seg[:, c]) for c in range(seg.shape[1])])


def extract_lifts(
    rec: SetRecording,
    phase_markers: pd.DataFrame,
    start_marker: str = "first_pull",
    end_marker: str = "descend",
    n_points: Optional[int] = None,
    modality: str = "all",
    demean: bool = True,
) -> list[dict]:
    """Slice all complete lifts from a SetRecording using consensus phase markers.

    Parameters
    ----------
    modality : {'all', 'accel', 'gyro', 'accel_mag', 'gyro_mag'}
    n_points : if given, linearly resample each lift to (n_points, C).
    """
    pms = phase_markers[phase_markers["set_id"] == rec.set_id]
    piv = pms.pivot_table(index="lift_id", columns="marker_name", values="imu_idx", aggfunc="first")

    if modality == "all":
        X = rec.flat_all()
    elif modality == "accel":
        X = rec.flat_accel()
    elif modality == "gyro":
        X = rec.flat_gyro()
    elif modality == "accel_mag":
        X = np.linalg.norm(rec.accel, axis=-1)
    elif modality == "gyro_mag":
        X = np.linalg.norm(rec.gyro, axis=-1)
    else:
        raise ValueError(f"Unknown modality '{modality}'.")

    lifts = []
    for lid, row in piv.iterrows():
        if start_marker not in row or end_marker not in row:
            continue
        if pd.isna(row[start_marker]) or pd.isna(row[end_marker]):
            continue
        i0, i1 = int(row[start_marker]), int(row[end_marker])
        if not (0 <= i0 < i1 <= rec.n_samples):
            continue
        seg = X[i0:i1].copy()
        if demean:
            seg = seg - np.nanmean(seg, axis=0, keepdims=True)
        if n_points is not None:
            seg = resample_segment(seg, n_points=n_points)
        lifts.append(
            {
                "set_id": rec.set_id,
                "lift_id": int(lid),
                "start_idx": i0,
                "end_idx": i1,
                "duration_s": (i1 - i0) / rec.fs_hz,
                "data": seg,
            }
        )
    return lifts


def extract_phase_segments(
    rec: SetRecording,
    phase_markers: pd.DataFrame,
    phases: Optional[list[tuple[str, str, str]]] = None,
    modality: str = "all",
    demean_set: bool = True,
) -> dict[str, list[np.ndarray]]:
    """Group segments by canonical lift phase for a SetRecording."""
    phases = phases or CANONICAL_PHASES
    pms = phase_markers[phase_markers["set_id"] == rec.set_id]
    piv = pms.pivot_table(index="lift_id", columns="marker_name", values="imu_idx", aggfunc="first")

    X = rec.flat_all() if modality == "all" else (rec.flat_accel() if modality == "accel" else rec.flat_gyro())
    if demean_set:
        X = X - np.nanmean(X, axis=0, keepdims=True)

    out: dict[str, list[np.ndarray]] = {label: [] for _, _, label in phases}
    for _, row in piv.iterrows():
        for m0, m1, label in phases:
            if m0 in row and m1 in row and pd.notna(row[m0]) and pd.notna(row[m1]):
                i0, i1 = int(row[m0]), int(row[m1])
                if 0 <= i0 < i1 <= rec.n_samples and (i1 - i0) >= 5:
                    out[label].append(X[i0:i1])
    return out
