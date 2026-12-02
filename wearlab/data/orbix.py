"""OrbiX 157-column CSV export utilities with boundary padding for phase markers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wearlab.io.dataset import SetRecording

MARKER_ORDER = [
    "start",
    "setup",
    "first_pull",
    "second_pull",
    "clean",
    "intermediate_rest",
    "jerk_split",
    "jerk_recovery",
    "overhead_hold",
    "descend",
    "post_rest",
    "end",
]

PHASE_SPANS: dict[str, tuple[str, str]] = {
    MARKER_ORDER[i]: (MARKER_ORDER[i], MARKER_ORDER[i + 1])
    for i in range(len(MARKER_ORDER) - 1)
}

AX_ORDER = ["AX", "AY", "AZ", "GX", "GY", "GZ"]


def build_orbix_column_map(devices_df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return ordered list of (short_code, orbix_prefix) matching OrbiX 157-col CSV order."""
    entries = []
    for _, row in devices_df.iterrows():
        raw_id = str(row["device_id"]).strip()
        node_num = int(raw_id.split("/")[0])
        imu_idx = int(row["imu_index"])
        prefix = f"OrbiX-Node-{node_num}_IMU{imu_idx}"
        entries.append((str(row["short_code"]).strip(), prefix, str(node_num), imu_idx))
    entries.sort(key=lambda item: (item[2], item[3]))
    return [(sc, pref) for sc, pref, _, _ in entries]


def parse_lifts_arg(lifts_str: str, available_lifts: list[int]) -> list[int]:
    """Parse '2', '1-3', or '1,3,5' into sorted unique available lift IDs."""
    selected: set[int] = set()
    for part in lifts_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            selected.update(range(int(a), int(b) + 1))
        else:
            selected.add(int(part))
    valid = sorted(l for l in selected if l in available_lifts)
    if not valid:
        raise ValueError(f"No requested lifts {sorted(selected)} found in available {available_lifts}.")
    return valid


def parse_phases_arg(phases_str: str) -> tuple[str, str]:
    """Parse phase spec ('first_pull', 'first_pull:clean') into (start_marker, end_marker)."""
    if ":" in phases_str:
        p0, p1 = [p.strip() for p in phases_str.split(":", 1)]
        if p0 not in PHASE_SPANS or p1 not in PHASE_SPANS:
            raise ValueError(f"Unknown phase in '{phases_str}'. Valid: {list(PHASE_SPANS.keys())}")
        return PHASE_SPANS[p0][0], PHASE_SPANS[p1][1]

    parts = [p.strip() for p in phases_str.split(",") if p.strip()]
    for p in parts:
        if p not in PHASE_SPANS:
            raise ValueError(f"Unknown phase '{p}'. Valid: {list(PHASE_SPANS.keys())}")
    start_m = min((PHASE_SPANS[p][0] for p in parts), key=lambda m: MARKER_ORDER.index(m))
    end_m = max((PHASE_SPANS[p][1] for p in parts), key=lambda m: MARKER_ORDER.index(m))
    return start_m, end_m


def compute_pad_samples(
    sd_ms: float | None,
    fs_hz: float = 100.0,
    pad_mode: str = "fixed",
    pad_ms: float = 300.0,
    k_sigma: float = 2.0,
    min_pad_ms: float = 200.0,
    max_pad_ms: float = 500.0,
) -> tuple[int, float]:
    """Return (pad_samples, pad_ms_applied) for a boundary marker."""
    if pad_mode == "none":
        return 0, 0.0
    if pad_mode == "fixed":
        ms = float(pad_ms)
    elif pad_mode == "adaptive":
        if sd_ms is None or np.isnan(sd_ms):
            ms = float(pad_ms)
        else:
            ms = float(np.clip(k_sigma * sd_ms, min_pad_ms, max_pad_ms))
    else:
        raise ValueError(f"Unknown pad_mode '{pad_mode}'.")
    return int(round(ms * fs_hz / 1000.0)), round(ms, 1)


def export_slice_to_orbix_csv(
    rec: SetRecording,
    orbix_map: list[tuple[str, str]],
    i0: int,
    i1: int,
    out_csv: str | Path,
    meta_info: dict | None = None,
) -> Path:
    """Write [i0:i1] slice of SetRecording to OrbiX 157-column CSV (+ optional .meta.json)."""
    out_path = Path(out_csv)
    n_rows = i1 - i0
    cols: dict[str, np.ndarray] = {"Timestamp": np.arange(1, n_rows + 1, dtype=np.int64)}

    for short_code, prefix in orbix_map:
        s_idx = rec.sensor_index(short_code)
        vals = np.hstack([rec.accel[i0:i1, s_idx, :], rec.gyro[i0:i1, s_idx, :]])
        for c_i, ax in enumerate(AX_ORDER):
            cols[f"{prefix}_{ax}"] = vals[:, c_i]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(out_path, index=False, float_format="%.3f")

    if meta_info is not None:
        out_path.with_suffix(".meta.json").write_text(json.dumps(meta_info, indent=2), encoding="utf-8")
    return out_path
