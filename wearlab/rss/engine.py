"""Local, zero-SSA/TE/Poincare RSS engine built into wearlab.

Mathematically identical to the team's production RSS backend (`rss-human-v2` + `rss-x-up-v1`),
running directly on in-memory `SetRecording` slices from `dataset/sets/*.h5` and saving minimal
7-file clean CSV+JSON bundles.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from wearlab.data.orbix import compute_pad_samples
from wearlab.io.dataset import DatasetBundle, SetRecording, load_metadata, load_set
from wearlab.rss._core.axes import source_axes_from_direction_cosines
from wearlab.rss._core.model import quaternion_conjugate, quaternion_multiply
from wearlab.rss._core.solver import RSSConfig, fit_rss

G = 9.80665
INITIAL_WEIGHT_MATRIX = (
    (-0.4779489885, -0.5421200170, -0.6911372162),
    (-0.5983844737, 0.7769586228, -0.1956305705),
    (0.6430402679, 0.3200643460, -0.6957427889),
)
AXIS_NAMES = ("flexion_extension", "axial_rotation", "abduction_adduction")
AUTOMATIC_QUIET_FRACTION = 0.95
MIN_FLAT_SECONDS = 0.5
START_FLAT_ONSET_LIMIT_SECONDS = 1.0
_EPS = 1e-12

# Exact mapping from `rss-human-v2` `deviceN_IMUk` prefix -> `dataset/device_summary.csv` short code
PREFIX_TO_SHORT_CODE: dict[str, str] = {
    "device1_IMU1": "RKP", "device1_IMU2": "RHD",
    "device2_IMU1": "REP", "device2_IMU2": "RSD",
    "device3_IMU1": "LKP", "device3_IMU2": "LHD",
    "device4_IMU1": "LEP", "device4_IMU2": "LSD",
    "device5_IMU1": "LHP", "device5_IMU2": "RHP", "device5_IMU3": "LS",
    "device6_IMU1": "RWD", "device6_IMU2": "RWP", "device6_IMU3": "RED",
    "device7_IMU1": "LWD", "device7_IMU2": "LWP", "device7_IMU3": "LED",
    "device8_IMU1": "LAD", "device8_IMU2": "LAP", "device8_IMU3": "LKD",
    "device9_IMU1": "LSP", "device9_IMU2": "RSP", "device9_IMU3": "US",
    "device10_IMU1": "RAD", "device10_IMU2": "RAP", "device10_IMU3": "RKD",
}


def load_builtin_profiles() -> dict[str, Any]:
    """Load the bundled immutable `rss-human-v2` & `rss-x-up-v1` profiles."""
    p = Path(__file__).resolve().parent / "profiles.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _quaternion_to_matrix_wxyz(quaternion: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=float)
    q = q / max(float(np.linalg.norm(q)), _EPS)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _quat_average(quaternions: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternions, dtype=float)
    ref = q[0]
    aligned = np.where((q @ ref)[:, None] < 0.0, -q, q)
    avg = np.mean(aligned, axis=0)
    return avg / max(float(np.linalg.norm(avg)), _EPS)


def _so3_log(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), _EPS)
    q = np.where(q[..., :1] < 0, -q, q)
    w = np.clip(q[..., 0], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(np.maximum(1.0 - w * w, 0.0))
    small = s < 1e-8
    axis = np.where(
        small[..., None],
        np.array([1.0, 0.0, 0.0]),
        q[..., 1:] / np.where(small[..., None], 1.0, s[..., None]),
    )
    return axis * angle[..., None]


def _so3_unwrap(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float).copy()
    for i in range(1, len(r)):
        d = r[i] - r[i - 1]
        n = float(np.linalg.norm(d))
        if n > np.pi:
            r[i] -= 2.0 * np.pi * (d / max(n, _EPS))
    return r


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    a = np.asarray(source, dtype=float)
    a /= max(float(np.linalg.norm(a)), _EPS)
    b = np.asarray(target, dtype=float)
    b /= max(float(np.linalg.norm(b)), _EPS)
    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.eye(3)
    if dot < -1.0 + 1e-10:
        cand = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(cand, a))) > 0.9:
            cand = np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, cand)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
    return np.eye(3) + skew + skew @ skew * ((1.0 - dot) / max(float(np.dot(cross, cross)), _EPS))


def _partial_mount_matrix(segment: str, neutral_acc: np.ndarray) -> np.ndarray:
    measured = np.mean(neutral_acc, axis=0)
    base = _rotation_between(measured, np.array([0.0, 0.0, -1.0]))
    if not segment.endswith("ankle_to_foot"):
        return base
    mapped_x = base @ np.array([1.0, 0.0, 0.0])
    horizontal = mapped_x.copy()
    horizontal[2] = 0.0
    if np.linalg.norm(horizontal) < 1e-8:
        return base
    horizontal /= np.linalg.norm(horizontal)
    desired = np.array([0.0, -1.0, 0.0])
    angle = math.atan2(float(np.cross(horizontal, desired)[2]), float(np.dot(horizontal, desired)))
    c, s = math.cos(angle), math.sin(angle)
    yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return yaw @ base


def _detect_neutral_interval(segments: dict[str, dict[str, np.ndarray]], fs: float) -> tuple[tuple[int, int] | None, dict]:
    n = min(len(v["gyro_deg_s"]) for v in segments.values())
    gyro_norms = np.stack([np.linalg.norm(v["gyro_deg_s"][:n], axis=1) for v in segments.values()])
    baselines = np.percentile(gyro_norms, 5.0, axis=1, keepdims=True)
    residual = np.maximum(0.0, gyro_norms - baselines)
    gyro_score = np.median(residual, axis=0)
    gyro_magnitude = np.median(gyro_norms, axis=0)
    acc_errors = np.stack([np.abs(np.linalg.norm(v["acc"][:n], axis=1) - G) for v in segments.values()])
    acc_score = np.median(acc_errors, axis=0)
    quiet = (gyro_score < 4.0) & (gyro_magnitude < 5.0) & (acc_score < 2.0)

    minimum = max(4, int(round(MIN_FLAT_SECONDS * fs)))
    onset_limit = min(n, int(round(START_FLAT_ONSET_LIMIT_SECONDS * fs)))
    search_end = min(n, onset_limit + minimum)
    cand = (
        np.convolve(quiet[:search_end].astype(float), np.ones(minimum), mode="valid") / minimum
        if search_end >= minimum
        else np.array([], dtype=float)
    )
    eligible = np.flatnonzero(cand >= AUTOMATIC_QUIET_FRACTION)
    eligible = eligible[eligible <= onset_limit]
    if len(eligible):
        start = int(eligible[0])
        end = start + minimum
        while start > 0 and quiet[start - 1]:
            start -= 1
        while end < n and quiet[end]:
            end += 1
        return (start, end), {"source": "automatic_start_flat", "applied": True, "start": start, "end": end}
    return None, {"source": "none", "applied": False, "reason": "no_flat_region_at_start"}


def _make_rss_config(epochs: int, device: str) -> RSSConfig:
    return RSSConfig(
        epochs=int(epochs),
        optimizer="sgd",
        learning_rate=1e-1,
        learning_rate_end=1e-3,
        sgd_momentum=0.9,
        loss_type="lagged_cross_correlation",
        separation_weight=1.0,
        lags=(0,),
        matrix_parameterization="so3",
        observer_signal_model="euler",
        initial_weight_matrix=INITIAL_WEIGHT_MATRIX,
        orthogonality_weight=0.0,
        reconstruction_weight=0.0,
        convergence_tol=0.0,
        eps=1e-24,
        quaternion_eps=1e-24,
        device=device,
        pso_seed=0,
        ksg_subsample_seed=0,
    )


def _extract_segment_inputs(
    rec: SetRecording,
    i0: int,
    i1: int,
    mapping_payload: dict[str, Any],
) -> tuple[dict[str, dict[str, np.ndarray]], list[str]]:
    """Map slice [i0:i1] of SetRecording onto usable 18 RSS segments (with backup sensor fallback)."""
    segments: dict[str, dict[str, np.ndarray]] = {}
    missing: list[str] = []

    for seg_name, spec in mapping_payload["segments"].items():
        candidates = [spec["sensor_prefix"]] + list(spec.get("backup_sensor_prefixes") or [])
        chosen_acc = None
        chosen_gyr = None
        for pref in candidates:
            sc = PREFIX_TO_SHORT_CODE.get(pref)
            if sc is None or sc not in rec.sensor_names:
                continue
            s_idx = rec.sensor_index(sc)
            acc = rec.accel[i0:i1, s_idx, :].astype(np.float64)
            gyr = rec.gyro[i0:i1, s_idx, :].astype(np.float64)
            if np.isnan(acc).all() or np.isnan(gyr).all():
                continue
            if np.nanstd(acc) < 1e-4 or np.nanstd(gyr) < 1e-4:
                continue
            # Interpolate isolated partial NaNs if present
            if np.isnan(acc).any() or np.isnan(gyr).any():
                idx = np.arange(len(acc))
                for c in range(3):
                    for arr in (acc, gyr):
                        m = np.isnan(arr[:, c])
                        if m.any() and not m.all():
                            arr[m, c] = np.interp(idx[m], idx[~m], arr[~m, c])
            chosen_acc, chosen_gyr = acc, gyr
            break
        if chosen_acc is None:
            missing.append(seg_name)
        else:
            segments[seg_name] = {"acc": chosen_acc, "gyro_deg_s": chosen_gyr}

    return segments, missing


def run_rss_on_slice(
    rec: SetRecording,
    i0: int,
    i1: int,
    *,
    epochs: int = 250,
    device: str = "cpu",
    profiles: dict[str, Any] | None = None,
    on_segment: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run local zero-SSA RSS on `rec[i0:i1]` and return DataFrames + QC metrics."""
    prof = profiles or load_builtin_profiles()
    mapping_payload = prof["mapping_profile"]["payload"]
    mounting_payload = prof["mounting_profile"]["payload"]
    fs = float(rec.fs_hz)

    segments, missing_segments = _extract_segment_inputs(rec, i0, i1, mapping_payload)
    if not segments:
        raise RuntimeError(f"No usable IMU segments in {rec.set_id}[{i0}:{i1}].")

    interval, calibration = _detect_neutral_interval(segments, fs)
    has_cal = interval is not None
    neutral_start, neutral_end = interval if has_cal else (0, 0)
    n = i1 - i0
    time_seconds = np.arange(n, dtype=float) / fs

    rss_config = _make_rss_config(epochs=epochs, device=device)
    np.random.seed(0)
    torch.manual_seed(0)

    observed_by_seg: dict[str, np.ndarray] = {}
    modes_by_seg: dict[str, np.ndarray] = {}
    axes_by_seg: dict[str, np.ndarray] = {}
    quats_by_seg: dict[str, np.ndarray] = {}
    coeffs_by_seg: dict[str, np.ndarray] = {}
    quality_by_seg: dict[str, str] = {}
    rss_metrics: dict[str, Any] = {}

    mounting_segments = mounting_payload["segments"]
    total = len(segments)

    for idx, (seg, vals) in enumerate(segments.items(), start=1):
        if on_segment:
            on_segment(idx, total, seg)
        gyro_deg = vals["gyro_deg_s"][:n]
        bias_deg = np.median(gyro_deg[neutral_start:neutral_end], axis=0) if has_cal else np.zeros(3)
        gyro_sensor = np.radians(gyro_deg - bias_deg)

        mount = mounting_segments.get(seg) or {}
        q_mount = mount.get("sensor_to_segment_quaternion_wxyz")
        if q_mount is not None:
            s2s = _quaternion_to_matrix_wxyz(q_mount)
            quality = str(mount.get("quality") or "derived_x_up_unverified")
        elif has_cal:
            s2s = _partial_mount_matrix(seg, vals["acc"][neutral_start:neutral_end])
            quality = "approximate_partial"
        else:
            s2s = np.eye(3)
            quality = "uncalibrated_sensor_frame"

        gyro_seg = (s2s @ gyro_sensor.T).T
        integrated = (np.cumsum(gyro_seg, axis=0) / fs).T  # (3, n), no SSA

        res = fit_rss(integrated, rss_config, sample_interval_seconds=1.0 / fs)
        order = np.argsort(np.sqrt(np.mean(np.square(res.source_angles), axis=1)))[::-1]

        modes_by_seg[seg] = res.source_angles[order]
        axes_by_seg[seg] = source_axes_from_direction_cosines(res.recovery_matrix)[order]
        observed_by_seg[seg] = res.reconstructed_observer_angles
        quats_by_seg[seg] = np.asarray(res.composed_source_quaternions, dtype=float)
        coeffs_by_seg[seg] = np.asarray(res.reconstructed_observer_coefficients, dtype=float)
        quality_by_seg[seg] = quality
        rss_metrics[seg] = {
            "best_epoch": int(res.best_epoch),
            "best_loss": float(res.best_loss),
            "reconstruction_mean_error_rad": float(res.reconstruction_mean_error_rad),
            "reconstruction_max_error_rad": float(res.reconstruction_max_error_rad),
            "mounting_quality": quality,
        }

    # Build segment_modes, segment_quaternions, segment_axes DataFrames
    seg_cols: dict[str, Any] = {"frame": np.arange(n), "time_seconds": time_seconds}
    quat_cols: dict[str, Any] = {"frame": np.arange(n), "time_seconds": time_seconds}
    axes_rows = []
    for seg, modes in modes_by_seg.items():
        for a_i in range(3):
            seg_cols[f"{seg}_mode_{a_i + 1}"] = modes[a_i]
        seg_cols[f"{seg}_reconstructed_angle"] = np.linalg.norm(observed_by_seg[seg], axis=0)
        q = quats_by_seg[seg]
        for c_i, lbl in enumerate(("qw", "qx", "qy", "qz")):
            quat_cols[f"{seg}_{lbl}"] = q[:, c_i]
        rc = coeffs_by_seg[seg]
        for c_i, lbl in enumerate(("x", "y", "z")):
            quat_cols[f"{seg}_reconstructed_coefficient_{lbl}"] = rc[c_i]
        for m_i, ax_v in enumerate(axes_by_seg[seg], start=1):
            axes_rows.append({"segment": seg, "mode": m_i, "x": ax_v[0], "y": ax_v[1], "z": ax_v[2]})

    # Compute 13 parent-child joint rotations
    joint_cols: dict[str, Any] = {"frame": np.arange(n), "time_seconds": time_seconds}
    joints_def = mapping_payload.get("joints") or {}
    joint_axes_def = mapping_payload.get("joint_axes") or {}
    for joint, defn in joints_def.items():
        parent, child = defn["parent_segment"], defn["child_segment"]
        if parent not in quats_by_seg or child not in quats_by_seg:
            continue
        q_p, q_c = quats_by_seg[parent], quats_by_seg[child]
        rel = np.asarray(quaternion_multiply(quaternion_conjugate(q_p), q_c), dtype=float)
        if has_cal:
            neutral_q = _quat_average(rel[neutral_start:neutral_end])
            rel = np.asarray(quaternion_multiply(quaternion_conjugate(neutral_q), rel), dtype=float)
        vecs = _so3_unwrap(_so3_log(rel))
        ax_cfg = joint_axes_def.get(child) or {}
        ax_mat = np.asarray([ax_cfg.get(nm, np.eye(3)[k]) for k, nm in enumerate(AXIS_NAMES)], dtype=float)
        ax_mat /= np.maximum(np.linalg.norm(ax_mat, axis=1, keepdims=True), _EPS)
        comp_deg = np.degrees(vecs @ ax_mat.T)
        mag_deg = np.degrees(np.linalg.norm(vecs, axis=1))
        rows = np.column_stack((rel, comp_deg, mag_deg))
        for col_name, col_vals in zip(
            ("qw", "qx", "qy", "qz", "flexion_extension_deg", "axial_rotation_deg", "abduction_adduction_deg", "magnitude_deg"),
            rows.T,
        ):
            joint_cols[f"{joint}_{col_name}"] = col_vals

    return {
        "joint_rotations": pd.DataFrame(joint_cols),
        "segment_modes": pd.DataFrame(seg_cols),
        "segment_quaternions": pd.DataFrame(quat_cols),
        "segment_axes": pd.DataFrame(axes_rows),
        "rss_metrics": rss_metrics,
        "calibration": calibration,
        "missing_segments": missing_segments,
        "profiles": prof,
    }


def _py_val(v: Any) -> Any:
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def run_rss_for_lift(
    set_id: str,
    lift_id: int,
    out_dir: str | Path,
    *,
    bundle: DatasetBundle | None = None,
    rec: SetRecording | None = None,
    data_dir: str | Path = "dataset",
    start_marker: str = "start",
    end_marker: str = "end",
    pad_mode: str = "fixed",
    buffer_ms: float = 500.0,
    epochs: int = 250,
    device: str = "cpu",
    on_segment: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Run local zero-SSA RSS on one lift and write the minimal 7-file clean CSV+JSON bundle."""
    bundle = bundle or load_metadata(data_dir)
    rec = rec or load_set(set_id, data_dir=data_dir)

    pms = bundle.phase_markers[bundle.phase_markers["set_id"] == set_id]
    piv_idx = pms.pivot_table(index="lift_id", columns="marker_name", values="imu_idx", aggfunc="first")
    piv_sd = pms.pivot_table(index="lift_id", columns="marker_name", values="sd_ms", aggfunc="first")

    if lift_id not in piv_idx.index or pd.isna(piv_idx.loc[lift_id, start_marker]) or pd.isna(piv_idx.loc[lift_id, end_marker]):
        raise ValueError(f"Missing '{start_marker}' or '{end_marker}' marker for {set_id} lift {lift_id}.")

    raw_i0 = int(piv_idx.loc[lift_id, start_marker])
    raw_i1 = int(piv_idx.loc[lift_id, end_marker])
    sd0 = float(piv_sd.loc[lift_id, start_marker]) if pd.notna(piv_sd.loc[lift_id, start_marker]) else None
    sd1 = float(piv_sd.loc[lift_id, end_marker]) if pd.notna(piv_sd.loc[lift_id, end_marker]) else None

    pad0_n, pad0_ms = compute_pad_samples(sd0, rec.fs_hz, pad_mode, buffer_ms)
    pad1_n, pad1_ms = compute_pad_samples(sd1, rec.fs_hz, pad_mode, buffer_ms)
    exp_i0 = max(0, raw_i0 - pad0_n)
    exp_i1 = min(rec.n_samples, raw_i1 + pad1_n)

    rss_out = run_rss_on_slice(rec, exp_i0, exp_i1, epochs=epochs, device=device, on_segment=on_segment)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Save 4 RSS CSVs
    rss_out["joint_rotations"].to_csv(out_path / "joint_rotations.csv", index=False)
    rss_out["segment_modes"].to_csv(out_path / "segment_modes.csv", index=False)
    rss_out["segment_quaternions"].to_csv(out_path / "segment_quaternions.csv", index=False)
    rss_out["segment_axes"].to_csv(out_path / "segment_axes.csv", index=False)

    # 2. Save aligned phase_markers.csv
    pm_sub = pms[(pms["imu_idx"] >= exp_i0) & (pms["imu_idx"] <= exp_i1)].sort_values("imu_idx")
    pd.DataFrame(
        {
            "lift_id": pm_sub["lift_id"].astype(int).values,
            "marker_name": pm_sub["marker_name"].astype(str).values,
            "local_imu_idx": (pm_sub["imu_idx"].values - exp_i0).astype(int),
            "local_time_s": np.round((pm_sub["imu_idx"].values - exp_i0) / rec.fs_hz, 3),
            "global_imu_idx": pm_sub["imu_idx"].astype(int).values,
            "sd_ms": np.round(pm_sub["sd_ms"].values, 1),
            "n_annotators": pm_sub["n_annotators"].astype(int).values,
        }
    ).to_csv(out_path / "phase_markers.csv", index=False)

    # 3. Save raw_imu.csv
    T = exp_i1 - exp_i0
    raw_cols: dict[str, np.ndarray] = {
        "frame": np.arange(T, dtype=np.int64),
        "local_time_s": np.round(np.arange(T, dtype=np.float64) / rec.fs_hz, 4),
        "global_time_s": np.round(rec.time_s[exp_i0:exp_i1], 4),
    }
    for s_i, sc in enumerate(rec.sensor_names):
        for a_i, ax in enumerate(rec.axis_names):
            raw_cols[f"{sc}_A{ax}"] = rec.accel[exp_i0:exp_i1, s_i, a_i]
        for a_i, ax in enumerate(rec.axis_names):
            raw_cols[f"{sc}_G{ax}"] = rec.gyro[exp_i0:exp_i1, s_i, a_i]
    pd.DataFrame(raw_cols).to_csv(out_path / "raw_imu.csv", index=False, float_format="%.4f")

    # 4. Save combined metadata.json
    set_row = bundle.sets[bundle.sets["set_id"] == set_id].iloc[0]
    set_meta = {k: _py_val(v) for k, v in set_row.to_dict().items()}
    pid = str(set_meta["participant_id"])
    p_rows = bundle.participants[bundle.participants["participant_id"] == pid]
    part_meta = {k: _py_val(v) for k, v in p_rows.iloc[0].to_dict().items()} if len(p_rows) else {"participant_id": pid}

    meta_payload = {
        "schema": "wearlab_local_rss_bundle_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "set": set_meta,
        "participant": part_meta,
        "lift_id": int(lift_id),
        "export_window": {
            "set_id": set_id,
            "lift_id": int(lift_id),
            "start_marker": start_marker,
            "end_marker": end_marker,
            "pad_mode": pad_mode,
            "pad_before_ms": pad0_ms,
            "pad_after_ms": pad1_ms,
            "raw_start_idx": raw_i0,
            "raw_end_idx": raw_i1,
            "exported_start_idx": exp_i0,
            "exported_end_idx": exp_i1,
            "rows": T,
            "duration_s": round(T / rec.fs_hz, 3),
        },
        "rss_config": {
            "engine": "wearlab.rss.local",
            "epochs": int(epochs),
            "device": device,
            "ssa_enabled": False,
            "mapping_profile_id": "rss-human-v2",
            "mounting_profile_id": "rss-x-up-v1",
            "fs_hz": float(rec.fs_hz),
        },
        "calibration": rss_out["calibration"],
        "missing_segments": rss_out["missing_segments"],
        "rss_metrics": rss_out["rss_metrics"],
    }
    (out_path / "metadata.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return out_path
