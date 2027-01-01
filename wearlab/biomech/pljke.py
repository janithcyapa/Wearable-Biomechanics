"""Phase-Locked Joint Kinematic Ensemble (PL-JKE) representation & signal utilities.

Implements the locked Clean & Jerk ensemble pipeline:
  Raw RSS joint_rotations.csv
    -> Unwrap (360 deg) on continuous lift
    -> PLLN + PCHIP resampling onto proportional 1000-pt grid:
       M = (140, 35, 310, 245, 270) for [first_pull, second_pull, clean, jerk_split, jerk_recovery]
    -> Companion Log-Stretch tempo vector s_l = log2(T_{l,p} / T_{ref,p})
    -> Phase-anchored & zero-mean shape sign canonicalization
    -> Split-Role (Lead / Trail) remapping via verified split_lead_leg
    -> Phase-aware physical angular velocity (deg/s)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

# ---------------------------------------------------------------------------
# Locked PL-JKE Design Constants
# ---------------------------------------------------------------------------
PHASES = [
    ("first_pull", "first_pull", "second_pull", 140, 80.6, False),
    ("second_pull", "second_pull", "clean", 35, 21.5, False),
    ("clean", "clean", "intermediate_rest", 310, 179.3, True),
    ("jerk_split", "jerk_split", "jerk_recovery", 245, 143.9, False),
    ("jerk_recovery", "jerk_recovery", "overhead_hold", 270, 156.0, True),
]
PHASE_NAMES = [p[0] for p in PHASES]
PHASE_LENGTHS = [p[3] for p in PHASES]
PHASE_BOUNDS = [0, 140, 175, 485, 730, 1000]
T_REF = [p[4] for p in PHASES]
TOTAL_POINTS = sum(PHASE_LENGTHS)  # 1000

JOINTS = [
    "mid_back",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
]
AXES = ["flexion_extension_deg", "abduction_adduction_deg", "axial_rotation_deg"]
CHANNELS_LR = [f"{j}_{ax}" for j in JOINTS for ax in AXES]
CHANNELS_LT = [c.replace("left_", "lead_").replace("right_", "trail_") for c in CHANNELS_LR]
CH_INDEX_LR = {c: i for i, c in enumerate(CHANNELS_LR)}
CH_INDEX_LT = {c: i for i, c in enumerate(CHANNELS_LT)}

CLEAN_23_CHANNELS_LT = [
    c.replace("left_", "lead_").replace("right_", "trail_")
    for j, axl in [
        ("mid_back", AXES),
        ("left_hip", AXES), ("right_hip", AXES),
        ("left_shoulder", AXES), ("right_shoulder", AXES),
        ("left_knee", ["flexion_extension_deg"]), ("right_knee", ["flexion_extension_deg"]),
        ("left_ankle", ["flexion_extension_deg"]), ("right_ankle", ["flexion_extension_deg"]),
        ("left_elbow", ["flexion_extension_deg"]), ("right_elbow", ["flexion_extension_deg"]),
        ("left_wrist", ["flexion_extension_deg"]), ("right_wrist", ["flexion_extension_deg"]),
    ]
    for ax in axl
    for c in [f"{j}_{ax}"]
]

# Swap permutation (left_* <-> right_*) for Right-lead lifters
SWAP_LR_PERM = np.arange(len(CHANNELS_LR), dtype=np.int32)
for _j in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist"):
    for _ax in AXES:
        _li, _ri = CH_INDEX_LR[f"left_{_j}_{_ax}"], CH_INDEX_LR[f"right_{_j}_{_ax}"]
        SWAP_LR_PERM[_li] = _ri
        SWAP_LR_PERM[_ri] = _li

# Physical anchor windows on 0..1000 grid for primary flexion/extension sign
FLEX_ANCHOR_WINDOWS = {
    "mid_back_flexion_extension_deg": (0, 140),
    "left_hip_flexion_extension_deg": (0, 485),
    "right_hip_flexion_extension_deg": (0, 485),
    "left_knee_flexion_extension_deg": (0, 485),
    "right_knee_flexion_extension_deg": (0, 485),
    "left_ankle_flexion_extension_deg": (0, 485),
    "right_ankle_flexion_extension_deg": (0, 485),
    "left_shoulder_flexion_extension_deg": (730, 1000),
    "right_shoulder_flexion_extension_deg": (730, 1000),
    "left_elbow_flexion_extension_deg": (175, 485),
    "right_elbow_flexion_extension_deg": (175, 485),
    "left_wrist_flexion_extension_deg": (175, 485),
    "right_wrist_flexion_extension_deg": (175, 485),
}


def build_lift_raw_pljke(lift_dir: str | Path, lift_id: int) -> dict | None:
    """Build unwrapped PLLN+PCHIP (E_l, s_l, T_raw) for one RSS lift folder."""
    lift_dir = Path(lift_dir)
    rot_path = lift_dir / "joint_rotations.csv"
    mrk_path = lift_dir / "phase_markers.csv"
    if not rot_path.exists() or not mrk_path.exists():
        return None
    header = pd.read_csv(rot_path, nrows=0).columns
    if any(c not in header for c in CHANNELS_LR):
        return None

    data = pd.read_csv(rot_path, usecols=CHANNELS_LR)[CHANNELS_LR].to_numpy(dtype=np.float64)
    if np.isnan(data).any():
        return None
    data = np.unwrap(data, period=360.0, axis=0)
    n_rows = data.shape[0]

    mrk_df = pd.read_csv(mrk_path)
    mrk_df = mrk_df[mrk_df["lift_id"] == lift_id]
    markers = dict(zip(mrk_df["marker_name"], mrk_df["local_imu_idx"].astype(int)))

    blocks = []
    t_raw = np.zeros(len(PHASES), dtype=np.int32)
    s_vec = np.zeros(len(PHASES), dtype=np.float64)

    for idx, (_, m_start, m_end, m_pts, t_ref, include_end) in enumerate(PHASES):
        if m_start not in markers or m_end not in markers:
            return None
        i0 = int(np.clip(markers[m_start], 0, n_rows - 1))
        i1 = int(np.clip(markers[m_end], 0, n_rows - 1))
        dur = i1 - i0
        if dur < 2:
            return None
        seg = data[i0 : i1 + 1, :]
        u_raw = np.linspace(0.0, 1.0, seg.shape[0])
        u_grid = np.linspace(0.0, 1.0, m_pts, endpoint=include_end)
        blocks.append(PchipInterpolator(u_raw, seg, axis=0)(u_grid))
        t_raw[idx] = dur
        s_vec[idx] = np.log2(dur / t_ref)

    return {"E": np.vstack(blocks), "s": s_vec, "T_raw": t_raw}


def canonicalize_signs(stack_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phase-anchored physical sign fix + SVD polarity for secondary 3-DOF axes."""
    n_lifts, _, n_ch = stack_raw.shape
    fixed = stack_raw.copy()
    flips = np.ones((n_lifts, n_ch), dtype=np.int8)

    for ch_name, (w0, w1) in FLEX_ANCHOR_WINDOWS.items():
        c = CH_INDEX_LR[ch_name]
        for i in range(n_lifts):
            seg = fixed[i, w0:w1, c]
            if abs(seg.min()) > abs(seg.max()):
                fixed[i, :, c] = -fixed[i, :, c]
                flips[i, c] = -1

    for c, ch_name in enumerate(CHANNELS_LR):
        if ch_name in FLEX_ANCHOR_WINDOWS:
            continue
        X = fixed[:, 0:485, c]
        Xc = X - X.mean(axis=1, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        ref = Vt[0]
        corrs = np.array([
            np.corrcoef(Xc[i], ref)[0, 1] if np.std(Xc[i]) > 1e-6 else 0.0
            for i in range(n_lifts)
        ])
        if np.mean(corrs < 0) > 0.5:
            corrs = -corrs
        for i in range(n_lifts):
            if corrs[i] < -0.3:
                fixed[i, :, c] = -fixed[i, :, c]
                flips[i, c] = -1

    return fixed, flips


def apply_shape_sign_fix(stack: np.ndarray, channels: list[str] | None = None) -> tuple[np.ndarray, int]:
    """Zero-mean SVD shape-template sign canonicalization (immune to static baseline offsets)."""
    channels = channels or CHANNELS_LT
    fixed = stack.copy()
    n_lifts, _, n_ch = fixed.shape
    total_flipped = 0

    for c, ch in enumerate(channels):
        w0, w1 = (0, 1000) if "shoulder" in ch else (0, 485)
        X = fixed[:, w0:w1, c]
        Xc = X - X.mean(axis=1, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        ref = Vt[0]

        med = np.median(X, axis=0)
        med_c = med - med.mean()
        if np.std(med_c) > 1e-6 and np.corrcoef(ref, med_c)[0, 1] < 0:
            ref = -ref

        for i in range(n_lifts):
            if np.std(Xc[i]) > 1e-6:
                r = float(np.corrcoef(Xc[i], ref)[0, 1])
                if r < -0.25:
                    fixed[i, :, c] = -fixed[i, :, c]
                    total_flipped += 1

    return fixed, total_flipped


def map_to_lead_trail(stack_lr: np.ndarray, split_lead_legs: list[str]) -> np.ndarray:
    """Remap Anatomical (Left/Right) -> Split-Role (Lead/Trail) using split_lead_leg ('L'/'R')."""
    stack_lt = stack_lr.copy()
    for i, leg in enumerate(split_lead_legs):
        if str(leg).upper() == "R":
            stack_lt[i] = stack_lr[i][:, SWAP_LR_PERM]
    return stack_lt


def compute_physical_velocity(
    stack: np.ndarray,
    t_raw_mat: np.ndarray,
    fs_hz: float = 100.0,
    smooth_sigma: float = 2.0,
) -> np.ndarray:
    """Compute true physical angular velocity (deg/s) phase-by-phase using each lift's T_raw."""
    vel = np.zeros_like(stack, dtype=np.float32)
    for i in range(stack.shape[0]):
        for p_idx in range(len(PHASE_NAMES)):
            b0, b1 = PHASE_BOUNDS[p_idx], PHASE_BOUNDS[p_idx + 1]
            m_pts = b1 - b0
            dur_s = max(float(t_raw_mat[i, p_idx]) / fs_hz, 0.02)
            dt = dur_s / max(m_pts - 1, 1)
            v_seg = np.gradient(stack[i, b0:b1, :], dt, axis=0)
            vel[i, b0:b1, :] = gaussian_filter1d(v_seg, sigma=smooth_sigma, axis=0) if smooth_sigma > 0 else v_seg
    return vel


def load_pljke_dataset(pljke_dir: str | Path) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Load the curated CSV+JSON PL-JKE dataset -> (index_df, stack_lt [N, 1000, 39], metadata)."""
    pljke_dir = Path(pljke_dir)
    meta = json.loads((pljke_dir / "metadata.json").read_text(encoding="utf-8"))
    idx_df = pd.read_csv(pljke_dir / "index.csv")
    channels = meta["channels_all_39"]
    stack = np.zeros((len(idx_df), meta["total_points"], len(channels)), dtype=np.float32)
    for i, r in idx_df.iterrows():
        stack[i] = pd.read_csv(pljke_dir / r["file"], usecols=channels)[channels].to_numpy(dtype=np.float32)
    return idx_df, stack, meta
