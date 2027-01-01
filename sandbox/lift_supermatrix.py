#!/usr/bin/env python3
"""
Single-Lift 175x240 Multimodal Super-Matrix (Kinematics + Stretch/Sync + Meta)
==============================================================================
Packs ALL 39 joint-angle channels (1000 raw PL-JKE points each, zero
downsampling) AND 3 structured multimodal token blocks into ONE unified
175x240 matrix in a single global fixed [-1, +1] normalized space:

  Layout: 7 anatomical rows x 6 sub-block columns (each sub-block = 25x40)
    Rows 0..5 : Hip, Knee, Ankle, Shoulder, Elbow, Wrist
                Cols 0..2 = Primary (Lead) [F/E | A/A | Rot]
                Cols 3..5 = Secondary (Trail) [F/E | A/A | Rot]
    Row  6    : Cols 0..2 = Mid-Back [F/E | A/A | Rot]
                Col  3    = Token Block 1: Time-Aligned Phase Stretch Map s(t)
                            (exact 1000-pt piecewise phase stretch reshaped 25x40)
                Col  4    = Token Block 2: Phase Durations (T_1..T_5) + Tempo/Warp
                            (5 phase duration bands [4x40] + Tempo/Warp [5x20 x2])
                Col  5    = Token Block 3: Athlete & Load Metadata Tokens
                            (5x2 grid of 5x20 tiles: Sex, Lead Leg, Age, Height,
                             Body Mass, BMI, Experience, Best Weight, Load, Rel Load)

  Global Fixed Scale -> [-1, +1]:
    - Joint angles: z = clip(theta / 540.0, -1, +1)  (+12% buffer over 482.31 deg)
    - Stretch s_p:  z = clip(s_p / 3.2, -1, +1)      (+15% buffer over 2.79)
    - Metadata:     fixed physiological/dataset buffered ranges -> [-1, +1]
    - No target leakage: athlete_grade is excluded from token blocks.

Usage:
  python3 sandbox/lift_supermatrix.py
  python3 sandbox/lift_supermatrix.py --lift set_0014_lift_01

Outputs:
  - Quantitative global-scale & token summary to stdout
  - Interactive Plotly HTML: sandbox/lift_supermatrix.html (opened in browser)
"""

from __future__ import annotations

import argparse
import math
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from wearlab.biomech.pljke import (
    CLEAN_23_CHANNELS_LT,
    PHASE_BOUNDS,
    PHASE_NAMES,
    load_pljke_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PLJKE_DIR = REPO_ROOT / "dataset" / "pljke"
SANDBOX_DIR = REPO_ROOT / "sandbox"

BLOCK_R = 25
BLOCK_C = 40
GRID_R = 7
GRID_C = 6
SUPER_R = GRID_R * BLOCK_R  # 175
SUPER_C = GRID_C * BLOCK_C  # 240

# Global fixed buffered scales for token blocks (no per-lift rescaling)
STRETCH_SCALE = 3.2      # all 189 lifts s_p in [-2.79, +1.26] -> +/-3.2 (+15% buffer)
TEMPO_SCALE = 1.5        # overall_tempo in [-1.30, +0.35]     -> +/-1.5 (+15% buffer)
WARP_RANGE = (0.0, 3.6)  # total_warp in [0.35, 3.26]          -> [0, 3.6]
DUR_RANGE = (0.0, 420.0) # T_p in [6, 373] samples (0..4.2 s)  -> [0, 420]

ROW_SPEC: list[tuple[str, list[str | None]]] = [
    (
        "Hip",
        [
            "lead_hip_flexion_extension_deg",
            "lead_hip_abduction_adduction_deg",
            "lead_hip_axial_rotation_deg",
            "trail_hip_flexion_extension_deg",
            "trail_hip_abduction_adduction_deg",
            "trail_hip_axial_rotation_deg",
        ],
    ),
    (
        "Knee",
        [
            "lead_knee_flexion_extension_deg",
            "lead_knee_abduction_adduction_deg",
            "lead_knee_axial_rotation_deg",
            "trail_knee_flexion_extension_deg",
            "trail_knee_abduction_adduction_deg",
            "trail_knee_axial_rotation_deg",
        ],
    ),
    (
        "Ankle",
        [
            "lead_ankle_flexion_extension_deg",
            "lead_ankle_abduction_adduction_deg",
            "lead_ankle_axial_rotation_deg",
            "trail_ankle_flexion_extension_deg",
            "trail_ankle_abduction_adduction_deg",
            "trail_ankle_axial_rotation_deg",
        ],
    ),
    (
        "Shoulder",
        [
            "lead_shoulder_flexion_extension_deg",
            "lead_shoulder_abduction_adduction_deg",
            "lead_shoulder_axial_rotation_deg",
            "trail_shoulder_flexion_extension_deg",
            "trail_shoulder_abduction_adduction_deg",
            "trail_shoulder_axial_rotation_deg",
        ],
    ),
    (
        "Elbow",
        [
            "lead_elbow_flexion_extension_deg",
            "lead_elbow_abduction_adduction_deg",
            "lead_elbow_axial_rotation_deg",
            "trail_elbow_flexion_extension_deg",
            "trail_elbow_abduction_adduction_deg",
            "trail_elbow_axial_rotation_deg",
        ],
    ),
    (
        "Wrist",
        [
            "lead_wrist_flexion_extension_deg",
            "lead_wrist_abduction_adduction_deg",
            "lead_wrist_axial_rotation_deg",
            "trail_wrist_flexion_extension_deg",
            "trail_wrist_abduction_adduction_deg",
            "trail_wrist_axial_rotation_deg",
        ],
    ),
    (
        "Mid-Back / Tokens",
        [
            "mid_back_flexion_extension_deg",
            "mid_back_abduction_adduction_deg",
            "mid_back_axial_rotation_deg",
            None,  # Slot 1 (Col 3): Phase Stretch Map s(t)
            None,  # Slot 2 (Col 4): Phase Durations + Tempo/Warp
            None,  # Slot 3 (Col 5): Athlete & Load Metadata Tokens
        ],
    ),
]

PHASE_LABELS = {
    "first_pull": "First Pull",
    "second_pull": "2nd Pull",
    "clean": "Clean",
    "jerk_split": "Jerk Split",
    "jerk_recovery": "Jerk Recovery",
}

LOWER_CORE_7 = {
    "mid_back_flexion_extension_deg",
    "lead_hip_flexion_extension_deg",
    "trail_hip_flexion_extension_deg",
    "lead_knee_flexion_extension_deg",
    "trail_knee_flexion_extension_deg",
    "lead_ankle_flexion_extension_deg",
    "trail_ankle_flexion_extension_deg",
}

# Crisp zero-centered diverging palettes locked to [-1, +1] (0.0 = pure white or charcoal)
# Tighter inflection stops around 0.50 give clear +/- contrast even for moderate angles (+/-30..180 deg)
COLORSCALES: dict[str, list[list[float | str]]] = {
    "Blue · White · Coral (Default)": [
        [0.00, "#08306B"],  # -1.00 deep navy
        [0.20, "#2171B5"],  # -0.60 ocean blue
        [0.36, "#5AA2D6"],  # -0.28 clear sky blue
        [0.45, "#B8D9F2"],  # -0.10 soft ice blue
        [0.50, "#FFFFFF"],  #  0.00 pure white (ZERO)
        [0.55, "#FCD2B8"],  # +0.10 soft warm peach
        [0.64, "#F27457"],  # +0.28 clear coral
        [0.80, "#C92A3E"],  # +0.60 rich crimson
        [1.00, "#67001F"],  # +1.00 deep burgundy
    ],
    "Teal · White · Rose": [
        [0.00, "#004D4D"],
        [0.20, "#0E8585"],
        [0.36, "#4AB8B2"],
        [0.45, "#B5E4E0"],
        [0.50, "#FFFFFF"],
        [0.55, "#F9C8D4"],
        [0.64, "#E66C8C"],
        [0.80, "#B8255F"],
        [1.00, "#5C0A2E"],
    ],
    "Purple · White · Green": [
        [0.00, "#3F007D"],
        [0.20, "#6A51A3"],
        [0.36, "#9E8FD1"],
        [0.45, "#D6CEF0"],
        [0.50, "#FFFFFF"],
        [0.55, "#C7E9C0"],
        [0.64, "#5BB86B"],
        [0.80, "#238B45"],
        [1.00, "#00441B"],
    ],
    "Ice · Dark · Fire (Dark Zero)": [
        [0.00, "#8CE8FF"],
        [0.20, "#2FA4E7"],
        [0.38, "#1B4F72"],
        [0.50, "#14181F"],  # 0.00 deep charcoal (ZERO)
        [0.62, "#7D2E1C"],
        [0.80, "#E86A24"],
        [1.00, "#FFE066"],
    ],
}
DEFAULT_COLORSCALE_NAME = "Blue · White · Coral (Default)"


def norm_range(val: float, lo: float, hi: float) -> float:
    """Linearly map [lo, hi] -> [-1, +1] with clipping (NaN-safe -> 0.0)."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return 0.0
    z = 2.0 * (float(val) - lo) / (hi - lo) - 1.0
    return float(np.clip(z, -1.0, 1.0))


def norm_sym(val: float, scale: float) -> float:
    """Symmetrically map [-scale, +scale] -> [-1, +1] with clipping."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return 0.0
    return float(np.clip(float(val) / scale, -1.0, 1.0))


def short_label(ch: str) -> str:
    s = ch.removesuffix("_deg")
    return (
        s.replace("flexion_extension", "F/E")
        .replace("abduction_adduction", "A/A")
        .replace("axial_rotation", "Rot")
        .replace("mid_back", "Back")
        .replace("lead_shoulder", "L.Shld")
        .replace("trail_shoulder", "T.Shld")
        .replace("lead_hip", "L.Hip")
        .replace("trail_hip", "T.Hip")
        .replace("lead_knee", "L.Knee")
        .replace("trail_knee", "T.Knee")
        .replace("lead_ankle", "L.Ank")
        .replace("trail_ankle", "T.Ank")
        .replace("lead_elbow", "L.Elb")
        .replace("trail_elbow", "T.Elb")
        .replace("lead_wrist", "L.Wrst")
        .replace("trail_wrist", "T.Wrst")
        .replace("_", " ")
    )


def phase_for_idx(idx_1000: int) -> str:
    for i, name in enumerate(PHASE_NAMES):
        if PHASE_BOUNDS[i] <= idx_1000 < PHASE_BOUNDS[i + 1]:
            return PHASE_LABELS[name]
    return PHASE_LABELS[PHASE_NAMES[-1]]


def build_token_blocks(
    meta: pd.Series,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    list[tuple[str, str, float]],
]:
    """
    Build the 3 (25, 40) token sub-blocks in [-1, +1] and their hover metadata:
      1. stretch_block : Time-aligned 1000-pt phase stretch profile s(t)
      2. sync_block    : 5 phase durations (4x40 bands) + overall_tempo & total_warp (5x20 each)
      3. meta_block    : 5x2 grid of 5x20 athlete & load context tokens
    Returns ((b1, b2, b3), (c1, c2, c3), token_summary_rows).
    """
    summary: list[tuple[str, str, float]] = []

    # --- Token Block 1 (Col 3): Time-Aligned Phase Stretch Map s(t) ---
    s_vec = np.zeros(1000, dtype=np.float32)
    c1 = np.empty((BLOCK_R, BLOCK_C), dtype=object)
    for i, pname in enumerate(PHASE_NAMES):
        b0, b1_idx = PHASE_BOUNDS[i], PHASE_BOUNDS[i + 1]
        raw_s = float(meta[f"s_{pname}"])
        z_s = norm_sym(raw_s, STRETCH_SCALE)
        s_vec[b0:b1_idx] = z_s
        summary.append((f"Stretch · {PHASE_LABELS[pname]}", f"{raw_s:+.4f} (log)", z_s))

    b1 = s_vec.reshape(BLOCK_R, BLOCK_C)
    for lr in range(BLOCK_R):
        for lc in range(BLOCK_C):
            idx = lr * BLOCK_C + lc
            pname = next(
                (
                    PHASE_NAMES[i]
                    for i in range(len(PHASE_NAMES))
                    if PHASE_BOUNDS[i] <= idx < PHASE_BOUNDS[i + 1]
                ),
                PHASE_NAMES[-1],
            )
            raw_s = float(meta[f"s_{pname}"])
            c1[lr, lc] = (
                f"<b>Token · Stretch s(t)</b> [{PHASE_LABELS[pname]}]<br>"
                f"Raw s_p: {raw_s:+.4f} (scale ±{STRETCH_SCALE})<br>"
                f"Progress: {idx / 10.0:.1f}%"
            )

    # --- Token Block 2 (Col 4): Phase Durations + Overall Tempo & Total Warp ---
    b2 = np.zeros((BLOCK_R, BLOCK_C), dtype=np.float32)
    c2 = np.empty((BLOCK_R, BLOCK_C), dtype=object)
    for i, pname in enumerate(PHASE_NAMES):
        r0, r1 = i * 4, (i + 1) * 4
        raw_t = float(meta[f"T_{pname}"])
        z_t = norm_range(raw_t, *DUR_RANGE)
        b2[r0:r1, :] = z_t
        c2[r0:r1, :] = (
            f"<b>Token · Duration T({PHASE_LABELS[pname]})</b><br>"
            f"Raw: {raw_t:.0f} samples ({raw_t / 100.0:.2f} s)<br>"
            f"Range: [{DUR_RANGE[0]:.0f}, {DUR_RANGE[1]:.0f}] samples"
        )
        summary.append((f"Duration · {PHASE_LABELS[pname]}", f"{raw_t:.0f} smp ({raw_t/100:.2f}s)", z_t))

    raw_tempo = float(meta["overall_tempo"])
    z_tempo = norm_sym(raw_tempo, TEMPO_SCALE)
    b2[20:25, 0:20] = z_tempo
    c2[20:25, 0:20] = (
        f"<b>Token · Overall Tempo</b><br>"
        f"Raw: {raw_tempo:+.4f} (scale ±{TEMPO_SCALE})"
    )
    summary.append(("Sync · Overall Tempo", f"{raw_tempo:+.4f}", z_tempo))

    raw_warp = float(meta["total_warp"])
    z_warp = norm_range(raw_warp, *WARP_RANGE)
    b2[20:25, 20:40] = z_warp
    c2[20:25, 20:40] = (
        f"<b>Token · Total Warp</b><br>"
        f"Raw: {raw_warp:.4f} (range {WARP_RANGE})"
    )
    summary.append(("Sync · Total Warp", f"{raw_warp:.4f}", z_warp))

    # --- Token Block 3 (Col 5): Athlete & Load Metadata (5x2 grid of 5x20 tiles) ---
    b3 = np.zeros((BLOCK_R, BLOCK_C), dtype=np.float32)
    c3 = np.empty((BLOCK_R, BLOCK_C), dtype=object)

    sex_str = str(meta["sex"]).strip().upper()
    z_sex = 1.0 if sex_str == "M" else -1.0
    lead_str = str(meta["split_lead_leg"]).strip().upper()
    z_lead = 1.0 if lead_str == "R" else -1.0

    age = float(meta["age_years"])
    height = float(meta["height_m"])
    mass = float(meta["body_mass_kg"])
    bmi = float(meta["bmi_kg_m2"])
    exp = float(meta["experience_years"])
    best_w = float(meta["best_weight_kg"])
    load = float(meta["load_kg"])
    rel_load = load / mass if mass > 0 else 0.0

    meta_tiles: list[tuple[int, int, str, str, float]] = [
        (0, 0, "Sex", f"{sex_str} (M=+1, F=-1)", z_sex),
        (0, 1, "Split Lead Leg", f"{lead_str} (R=+1, L=-1)", z_lead),
        (1, 0, "Age", f"{age:.1f} yr [15–45]", norm_range(age, 15.0, 45.0)),
        (1, 1, "Height", f"{height:.2f} m [1.40–2.00]", norm_range(height, 1.40, 2.00)),
        (2, 0, "Body Mass", f"{mass:.1f} kg [40–120]", norm_range(mass, 40.0, 120.0)),
        (2, 1, "BMI", f"{bmi:.2f} kg/m² [15–35]", norm_range(bmi, 15.0, 35.0)),
        (3, 0, "Experience", f"{exp:.1f} yr [0–12]", norm_range(exp, 0.0, 12.0)),
        (3, 1, "Best C&J", f"{best_w:.1f} kg [20–160]", norm_range(best_w, 20.0, 160.0)),
        (4, 0, "Bar Load", f"{load:.1f} kg [0–120]", norm_range(load, 0.0, 120.0)),
        (4, 1, "Rel Load (Load/BW)", f"{rel_load:.3f}×BW [0–1.5]", norm_range(rel_load, 0.0, 1.5)),
    ]

    for tr, tc, label, raw_txt, z_val in meta_tiles:
        r0, r1 = tr * 5, (tr + 1) * 5
        c0, c1 = tc * 20, (tc + 1) * 20
        b3[r0:r1, c0:c1] = z_val
        c3[r0:r1, c0:c1] = f"<b>Meta · {label}</b><br>Raw: {raw_txt}"
        summary.append((f"Meta · {label}", raw_txt, z_val))

    return (b1, b2, b3), (c1, c2, c3), summary


def build_supermatrix(
    lift_arr: np.ndarray,
    ch_to_idx: dict[str, int],
    scale_deg: float,
    active_set: set[str],
    token_blocks: tuple[np.ndarray, np.ndarray, np.ndarray],
    include_tokens: bool = True,
) -> np.ndarray:
    """
    Tile (1000, 39) raw angles + 3 (25, 40) token blocks into (175, 240) [-1, +1].
    Inactive channels (or masked tokens) are set to np.nan.
    """
    mat = np.full((SUPER_R, SUPER_C), np.nan, dtype=np.float32)
    for br, (_, row_chs) in enumerate(ROW_SPEC):
        for bc, ch in enumerate(row_chs):
            if ch is None or ch not in active_set:
                continue
            r0, r1 = br * BLOCK_R, (br + 1) * BLOCK_R
            c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
            block_deg = lift_arr[:, ch_to_idx[ch]].reshape(BLOCK_R, BLOCK_C)
            mat[r0:r1, c0:c1] = np.clip(block_deg / scale_deg, -1.0, 1.0)

    if include_tokens:
        r0, r1 = 6 * BLOCK_R, 7 * BLOCK_R
        for idx_tok, bc in enumerate([3, 4, 5]):
            c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
            mat[r0:r1, c0:c1] = token_blocks[idx_tok]

    return mat


def build_customdata(
    lift_arr: np.ndarray,
    ch_to_idx: dict[str, int],
    clean23_set: set[str],
    token_cdata: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Build (175, 240) hover metadata strings for all 39 channels + 3 token blocks."""
    local_time = np.empty((BLOCK_R, BLOCK_C), dtype=object)
    for lr in range(BLOCK_R):
        for lc in range(BLOCK_C):
            idx = lr * BLOCK_C + lc
            local_time[lr, lc] = f"{idx / 10.0:.1f}% ({phase_for_idx(idx)})"

    cdata = np.full((SUPER_R, SUPER_C), "", dtype=object)
    for br, (joint_name, row_chs) in enumerate(ROW_SPEC):
        for bc, ch in enumerate(row_chs):
            if ch is None:
                continue
            r0, r1 = br * BLOCK_R, (br + 1) * BLOCK_R
            c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
            side = (
                "Central"
                if br == 6
                else ("Primary (Lead)" if bc < 3 else "Secondary (Trail)")
            )
            tag = "Clean-23" if ch in clean23_set else "Minor-16"
            lbl = short_label(ch)
            block_deg = lift_arr[:, ch_to_idx[ch]].reshape(BLOCK_R, BLOCK_C)
            for lr in range(BLOCK_R):
                for lc in range(BLOCK_C):
                    cdata[r0 + lr, c0 + lc] = (
                        f"<b>{lbl}</b> · {side} [{tag}]<br>"
                        f"Raw: {block_deg[lr, lc]:+.2f}°<br>"
                        f"Progress: {local_time[lr, lc]}"
                    )

    r0, r1 = 6 * BLOCK_R, 7 * BLOCK_R
    for idx_tok, bc in enumerate([3, 4, 5]):
        c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
        cdata[r0:r1, c0:c1] = token_cdata[idx_tok]

    return cdata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a 175x240 multimodal super-matrix (39 chs + 3 token blocks)."
    )
    parser.add_argument(
        "--lift",
        type=str,
        default="set_0014_lift_01",
        help="Lift key from dataset/pljke/index.csv (default: set_0014_lift_01)",
    )
    parser.add_argument(
        "--scale-deg",
        type=float,
        default=None,
        help=(
            "Override global fixed symmetric scale S (deg) for [-1, +1] "
            "normalization. Default: auto-buffered from all 189 lifts "
            "(10%% buffer rounded up to nearest 30 deg -> 540.0 deg)."
        ),
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the generated HTML in a browser.",
    )
    args = parser.parse_args()

    index_df, stack, metadata = load_pljke_dataset(PLJKE_DIR)
    all_channels: list[str] = metadata["channels_all_39"]
    ch_to_idx = {c: i for i, c in enumerate(all_channels)}
    clean23_set = set(CLEAN_23_CHANNELS_LT)
    all39_set = set(all_channels)
    flex13_set = {c for c in all_channels if "flexion_extension" in c}

    lift_keys = index_df["lift_key"].tolist()
    if args.lift not in lift_keys:
        raise SystemExit(
            f"Lift '{args.lift}' not found. Example valid keys: {lift_keys[:5]}"
        )

    # --- Global Fixed Scale across ALL 189 lifts x 1000 pts x 39 channels ---
    g_min = float(np.nanmin(stack))
    g_max = float(np.nanmax(stack))
    g_abs = float(np.nanmax(np.abs(stack)))
    auto_scale = float(math.ceil((g_abs * 1.10) / 30.0) * 30.0)
    scale_deg = float(args.scale_deg) if args.scale_deg is not None else auto_scale
    buffer_pct = (scale_deg / g_abs - 1.0) * 100.0

    lift_pos = lift_keys.index(args.lift)
    meta = index_df.iloc[lift_pos]
    lift_arr = stack[lift_pos]  # (1000, 39)

    token_blocks, token_cdata, token_summary = build_token_blocks(meta)
    cdata = build_customdata(lift_arr, ch_to_idx, clean23_set, token_cdata)

    mat_all39_tok = build_supermatrix(lift_arr, ch_to_idx, scale_deg, all39_set, token_blocks, True)
    mat_clean23_tok = build_supermatrix(lift_arr, ch_to_idx, scale_deg, clean23_set, token_blocks, True)
    mat_flex13_tok = build_supermatrix(lift_arr, ch_to_idx, scale_deg, flex13_set, token_blocks, True)
    mat_lower7_tok = build_supermatrix(lift_arr, ch_to_idx, scale_deg, LOWER_CORE_7, token_blocks, True)
    mat_kin_only = build_supermatrix(lift_arr, ch_to_idx, scale_deg, all39_set, token_blocks, False)

    # --- Terminal Quantitative Summary ---
    print("=" * 96)
    print(
        f"MULTIMODAL 175x240 SUPER-MATRIX | {meta['lift_key']} | "
        f"{meta['participant_id']} ({meta['name']}) | Grade {meta['athlete_grade']} | "
        f"{meta['load_kg']:.0f} kg | Lead={meta['split_lead_leg']}"
    )
    print("=" * 96)
    print(
        f"Geometry:         {GRID_R}x{GRID_C} blocks of {BLOCK_R}x{BLOCK_C} -> {SUPER_R}x{SUPER_C} "
        f"(39 joint chs + 3 token blocks = 42,000/42,000 px)"
    )
    print(
        f"Kinematics Scale: ±{scale_deg:.1f}° (+{buffer_pct:.1f}% buffer over all-189 absmax {g_abs:.2f}°) -> [-1, +1]"
    )
    print("-" * 96)
    print(f"{'Token Slot / Field':<34} {'Raw Value':<32} {'Norm [-1, +1]':>14}")
    print("-" * 96)
    for field, raw_txt, z_val in token_summary:
        print(f"{field:<34} {raw_txt:<32} {z_val:+14.3f}")
    print("=" * 96)

    # --- Build Pure, Unobstructed Massive Plotly Heatmap (No Lines / No In-Plot Text) ---
    fig = go.Figure(
        data=go.Heatmap(
            z=mat_all39_tok,
            customdata=cdata,
            colorscale=COLORSCALES[DEFAULT_COLORSCALE_NAME],
            zmin=-1.0,
            zmax=1.0,
            zmid=0.0,
            hoverongaps=False,
            colorbar=dict(
                title=dict(
                    text=f"Normalized<br>[-1, +1]<br>(θ / {scale_deg:.0f}°)",
                    font=dict(size=12, color="#334155"),
                ),
                tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
                ticktext=[
                    f"-1.0 (-{scale_deg:.0f}°)",
                    f"-0.5 (-{scale_deg / 2:.0f}°)",
                    "0.0 (0°)",
                    f"+0.5 (+{scale_deg / 2:.0f}°)",
                    f"+1.0 (+{scale_deg:.0f}°)",
                ],
                thickness=16,
                len=0.88,
                tickfont=dict(size=10, color="#475569"),
                outlinewidth=0,
            ),
            hovertemplate=(
                "%{customdata}<br>"
                "<b>Norm [-1, +1]: %{z:+.3f}</b><extra></extra>"
            ),
        )
    )

    mask_buttons = [
        dict(
            label="All 39 + Tokens",
            method="restyle",
            args=[{"z": [mat_all39_tok]}],
        ),
        dict(
            label="Clean 23 + Tokens",
            method="restyle",
            args=[{"z": [mat_clean23_tok]}],
        ),
        dict(
            label="Flex/Ext 13 + Tokens",
            method="restyle",
            args=[{"z": [mat_flex13_tok]}],
        ),
        dict(
            label="Lower + Core 7 + Tokens",
            method="restyle",
            args=[{"z": [mat_lower7_tok]}],
        ),
        dict(
            label="Kinematics Only",
            method="restyle",
            args=[{"z": [mat_kin_only]}],
        ),
    ]

    cmap_buttons = [
        dict(
            label=cname,
            method="restyle",
            args=[{"colorscale": [cscale]}],
        )
        for cname, cscale in COLORSCALES.items()
    ]

    col_centers = [bc * BLOCK_C + BLOCK_C / 2.0 - 0.5 for bc in range(GRID_C)]
    col_labels = [
        "Primary F/E",
        "Primary A/A",
        "Primary Rot",
        "Secondary F/E<br>(R7: Stretch s(t))",
        "Secondary A/A<br>(R7: Dur & Tempo)",
        "Secondary Rot<br>(R7: Meta Tokens)",
    ]
    row_centers = [br * BLOCK_R + BLOCK_R / 2.0 - 0.5 for br in range(GRID_R)]
    row_labels = [name for name, _ in ROW_SPEC]

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Multimodal 175×240 Raw Super-Matrix (39 Joint Chs + 3 Token Blocks)</b> — "
                f"{meta['lift_key']} · {meta['participant_id']} ({meta['name']}) · "
                f"Grade {meta['athlete_grade']} · {meta['load_kg']:.0f} kg<br>"
                "<span style='font-size:12px;color:#64748B'>"
                f"Global fixed [-1, +1] scale (angles ±{scale_deg:.0f}°, stretch ±{STRETCH_SCALE}) · "
                "Zero-centered diverging scale (Negative = Cool · Zero = White · Positive = Warm)"
                "</span>"
            ),
            x=0.02,
            y=0.97,
            font=dict(size=15.5, color="#1E293B", family="Inter, system-ui, sans-serif"),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.02,
                y=1.08,
                xanchor="left",
                yanchor="top",
                bgcolor="#F8FAFC",
                bordercolor="#CBD5E1",
                borderwidth=1,
                font=dict(size=11, color="#334155"),
                buttons=mask_buttons,
            ),
            dict(
                type="dropdown",
                direction="down",
                x=0.99,
                y=1.08,
                xanchor="right",
                yanchor="top",
                bgcolor="#F8FAFC",
                bordercolor="#CBD5E1",
                borderwidth=1,
                font=dict(size=11, color="#334155"),
                buttons=cmap_buttons,
            ),
        ],
        xaxis=dict(
            tickvals=col_centers,
            ticktext=col_labels,
            side="bottom",
            showgrid=False,
            zeroline=False,
            scaleanchor="y",
            scaleratio=1,
            constrain="domain",
            tickfont=dict(size=10.5, color="#334155", family="Inter, system-ui, sans-serif"),
        ),
        yaxis=dict(
            tickvals=row_centers,
            ticktext=row_labels,
            autorange="reversed",
            showgrid=False,
            zeroline=False,
            constrain="domain",
            tickfont=dict(size=11.5, color="#1E293B", family="Inter, system-ui, sans-serif"),
        ),
        plot_bgcolor="#E5E7EB",
        paper_bgcolor="#FFFFFF",
        width=1260,
        height=950,
        margin=dict(l=125, r=125, t=145, b=65),
    )

    out_path = SANDBOX_DIR / "lift_supermatrix.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"Saved multimodal 175x240 super-matrix -> {out_path}")

    if not args.no_browser:
        webbrowser.open(out_path.as_uri())


if __name__ == "__main__":
    main()
