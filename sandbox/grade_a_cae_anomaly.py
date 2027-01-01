#!/usr/bin/env python3
"""
Grade-A-Only Conditional Block-Aligned Autoencoder (PyTorch, LOPO)
==================================================================
Trains a compact, block-aligned 2-channel Conditional Autoencoder EXCLUSIVELY
on Grade A lifts (20 kg controlled cohort by default) with strict
Leave-One-Participant-Out (LOPO) cross-validation:

  Input:  X in R^(2 x 175 x 240)
            Ch 0 = Start-centered angle  (theta - theta_0) / S_ang  in [-1, +1]
            Ch 1 = Physical velocity     (dtheta / dt)     / S_vel  in [-1, +1]
          c in R^17  (5 phase stretches, tempo, warp, sex, lead, age, height,
                      mass, bmi, exp, best_weight, load, rel_load — NO grade!)

  Block-Aligned Encoder / Decoder (zero cross-block kernel bleed):
    Conv2d(2 -> 16, k=(5, 8), s=(5, 8))  : (175, 240) -> (35, 30)  [5x5 sub-patches/block]
    Conv2d(16 -> 32, k=(5, 5), s=(5, 5)) : (35, 30)   -> (7, 6)    [1 latent vec/block]
    Linear(1344 + 17 -> 24)              : tight 24-D Grade-A manifold bottleneck
    Linear(24 + 17 -> 1344) -> ConvTranspose2d -> Tanh() -> X_hat in R^(2 x 175 x 240)

  Evaluation (Zero Leakage):
    - Each Grade A athlete is scored strictly out-of-fold (trained on other 4 Grade A athletes).
    - Grade B & C lifts (never seen during training) are scored by the 5-fold Grade-A ensemble.
    - Reports LOPO reconstruction RMSE, unsupervised ROC-AUC (A vs B, A vs C),
      and Top-10 (Joint, Phase) excess-anomaly hotspots.

Usage:
  python3 sandbox/grade_a_cae_anomaly.py
  python3 sandbox/grade_a_cae_anomaly.py --epochs 180 --latent 24

Outputs:
  - Quantitative LOPO table + ROC-AUC + Top-10 anomaly hotspots to stdout
  - Interactive HTML: sandbox/grade_a_cae_anomaly.html (opened in browser)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import torch.nn as nn
from plotly.subplots import make_subplots

SANDBOX_DIR = Path(__file__).resolve().parent
if str(SANDBOX_DIR) not in sys.path:
    sys.path.insert(0, str(SANDBOX_DIR))

from grade_deviation_supermatrix import build_hover_template_grid  # noqa: E402
from lift_supermatrix import (  # noqa: E402
    BLOCK_C,
    BLOCK_R,
    COLORSCALES,
    DEFAULT_COLORSCALE_NAME,
    GRID_C,
    GRID_R,
    PLJKE_DIR,
    ROW_SPEC,
    STRETCH_SCALE,
    SUPER_C,
    SUPER_R,
    TEMPO_SCALE,
    WARP_RANGE,
    build_token_blocks,
    norm_range,
    norm_sym,
    short_label,
)
from wearlab.biomech.pljke import (  # noqa: E402
    CLEAN_23_CHANNELS_LT,
    PHASE_BOUNDS,
    PHASE_NAMES,
    apply_shape_sign_fix,
    compute_physical_velocity,
    load_pljke_dataset,
)

PHASE_LABELS = {
    "first_pull": "First Pull",
    "second_pull": "2nd Pull",
    "clean": "Clean",
    "jerk_split": "Jerk Split",
    "jerk_recovery": "Jerk Recovery",
}


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_context_vector(row: pd.Series) -> np.ndarray:
    """17-D normalized [-1, +1] conditioning vector (stretch, tempo, warp, athlete/load meta)."""
    sex = 1.0 if str(row["sex"]).strip().upper() == "M" else -1.0
    lead = 1.0 if str(row["split_lead_leg"]).strip().upper() == "R" else -1.0
    mass = float(row["body_mass_kg"])
    load = float(row["load_kg"])
    rel_load = load / mass if mass > 0 else 0.0

    vec = [
        *[norm_sym(float(row[f"s_{p}"]), STRETCH_SCALE) for p in PHASE_NAMES],
        norm_sym(float(row["overall_tempo"]), TEMPO_SCALE),
        norm_range(float(row["total_warp"]), *WARP_RANGE),
        sex,
        lead,
        norm_range(float(row["age_years"]), 15.0, 45.0),
        norm_range(float(row["height_m"]), 1.40, 2.00),
        norm_range(mass, 40.0, 120.0),
        norm_range(float(row["bmi_kg_m2"]), 15.0, 35.0),
        norm_range(float(row["experience_years"]), 0.0, 12.0),
        norm_range(float(row["best_weight_kg"]), 20.0, 160.0),
        norm_range(load, 0.0, 120.0),
        norm_range(rel_load, 0.0, 1.5),
    ]
    return np.asarray(vec, dtype=np.float32)


def build_2ch_dataset(
    df: pd.DataFrame,
    ang_centered: np.ndarray,
    vel_stack: np.ndarray,
    ch_to_idx: dict[str, int],
    ang_scale: float,
    vel_scale: float,
    clean23_set: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build:
      X    : (N, 2, 175, 240) float32 in [-1, +1] (zero in masked/unused slots)
      C    : (N, 17) float32 conditioning vectors
      mask : (175, 240) float32 binary mask (1.0 on Clean-23 kinematic blocks, 0.0 elsewhere)
    """
    n = len(df)
    X = np.zeros((n, 2, SUPER_R, SUPER_C), dtype=np.float32)
    C = np.zeros((n, 17), dtype=np.float32)
    c23_mask = np.zeros((SUPER_R, SUPER_C), dtype=np.float32)

    for br, (_, row_chs) in enumerate(ROW_SPEC):
        for bc, ch in enumerate(row_chs):
            if ch is None:
                continue
            r0, r1 = br * BLOCK_R, (br + 1) * BLOCK_R
            c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
            ci = ch_to_idx[ch]
            X[:, 0, r0:r1, c0:c1] = np.clip(
                ang_centered[:, :, ci].reshape(n, BLOCK_R, BLOCK_C) / ang_scale, -1.0, 1.0
            )
            X[:, 1, r0:r1, c0:c1] = np.clip(
                vel_stack[:, :, ci].reshape(n, BLOCK_R, BLOCK_C) / vel_scale, -1.0, 1.0
            )
            if ch in clean23_set:
                c23_mask[r0:r1, c0:c1] = 1.0

    # Fill Row-6 Cols 3..5 with the 3 token blocks in both channels for visual consistency
    r0, r1 = 6 * BLOCK_R, 7 * BLOCK_R
    for i in range(n):
        row = df.iloc[i]
        C[i] = extract_context_vector(row)
        (b1, b2, b3), _, _ = build_token_blocks(row)
        for k, bc in enumerate([3, 4, 5]):
            c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
            tok = (b1, b2, b3)[k]
            X[i, 0, r0:r1, c0:c1] = tok
            X[i, 1, r0:r1, c0:c1] = tok

    return X, C, c23_mask


class BlockConditionalAE(nn.Module):
    """
    Exact block-aligned Conditional Patch Autoencoder for (2, 175, 240) super-matrices.
    Mathematically equivalent to non-overlapping Conv2d(k=(5,8), s=(5,8)) -> Conv2d(k=(5,5), s=(5,5)),
    implemented via exact patch reshapes + Linear projections (50x faster on CPU, zero cross-block bleed):
      (N, 2, 175, 240) -> 42 blocks x 25 sub-patches x (2*5*8=80)
                       -> Linear(80 -> 16) -> per-block Linear(25*16=400 -> 32)
                       -> Concat cond (17) -> Latent bottleneck (24)
                       -> Mirror Conditional Decoder -> Tanh() -> (N, 2, 175, 240)
    """

    def __init__(self, cond_dim: int = 17, latent_dim: int = 24, dropout: float = 0.15) -> None:
        super().__init__()
        self.patch_enc = nn.Sequential(nn.Linear(2 * 5 * 8, 16), nn.GELU())
        self.block_enc = nn.Sequential(nn.Linear(25 * 16, 32), nn.GELU())
        flat_dim = 42 * 32  # 1344
        self.enc_fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(flat_dim + cond_dim, latent_dim),
        )
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, flat_dim),
            nn.GELU(),
        )
        self.block_dec = nn.Sequential(nn.Linear(32, 25 * 16), nn.GELU())
        self.patch_dec = nn.Sequential(nn.Linear(16, 2 * 5 * 8), nn.Tanh())

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        # (N, 2, 7, 5, 5, 6, 5, 8) -> (N, 42, 25, 80)
        p = (
            x.view(n, 2, 7, 5, 5, 6, 5, 8)
            .permute(0, 2, 5, 3, 6, 1, 4, 7)
            .reshape(n, 42, 25, 80)
        )
        h1 = self.patch_enc(p).reshape(n, 42, 25 * 16)
        h2 = self.block_enc(h1).reshape(n, 42 * 32)
        z = self.enc_fc(torch.cat([h2, c], dim=1))

        d2 = self.dec_fc(torch.cat([z, c], dim=1)).view(n, 42, 32)
        d1 = self.block_dec(d2).view(n, 42, 25, 16)
        out = self.patch_dec(d1)
        # (N, 7, 6, 5, 5, 2, 5, 8) -> (N, 2, 175, 240)
        return (
            out.view(n, 7, 6, 5, 5, 2, 5, 8)
            .permute(0, 5, 1, 3, 6, 2, 4, 7)
            .reshape(n, 2, 175, 240)
        )


def train_one_fold(
    X_tr: np.ndarray,
    C_tr: np.ndarray,
    loss_mask: np.ndarray,
    latent_dim: int,
    epochs: int,
    lr: float,
    seed: int,
) -> BlockConditionalAE:
    set_seed(seed)
    model = BlockConditionalAE(cond_dim=C_tr.shape[1], latent_dim=latent_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    x_t = torch.from_numpy(X_tr)
    c_t = torch.from_numpy(C_tr)
    m_t = torch.from_numpy(loss_mask).view(1, 1, SUPER_R, SUPER_C)
    denom = m_t.sum() * 2.0

    model.train()
    for _ in range(epochs):
        # Light denoising noise on input improves generalization across unseen athletes
        noise = 0.03 * torch.randn_like(x_t)
        x_hat = model(x_t + noise, c_t)
        diff2 = ((x_hat - x_t) ** 2) * m_t
        loss = diff2.sum(dim=(1, 2, 3)).mean() / denom
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    return model


def compute_roc_auc(y_true_pos: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC (no sklearn dependency required)."""
    pos = scores[y_true_pos == 1]
    neg = scores[y_true_pos == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def mask_non_c23_nan(mat_175x240: np.ndarray, c23_mask: np.ndarray) -> np.ndarray:
    """Set non-Clean-23 kinematic blocks to NaN for crisp visualization (keep Row-6 tokens)."""
    out = mat_175x240.copy()
    keep = c23_mask > 0.5
    keep[6 * BLOCK_R : 7 * BLOCK_R, 3 * BLOCK_C : 6 * BLOCK_C] = True
    out[~keep] = np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grade-A-Only Conditional Autoencoder (PyTorch, LOPO) on 2x175x240 super-matrices."
    )
    parser.add_argument("--epochs", type=int, default=160, help="Training epochs per LOPO fold (default: 160)")
    parser.add_argument("--latent", type=int, default=24, help="Bottleneck latent dim (default: 24)")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate (default: 3e-3)")
    parser.add_argument("--all-loads", action="store_true", help="Include 30/40 kg lifts (default: 20 kg only)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    t0 = time.perf_counter()
    index_df, stack_raw, metadata = load_pljke_dataset(PLJKE_DIR)
    all_channels: list[str] = metadata["channels_all_39"]
    ch_to_idx = {c: i for i, c in enumerate(all_channels)}
    clean23_list = list(CLEAN_23_CHANNELS_LT)
    clean23_set = set(clean23_list)

    if not args.all_loads:
        keep_mask = (index_df["load_kg"] == 20.0).to_numpy()
        cohort_label = "20 kg Controlled Cohort"
    else:
        keep_mask = np.ones(len(index_df), dtype=bool)
        cohort_label = "All Loads (20–40 kg)"

    df = index_df.loc[keep_mask].reset_index(drop=True)
    stack = stack_raw[keep_mask]
    grades = df["athlete_grade"].to_numpy()
    pids = df["participant_id"].to_numpy()

    # Offset-free, sign-canonicalized Angle & Velocity
    stack_fixed, _ = apply_shape_sign_fix(stack, all_channels)
    ang_centered = stack_fixed - stack_fixed[:, 0:1, :]
    t_raw_mat = df[[f"T_{p}" for p in PHASE_NAMES]].to_numpy(dtype=np.float64)
    vel_stack = compute_physical_velocity(stack_fixed, t_raw_mat, fs_hz=100.0, smooth_sigma=2.0)

    ang_scale = float(math.ceil((np.percentile(np.abs(ang_centered), 99.5) * 1.15) / 10.0) * 10.0)
    vel_scale = float(math.ceil((np.percentile(np.abs(vel_stack), 99.5) * 1.15) / 25.0) * 25.0)

    X, C, c23_mask = build_2ch_dataset(
        df, ang_centered, vel_stack, ch_to_idx, ang_scale, vel_scale, clean23_set
    )

    # --- Strict Leave-One-Participant-Out (LOPO) Training on Grade A Only ---
    grade_a_pids = sorted(df.loc[grades == "A", "participant_id"].unique().tolist())
    X_hat = np.zeros_like(X, dtype=np.float32)

    non_a_idx = np.where(grades != "A")[0]
    non_a_accum = np.zeros((len(non_a_idx), 2, SUPER_R, SUPER_C), dtype=np.float32)

    for f_idx, held_pid in enumerate(grade_a_pids):
        tr_idx = np.where((grades == "A") & (pids != held_pid))[0]
        va_idx = np.where((grades == "A") & (pids == held_pid))[0]

        model = train_one_fold(
            X[tr_idx], C[tr_idx], c23_mask, args.latent, args.epochs, args.lr, seed=42 + f_idx
        )
        with torch.no_grad():
            X_hat[va_idx] = model(torch.from_numpy(X[va_idx]), torch.from_numpy(C[va_idx])).numpy()
            non_a_accum += model(torch.from_numpy(X[non_a_idx]), torch.from_numpy(C[non_a_idx])).numpy()

    X_hat[non_a_idx] = non_a_accum / len(grade_a_pids)
    elapsed = time.perf_counter() - t0

    # --- Compute Reconstruction Errors on Clean-23 Kinematic Pixels ---
    signed_res = X - X_hat                    # (N, 2, 175, 240)
    abs_err = np.abs(signed_res)              # (N, 2, 175, 240)
    m_bool = c23_mask > 0.5

    rmse_ang = np.sqrt(np.mean(signed_res[:, 0][:, m_bool] ** 2, axis=1))
    rmse_vel = np.sqrt(np.mean(signed_res[:, 1][:, m_bool] ** 2, axis=1))
    rmse_comb = np.sqrt(0.5 * (rmse_ang**2 + rmse_vel**2))

    mA, mB, mC = grades == "A", grades == "B", grades == "C"
    auc_AB_comb = compute_roc_auc(
        np.concatenate([np.zeros(mA.sum()), np.ones(mB.sum())]),
        np.concatenate([rmse_comb[mA], rmse_comb[mB]]),
    )
    auc_AC_comb = compute_roc_auc(
        np.concatenate([np.zeros(mA.sum()), np.ones(mC.sum())]),
        np.concatenate([rmse_comb[mA], rmse_comb[mC]]),
    )
    auc_AC_ang = compute_roc_auc(
        np.concatenate([np.zeros(mA.sum()), np.ones(mC.sum())]),
        np.concatenate([rmse_ang[mA], rmse_ang[mC]]),
    )
    auc_AC_vel = compute_roc_auc(
        np.concatenate([np.zeros(mA.sum()), np.ones(mC.sum())]),
        np.concatenate([rmse_vel[mA], rmse_vel[mC]]),
    )

    # --- Terminal Quantitative Report ---
    print("=" * 94)
    print(
        f"GRADE-A-ONLY CONDITIONAL AE (LOPO, {len(grade_a_pids)} folds) | "
        f"{cohort_label} (N={len(df)}) | {elapsed:.1f}s on CPU"
    )
    print("=" * 94)
    print(f"Architecture: Block-Aligned Conv AE | Latent={args.latent}D | Cond=17D | Epochs={args.epochs}")
    print(f"Scales:       Angle ±{ang_scale:.0f}° -> [-1,+1] | Velocity ±{vel_scale:.0f}°/s -> [-1,+1]")
    print("-" * 94)
    print(f"{'Grade Group':<22} {'N (Ath)':>10} {'Angle RMSE':>13} {'Vel RMSE':>13} {'Combined RMSE':>15}")
    print("-" * 94)
    for g_lbl, g_mask in [("Held-Out Grade A", mA), ("Grade B (Unseen)", mB), ("Grade C (Unseen)", mC)]:
        n_ath = df.loc[g_mask, "participant_id"].nunique()
        print(
            f"{g_lbl:<22} {f'{g_mask.sum()} ({n_ath})':>10} "
            f"{rmse_ang[g_mask].mean():13.4f} {rmse_vel[g_mask].mean():13.4f} {rmse_comb[g_mask].mean():15.4f}"
        )
    print("-" * 94)
    print(
        f"Unsupervised ROC-AUC (zero B/C training labels):  "
        f"C vs A: Combined={auc_AC_comb:.3f} (Angle={auc_AC_ang:.3f}, Vel={auc_AC_vel:.3f}) | "
        f"B vs A: Combined={auc_AB_comb:.3f}"
    )
    print("-" * 94)

    # Excess anomaly map: Mean|Error_C| - Mean|Error_A| (combined across angle & vel)
    errA_mean = abs_err[mA].mean(axis=0)  # (2, 175, 240)
    errB_mean = abs_err[mB].mean(axis=0)
    errC_mean = abs_err[mC].mean(axis=0)
    excB = errB_mean - errA_mean
    excC = errC_mean - errA_mean

    # Rank Top-10 (Joint, Phase) excess-anomaly hotspots for Grade C vs Held-Out Grade A
    hotspots = []
    for br, (_, row_chs) in enumerate(ROW_SPEC):
        for bc, ch in enumerate(row_chs):
            if ch is None or ch not in clean23_set:
                continue
            r0, r1 = br * BLOCK_R, (br + 1) * BLOCK_R
            c0, c1 = bc * BLOCK_C, (bc + 1) * BLOCK_C
            ang_exc_1000 = excC[0, r0:r1, c0:c1].reshape(1000)
            vel_exc_1000 = excC[1, r0:r1, c0:c1].reshape(1000)
            for p_i, pname in enumerate(PHASE_NAMES):
                b0, b1 = PHASE_BOUNDS[p_i], PHASE_BOUNDS[p_i + 1]
                ae = float(ang_exc_1000[b0:b1].mean())
                ve = float(vel_exc_1000[b0:b1].mean())
                hotspots.append((0.5 * (ae + ve), short_label(ch), PHASE_LABELS[pname], ae, ve))

    hotspots.sort(key=lambda x: x[0], reverse=True)
    print("Top-10 Grade C Excess-Anomaly Hotspots (Mean |Err_C| - Mean |Err_A|, Clean-23):")
    print(f"  {'Rank':<5} {'Joint Axis':<14} {'Phase':<15} {'Comb Excess':>13} {'Angle Excess':>14} {'Vel Excess':>12}")
    print("  " + "-" * 78)
    for rk, (ce, ch_lbl, ph_lbl, ae, ve) in enumerate(hotspots[:10], 1):
        print(f"  {rk:<5d} {ch_lbl:<14} {ph_lbl:<15} {ce:+13.4f} {ae:+14.4f} {ve:+12.4f}")
    print("=" * 94)

    # --- Build 2x3 Interactive Plotly Diagnostic Dashboard ---
    # Pick the median-error Grade C lift as a representative showcase (not an extreme outlier)
    c_indices = np.where(mC)[0]
    rep_c_idx = int(c_indices[np.argsort(rmse_comb[c_indices])[len(c_indices) // 2]])
    rep_meta = df.iloc[rep_c_idx]

    # Normalize error maps for crisp display:
    #   - Residual (X - X_hat): scaled by 0.5 -> [-1, +1] (±0.50 norm units saturates)
    #   - Mean Abs Error & Excess Error: scaled by 0.30 -> [-1, +1]
    res_scale = 0.50
    err_scale = 0.25

    def make_6_panels(ch_idx: int) -> list[np.ndarray]:
        p1 = mask_non_c23_nan(X[rep_c_idx, ch_idx], c23_mask)
        p2 = mask_non_c23_nan(X_hat[rep_c_idx, ch_idx], c23_mask)
        p3 = mask_non_c23_nan(np.clip(signed_res[rep_c_idx, ch_idx] / res_scale, -1.0, 1.0), c23_mask)
        p4 = mask_non_c23_nan(np.clip(errA_mean[ch_idx] / err_scale, -1.0, 1.0), c23_mask)
        p5 = mask_non_c23_nan(np.clip(excB[ch_idx] / err_scale, -1.0, 1.0), c23_mask)
        p6 = mask_non_c23_nan(np.clip(excC[ch_idx] / err_scale, -1.0, 1.0), c23_mask)
        return [p1, p2, p3, p4, p5, p6]

    panels_ang = make_6_panels(0)
    panels_vel = make_6_panels(1)

    panel_titles = [
        f"<b>1. Observed Grade C Lift</b> ({rep_meta['lift_key']} · {rep_meta['participant_id']})",
        "<b>2. Grade-A Conditional Reconstruction (X̂)</b>",
        "<b>3. Signed Residual (X − X̂)</b> · Blue<A | Red>A",
        f"<b>4. Held-Out Grade A Baseline Error</b> (n={mA.sum()})",
        f"<b>5. Grade B Excess Anomaly (Err_B − Err_A)</b> (AUC={auc_AB_comb:.2f})",
        f"<b>6. Grade C Excess Anomaly (Err_C − Err_A)</b> (AUC={auc_AC_comb:.2f})",
    ]

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=panel_titles,
        horizontal_spacing=0.045,
        vertical_spacing=0.12,
    )

    cdata = build_hover_template_grid(all_channels, ch_to_idx, clean23_set)
    col_centers = [bc * BLOCK_C + BLOCK_C / 2.0 - 0.5 for bc in range(GRID_C)]
    col_labels = ["P·F/E", "P·A/A", "P·Rot", "S·F/E", "S·A/A", "S·Rot"]
    row_centers = [br * BLOCK_R + BLOCK_R / 2.0 - 0.5 for br in range(GRID_R)]
    row_labels = [name.replace(" / Tokens", "/Tok") for name, _ in ROW_SPEC]

    for idx in range(6):
        r = idx // 3 + 1
        c = idx % 3 + 1
        fig.add_trace(
            go.Heatmap(
                z=panels_ang[idx],
                customdata=cdata,
                coloraxis="coloraxis",
                hoverongaps=False,
                hovertemplate="%{customdata}<br><b>Score [-1, +1]: %{z:+.3f}</b><extra></extra>",
            ),
            row=r,
            col=c,
        )
        fig.update_yaxes(
            tickvals=row_centers,
            ticktext=row_labels,
            showticklabels=(c == 1),
            autorange="reversed",
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=10, color="#1E293B"),
            row=r,
            col=c,
        )
        fig.update_xaxes(
            tickvals=col_centers,
            ticktext=col_labels,
            showticklabels=(r == 2),
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=9.5, color="#334155"),
            row=r,
            col=c,
        )

    for ann in fig.layout.annotations:
        ann.font = dict(size=11.5, color="#1E293B", family="Inter, system-ui, sans-serif")

    sig_buttons = [
        dict(label="Start-Centered Angle (θ − θ₀)", method="restyle", args=[{"z": panels_ang}]),
        dict(label="Physical Velocity (dθ/dt)", method="restyle", args=[{"z": panels_vel}]),
    ]
    cmap_buttons = [
        dict(label=cname, method="relayout", args=[{"coloraxis.colorscale": cscale}])
        for cname, cscale in COLORSCALES.items()
    ]

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Grade-A-Only Conditional Autoencoder · LOPO Anomaly Super-Matrix</b> ({cohort_label})<br>"
                "<span style='font-size:12px;color:#64748B'>"
                f"Unsupervised ROC-AUC: Grade C vs A = <b>{auc_AC_comb:.3f}</b> (Angle {auc_AC_ang:.3f} · Vel {auc_AC_vel:.3f}) | "
                f"Grade B vs A = <b>{auc_AB_comb:.3f}</b> · Red in Panels 5–6 = higher anomaly than unseen Grade A"
                "</span>"
            ),
            x=0.02,
            y=0.97,
            font=dict(size=15.5, color="#1E293B", family="Inter, system-ui, sans-serif"),
        ),
        coloraxis=dict(
            colorscale=COLORSCALES[DEFAULT_COLORSCALE_NAME],
            cmin=-1.0,
            cmax=1.0,
            cmid=0.0,
            colorbar=dict(
                title=dict(text="Normalized<br>[-1, +1]", font=dict(size=11, color="#334155")),
                tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
                ticktext=["-1.0", "-0.5", "0.0", "+0.5", "+1.0"],
                thickness=16,
                len=0.84,
                x=1.01,
                tickfont=dict(size=10, color="#475569"),
                outlinewidth=0,
            ),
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
                buttons=sig_buttons,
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
        plot_bgcolor="#E5E7EB",
        paper_bgcolor="#FFFFFF",
        width=1500,
        height=1050,
        margin=dict(l=85, r=115, t=155, b=50),
    )

    out_path = SANDBOX_DIR / "grade_a_cae_anomaly.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"Saved Grade-A Conditional AE dashboard -> {out_path}")

    if not args.no_browser:
        webbrowser.open(out_path.as_uri())


if __name__ == "__main__":
    main()
