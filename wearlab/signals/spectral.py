"""Exact PCA, effective rank, subspace principal angles, and Hankel SSA."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, svd

from wearlab.imu.kinematics import zscore_channels


def effective_rank(eigvals: np.ndarray) -> float:
    """Participation ratio r_eff = (sum λ_i)^2 / sum(λ_i^2)."""
    v = np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0)
    denom = float((v ** 2).sum())
    return float((v.sum() ** 2) / denom) if denom > 0 else 0.0


def pca_cov(X: np.ndarray, standardize: bool = True) -> dict:
    """Exact PCA via symmetric eigendecomposition of covariance / correlation matrix."""
    if standardize:
        Xw, _, _ = zscore_channels(X)
    else:
        Xw = X - np.nanmean(X, axis=0, keepdims=True)
    C = (Xw.T @ Xw) / max(len(Xw) - 1, 1)
    eigvals, eigvecs = eigh(C)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 0.0)
    eigvecs = eigvecs[:, idx]
    total = float(eigvals.sum())
    evr = eigvals / total if total > 0 else np.zeros_like(eigvals)
    return {
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "evr": evr,
        "cum_evr": np.cumsum(evr),
        "r_eff": effective_rank(eigvals),
    }


def subspace_similarity(V1: np.ndarray, V2: np.ndarray, k: int = 10) -> float:
    """Mean cosine of principal angles between top-k orthonormal subspaces."""
    s = svd(V1[:, :k].T @ V2[:, :k], compute_uv=False)
    return float(np.clip(s, 0.0, 1.0).mean())


def ssa_decompose(sig: np.ndarray, window: int = 50, k_rec: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hankel / Singular Spectrum Analysis (SSA) on a 1D signal.

    Returns (singular_values, reconstructed_signal, residual).
    """
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig)
    K = n - window + 1
    H = np.column_stack([sig[i : i + window] for i in range(K)])
    U, s, Vt = svd(H, full_matrices=False)
    H_rec = (U[:, :k_rec] * s[:k_rec]) @ Vt[:k_rec, :]
    rec = np.zeros(n)
    counts = np.zeros(n)
    for i in range(window):
        rec[i : i + K] += H_rec[i]
        counts[i : i + K] += 1.0
    rec /= counts
    return s, rec, sig - rec
