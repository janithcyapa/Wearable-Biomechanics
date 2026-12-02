"""Orientation-invariant magnitudes, scaling, and NaN handling for multi-IMU arrays."""

from __future__ import annotations

import numpy as np


def interp_nans_matrix(X: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs along axis 0 for each column; all-NaN columns become 0."""
    out = X.copy()
    n = out.shape[0]
    idx = np.arange(n)
    for c in range(out.shape[1]):
        col = out[:, c]
        nans = np.isnan(col)
        if not nans.any():
            continue
        if nans.all():
            out[:, c] = 0.0
        else:
            out[nans, c] = np.interp(idx[nans], idx[~nans], col[~nans])
    return out


def vector_magnitude(arr_3d: np.ndarray) -> np.ndarray:
    """Compute orientation-invariant L2 magnitude ||v||_2 along the last axis.

    Parameters
    ----------
    arr_3d : ndarray of shape (..., 3)
        3-axis accelerometer or gyroscope array.

    Returns
    -------
    ndarray of shape (...)
    """
    return np.linalg.norm(arr_3d, axis=-1)


def demean_channels(X: np.ndarray) -> np.ndarray:
    """Subtract per-channel temporal mean (suppresses static posture / gravity baseline)."""
    return X - np.nanmean(X, axis=0, keepdims=True)


def zscore_channels(X: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize each column to zero mean and unit variance.

    Returns (Xz, mean, std). Zero-variance columns stay 0.
    """
    mu = np.nanmean(X, axis=0, keepdims=True)
    sd = np.nanstd(X, axis=0, keepdims=True)
    sd_safe = np.where(sd < eps, 1.0, sd)
    return (X - mu) / sd_safe, mu.squeeze(0), sd.squeeze(0)
