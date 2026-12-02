"""Spectral, PCA, SVD, subspace angle, and Hankel/SSA utilities."""

from wearlab.signals.spectral import (
    effective_rank,
    pca_cov,
    ssa_decompose,
    subspace_similarity,
)

__all__ = [
    "effective_rank",
    "pca_cov",
    "ssa_decompose",
    "subspace_similarity",
]
