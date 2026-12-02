"""Biomechanics submodule: lift segmentation, phase slicing, and time normalization."""

from wearlab.biomech.lifts import (
    CANONICAL_PHASES,
    extract_lifts,
    extract_phase_segments,
    resample_segment,
)

__all__ = [
    "CANONICAL_PHASES",
    "extract_lifts",
    "extract_phase_segments",
    "resample_segment",
]
