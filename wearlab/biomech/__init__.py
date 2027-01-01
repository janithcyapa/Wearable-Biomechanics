"""Biomechanics submodule: lift segmentation, phase slicing, time normalization, and PL-JKE."""

from wearlab.biomech.lifts import (
    CANONICAL_PHASES,
    extract_lifts,
    extract_phase_segments,
    resample_segment,
)
from wearlab.biomech.pljke import (
    CHANNELS_LR,
    CHANNELS_LT,
    CLEAN_23_CHANNELS_LT,
    PHASE_BOUNDS,
    PHASE_LENGTHS,
    PHASE_NAMES,
    PHASES,
    T_REF,
    TOTAL_POINTS,
    apply_shape_sign_fix,
    build_lift_raw_pljke,
    canonicalize_signs,
    compute_physical_velocity,
    load_pljke_dataset,
    map_to_lead_trail,
)

__all__ = [
    "CANONICAL_PHASES",
    "extract_lifts",
    "extract_phase_segments",
    "resample_segment",
    "PHASES",
    "PHASE_NAMES",
    "PHASE_LENGTHS",
    "PHASE_BOUNDS",
    "T_REF",
    "TOTAL_POINTS",
    "CHANNELS_LR",
    "CHANNELS_LT",
    "CLEAN_23_CHANNELS_LT",
    "build_lift_raw_pljke",
    "canonicalize_signs",
    "apply_shape_sign_fix",
    "map_to_lead_trail",
    "compute_physical_velocity",
    "load_pljke_dataset",
]
