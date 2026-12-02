"""General-purpose wearable IMU preprocessing & kinematics helpers."""

from wearlab.imu.kinematics import (
    interp_nans_matrix,
    vector_magnitude,
    demean_channels,
    zscore_channels,
)

__all__ = [
    "interp_nans_matrix",
    "vector_magnitude",
    "demean_channels",
    "zscore_channels",
]
