"""Minimal code for trajectory-aware SSDU in golden-angle radial breast MRI."""

from .partitions import (
    GOLDEN_ANGLE_RAD,
    Partition,
    make_frame_partition,
    make_partition,
    spoke_angles,
)
from .trajectory import official_trajectory

__all__ = [
    "GOLDEN_ANGLE_RAD",
    "Partition",
    "make_frame_partition",
    "make_partition",
    "official_trajectory",
    "spoke_angles",
]

__version__ = "0.1.0"
