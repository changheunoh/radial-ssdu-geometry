"""Golden-angle trajectory used by the official fastMRI Breast demo."""

from __future__ import annotations

from math import pi, sqrt

import numpy as np


def official_trajectory(
    n_spokes: int, base_resolution: int, start_spoke: int = 0
) -> np.ndarray:
    """Return a contiguous slice of the official ``get_traj(..., gind=1)``.

    The output has shape ``(spoke, 2 * base_resolution, 2)`` in grid units.
    """
    if n_spokes < 1 or base_resolution < 1 or start_spoke < 0:
        raise ValueError("trajectory dimensions and start_spoke must be valid")
    phi = (1.0 + sqrt(5.0)) / 2.0
    samples = np.arange(2 * base_resolution, dtype=np.float32) - base_resolution
    angles = (
        start_spoke + np.arange(n_spokes, dtype=np.float32)
    ) * (pi / phi)
    trajectory = np.empty((n_spokes, samples.size, 2), dtype=np.float32)
    trajectory[..., 0] = np.cos(angles)[:, None] * samples[None, :]
    trajectory[..., 1] = np.sin(angles)[:, None] * samples[None, :]
    return trajectory / 2.0
