"""Small, reusable subject-level statistical helpers."""

from __future__ import annotations

import numpy as np


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-adjust a single explicitly defined family of p-values."""
    count = len(p_values)
    if count == 0:
        return []
    values = np.asarray(p_values, dtype=float)
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(values)
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def bootstrap_mean_ci(
    values: np.ndarray, samples: int, rng: np.random.Generator
) -> list[float]:
    """Percentile 95% CI from subject-level bootstrap resampling."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a nonempty one-dimensional array")
    if samples < 1:
        raise ValueError("samples must be positive")
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def acceleration_interaction(
    difference_24: np.ndarray,
    difference_36: np.ndarray,
    difference_72: np.ndarray,
) -> np.ndarray:
    """Return ``d72 - mean(d24, d36)`` for paired subjects."""
    d24 = np.asarray(difference_24, dtype=float)
    d36 = np.asarray(difference_36, dtype=float)
    d72 = np.asarray(difference_72, dtype=float)
    if d24.shape != d36.shape or d24.shape != d72.shape:
        raise ValueError("paired contrast arrays must have identical shapes")
    return d72 - 0.5 * (d24 + d36)
