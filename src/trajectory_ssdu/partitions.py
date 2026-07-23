"""Spoke-level SSDU partitions for golden-angle radial acquisitions."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np


GOLDEN_ANGLE_RAD = pi / ((1.0 + sqrt(5.0)) / 2.0)


@dataclass(frozen=True)
class Partition:
    method: str
    theta: np.ndarray
    loss: np.ndarray
    seed: int


def spoke_angles(n_spokes: int, increment: float = GOLDEN_ANGLE_RAD) -> np.ndarray:
    """Return undirected radial angles in acquisition order on [0, pi)."""
    if n_spokes < 2:
        raise ValueError("n_spokes must be at least 2")
    return np.mod(np.arange(n_spokes, dtype=np.float64) * increment, pi)


def _loss_count(n_spokes: int, loss_fraction: float) -> int:
    if not 0.0 < loss_fraction < 1.0:
        raise ValueError("loss_fraction must be between 0 and 1")
    return min(n_spokes - 1, max(1, int(round(n_spokes * loss_fraction))))


def _from_indices(method: str, n_spokes: int, indices: np.ndarray, seed: int) -> Partition:
    loss = np.zeros(n_spokes, dtype=bool)
    loss[np.asarray(indices, dtype=np.int64)] = True
    theta = ~loss
    if not np.all(theta ^ loss) or np.any(theta & loss):
        raise RuntimeError("invalid SSDU partition")
    return Partition(method=method, theta=theta, loss=loss, seed=seed)


def random_split(n_spokes: int, loss_fraction: float, seed: int) -> Partition:
    count = _loss_count(n_spokes, loss_fraction)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(n_spokes, size=count, replace=False))
    return _from_indices("random", n_spokes, indices, seed)


def angular_stratified_split(
    angles: np.ndarray, loss_fraction: float, seed: int
) -> Partition:
    """Choose one loss spoke from each contiguous angular stratum."""
    n_spokes = len(angles)
    count = _loss_count(n_spokes, loss_fraction)
    rng = np.random.default_rng(seed)
    angular_order = np.argsort(np.mod(angles, pi))
    strata = np.array_split(angular_order, count)
    indices = np.sort(np.array([rng.choice(group) for group in strata]))
    return _from_indices("angular_stratified", n_spokes, indices, seed)


def golden_interleaved_split(
    n_spokes: int, loss_fraction: float, seed: int
) -> Partition:
    """Select a fixed acquisition-order interleave with an exact loss count."""
    count = _loss_count(n_spokes, loss_fraction)
    stride = max(1, int(round(1.0 / loss_fraction)))
    offset = seed % n_spokes
    indices = (offset + np.arange(count, dtype=np.int64) * stride) % n_spokes
    if len(np.unique(indices)) != count:
        raise ValueError("interleave repeats indices; choose another loss fraction")
    return _from_indices("golden_interleaved", n_spokes, np.sort(indices), seed)


def temporal_angular_balanced_split(
    angles: np.ndarray, loss_fraction: float, seed: int
) -> Partition:
    """Select one spoke per temporal stratum near a rotating angular target."""
    n_spokes = len(angles)
    count = _loss_count(n_spokes, loss_fraction)
    temporal_strata = np.array_split(np.arange(n_spokes), count)
    phase = (seed * GOLDEN_ANGLE_RAD) % pi
    targets = np.mod(phase + np.arange(count) * GOLDEN_ANGLE_RAD, pi)
    selected = []
    for group, target in zip(temporal_strata, targets):
        delta = np.abs(np.mod(angles[group] - target + pi / 2.0, pi) - pi / 2.0)
        selected.append(group[int(np.argmin(delta))])
    return _from_indices(
        "temporal_angular_balanced", n_spokes, np.array(selected), seed
    )


def circular_max_gap(values: np.ndarray, period: float) -> float:
    ordered = np.sort(np.mod(np.asarray(values), period))
    if ordered.size == 0:
        raise ValueError("at least one value is required")
    gaps = np.diff(np.concatenate([ordered, ordered[:1] + period]))
    return float(gaps.max())


def partition_metrics(
    partition: Partition,
    angles: np.ndarray,
    bins: int = 24,
    frame_size: int | None = None,
) -> dict:
    loss_indices = np.flatnonzero(partition.loss)
    angular_gap = circular_max_gap(angles[partition.loss], pi) / pi
    boundary_indices = np.concatenate([[-1], loss_indices, [len(angles)]])
    max_unselected_run = int((np.diff(boundary_indices) - 1).max())
    histogram, _ = np.histogram(angles[partition.loss], bins=bins, range=(0.0, pi))
    histogram_cv = float(histogram.std() / histogram.mean())
    result = {
        "method": partition.method,
        "seed": partition.seed,
        "loss_count": int(partition.loss.sum()),
        "theta_count": int(partition.theta.sum()),
        "angular_max_gap_fraction": angular_gap,
        "max_unselected_temporal_run": max_unselected_run,
        "angular_histogram_cv": histogram_cv,
    }
    if frame_size is not None:
        if frame_size < 2 or len(angles) % frame_size:
            raise ValueError("frame_size must evenly divide the acquired spokes")
        frame_slices = [
            slice(start, start + frame_size)
            for start in range(0, len(angles), frame_size)
        ]
        frame_loss_counts = [
            int(partition.loss[frame_slice].sum()) for frame_slice in frame_slices
        ]
        frame_angular_gaps = [
            circular_max_gap(
                angles[frame_slice][partition.loss[frame_slice]], pi
            )
            / pi
            if frame_loss_counts[index]
            else None
            for index, frame_slice in enumerate(frame_slices)
        ]
        finite_frame_gaps = [gap for gap in frame_angular_gaps if gap is not None]
        result.update(
            {
                "frame_size": frame_size,
                "frame_loss_counts": frame_loss_counts,
                "empty_loss_frame_count": frame_loss_counts.count(0),
                "frame_loss_count_range": max(frame_loss_counts)
                - min(frame_loss_counts),
                "frame_loss_count_std": float(np.std(frame_loss_counts)),
                "frame_angular_max_gap_fraction_mean": float(
                    np.mean(finite_frame_gaps)
                ),
                "frame_angular_max_gap_fraction_max": float(
                    np.max(finite_frame_gaps)
                ),
            }
        )
    return result


def make_partition(
    method: str, angles: np.ndarray, loss_fraction: float, seed: int
) -> Partition:
    if method == "random":
        return random_split(len(angles), loss_fraction, seed)
    if method == "angular_stratified":
        return angular_stratified_split(angles, loss_fraction, seed)
    if method == "golden_interleaved":
        return golden_interleaved_split(len(angles), loss_fraction, seed)
    if method == "temporal_angular_balanced":
        return temporal_angular_balanced_split(angles, loss_fraction, seed)
    raise ValueError(f"unknown partition method: {method}")


def make_frame_partition(
    method: str,
    global_angles: np.ndarray,
    start_spoke: int,
    spokes_per_frame: int,
    loss_fraction: float,
    seed: int,
) -> Partition:
    """Partition one acquisition window with an exact per-frame loss quota."""
    stop_spoke = start_spoke + spokes_per_frame
    if start_spoke < 0 or stop_spoke > len(global_angles):
        raise IndexError("frame is outside the acquired spoke range")
    return make_partition(
        method,
        np.asarray(global_angles[start_spoke:stop_spoke]),
        loss_fraction,
        seed,
    )
