"""Measured-k-space metrics used for the paper endpoints."""

from __future__ import annotations

import numpy as np
import torch


def normalized_mse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """Squared error normalized by measured target energy."""
    return float(
        torch.sum(torch.abs(prediction - target) ** 2)
        / torch.sum(torch.abs(target) ** 2).clamp_min(1e-8)
    )


def kspace_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    trajectory: torch.Tensor,
    center_fraction: float,
) -> dict[str, float]:
    """Compute full, center-excluded, and four-annulus mean NMSE."""
    radius = torch.linalg.vector_norm(trajectory, dim=0)
    maximum = radius.max()
    outer = radius >= center_fraction * maximum
    edges = torch.linspace(0.0, float(maximum), 5, device=radius.device)
    annular = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (radius >= low) & (radius < high)
        if bool(mask.any()):
            annular.append(normalized_mse(prediction[..., mask], target[..., mask]))
    return {
        "full_normalized_mse": normalized_mse(prediction, target),
        "center_excluded_normalized_mse": normalized_mse(
            prediction[..., outer], target[..., outer]
        ),
        "annulus_mean_normalized_mse": float(np.mean(annular)),
    }
