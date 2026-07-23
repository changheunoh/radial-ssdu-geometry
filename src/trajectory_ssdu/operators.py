"""Differentiable radial SENSE operators for the learned SSDU experiment.

Trajectory generation remains defined by ``nufft_checks.official_trajectory``
from the official fastMRI Breast demo. This module only converts those grid
coordinates to the radians/voxel convention required by TorchKbNufft.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def trajectory_to_radians(
    trajectory: np.ndarray | torch.Tensor,
    base_resolution: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Convert ``(..., 2)`` SigPy grid coordinates to ``(2, samples)`` radians."""
    if base_resolution < 1:
        raise ValueError("base_resolution must be positive")
    value = torch.as_tensor(trajectory, dtype=torch.float32, device=device)
    if value.ndim < 2 or value.shape[-1] != 2:
        raise ValueError("trajectory must end in a two-coordinate axis")
    value = value * (2.0 * torch.pi / float(base_resolution))
    return value.reshape(-1, 2).transpose(0, 1).contiguous()


def flatten_kspace(kspace: torch.Tensor) -> torch.Tensor:
    """Convert ``(batch, coil, spoke, readout)`` to TorchKbNufft layout."""
    if kspace.ndim != 4:
        raise ValueError("kspace must have batch, coil, spoke, and readout axes")
    return kspace.flatten(start_dim=2)


def unflatten_kspace(kspace: torch.Tensor, spokes: int, readout: int) -> torch.Tensor:
    if kspace.ndim != 3 or kspace.shape[-1] != spokes * readout:
        raise ValueError("flattened kspace shape does not match spokes/readout")
    return kspace.reshape(kspace.shape[0], kspace.shape[1], spokes, readout)


class RadialSenseOperator(nn.Module):
    """Matched differentiable forward/adjoint SENSE-NUFFT pair."""

    def __init__(self, base_resolution: int) -> None:
        super().__init__()
        import torchkbnufft as tkbn

        self.base_resolution = int(base_resolution)
        image_size = (self.base_resolution, self.base_resolution)
        self.forward_nufft = tkbn.KbNufft(im_size=image_size)
        self.adjoint_nufft = tkbn.KbNufftAdjoint(im_size=image_size)

    def forward(
        self,
        image: torch.Tensor,
        trajectory: torch.Tensor,
        sensitivity_maps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_nufft(
            image, trajectory, smaps=sensitivity_maps, norm="ortho"
        )

    def adjoint(
        self,
        kspace: torch.Tensor,
        trajectory: torch.Tensor,
        sensitivity_maps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.adjoint_nufft(
            kspace, trajectory, smaps=sensitivity_maps, norm="ortho"
        )


def radial_density(trajectory: torch.Tensor) -> torch.Tensor:
    """Simple normalized radial ramp with shape ``(..., samples)``."""
    radius = torch.linalg.vector_norm(trajectory, dim=-2)
    maximum = radius.amax(dim=-1, keepdim=True).clamp_min(1e-8)
    return radius / maximum


def broadcast_sample_weights(weights: torch.Tensor, kspace: torch.Tensor) -> torch.Tensor:
    """Broadcast ``(samples,)`` or ``(batch, samples)`` weights over coils."""
    if weights.ndim == 1:
        weights = weights[None, None]
    elif weights.ndim == 2:
        weights = weights[:, None]
    else:
        raise ValueError("sample weights must be unbatched or batch-indexed")
    if weights.shape[-1] != kspace.shape[-1]:
        raise ValueError("sample weights and kspace lengths differ")
    return weights


@torch.no_grad()
def estimate_low_frequency_smaps(
    operator: RadialSenseOperator,
    kspace: torch.Tensor,
    trajectory: torch.Tensor,
    calibration_fraction: float = 0.15,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Estimate fixed RSS-normalized maps from the shared radial center.

    The input uses all measured spokes, but only readout samples inside the
    stated calibration radius contribute. This fixed calibration side input is
    identical for all partition methods and is excluded from the primary
    center-separated evaluation metric.
    """
    if not 0.0 < calibration_fraction <= 1.0:
        raise ValueError("calibration_fraction must be in (0, 1]")
    radius = torch.linalg.vector_norm(trajectory, dim=-2)
    cutoff = calibration_fraction * radius.amax(dim=-1, keepdim=True)
    mask = radius <= cutoff
    weights = radial_density(trajectory) * mask
    coil_images = operator.adjoint(
        kspace * broadcast_sample_weights(weights, kspace), trajectory
    )
    rss = torch.sqrt(torch.sum(torch.abs(coil_images) ** 2, dim=1, keepdim=True))
    maps = coil_images / rss.clamp_min(epsilon)
    return torch.where(rss > epsilon, maps, torch.zeros_like(maps))


def complex_to_channels(image: torch.Tensor) -> torch.Tensor:
    if not image.is_complex() or image.ndim != 4 or image.shape[1] != 1:
        raise ValueError("expected complex image with shape (batch, 1, height, width)")
    return torch.cat((image.real, image.imag), dim=1)


def channels_to_complex(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 4 or image.shape[1] != 2:
        raise ValueError("expected real tensor with two complex channels")
    return torch.complex(image[:, :1], image[:, 1:2])


def normalized_l1_l2_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Original SSDU normalized L1/L2 k-space objective."""
    difference = prediction - target
    l2 = torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(target).clamp_min(1e-8)
    l1 = torch.sum(torch.abs(difference)) / torch.sum(torch.abs(target)).clamp_min(1e-8)
    return 0.5 * (l1 + l2)
