"""Small frame-wise unrolled model for trajectory-partition SSDU."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .operators import (
    RadialSenseOperator,
    broadcast_sample_weights,
    channels_to_complex,
    complex_to_channels,
    radial_density,
)


class ResidualRegularizer(nn.Module):
    def __init__(self, channels: int = 32, layers: int = 5) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("regularizer requires at least two convolutions")
        blocks: list[nn.Module] = [nn.Conv2d(2, channels, 3, padding=1), nn.ReLU()]
        for _ in range(layers - 2):
            blocks.extend((nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()))
        blocks.append(nn.Conv2d(channels, 2, 3, padding=1))
        self.network = nn.Sequential(*blocks)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.network(image)


class SmallUnrolledSSDU(nn.Module):
    """Three-cascade default with a learned gradient-DC step per cascade."""

    def __init__(
        self,
        base_resolution: int = 160,
        cascades: int = 3,
        regularizer_channels: int = 32,
        regularizer_layers: int = 5,
    ) -> None:
        super().__init__()
        if cascades < 1:
            raise ValueError("cascades must be positive")
        self.operator = RadialSenseOperator(base_resolution)
        self.regularizers = nn.ModuleList(
            ResidualRegularizer(regularizer_channels, regularizer_layers)
            for _ in range(cascades)
        )
        # softplus(-4.6002) ~= 0.01. Radial A^H A is not unit normalized.
        self.raw_steps = nn.Parameter(torch.full((cascades,), -4.60016602))

    def forward(
        self,
        theta_kspace: torch.Tensor,
        theta_trajectory: torch.Tensor,
        sensitivity_maps: torch.Tensor,
    ) -> torch.Tensor:
        density = radial_density(theta_trajectory)
        image = self.operator.adjoint(
            theta_kspace * broadcast_sample_weights(density, theta_kspace),
            theta_trajectory,
            sensitivity_maps,
        )
        initial_prediction = self.operator.forward(
            image, theta_trajectory, sensitivity_maps
        )
        numerator = torch.sum(
            initial_prediction.conj() * theta_kspace, dim=(1, 2), keepdim=True
        )
        denominator = torch.sum(
            initial_prediction.conj() * initial_prediction,
            dim=(1, 2),
            keepdim=True,
        ).real.clamp_min(1e-8)
        image = image * (numerator / denominator).reshape(-1, 1, 1, 1)
        for regularizer, raw_step in zip(self.regularizers, self.raw_steps):
            correction = channels_to_complex(regularizer(complex_to_channels(image)))
            residual = (
                self.operator.forward(image, theta_trajectory, sensitivity_maps)
                - theta_kspace
            )
            gradient = self.operator.adjoint(
                residual, theta_trajectory, sensitivity_maps
            )
            image = image + correction - F.softplus(raw_step) * gradient
        return image

    def predict_kspace(
        self,
        image: torch.Tensor,
        trajectory: torch.Tensor,
        sensitivity_maps: torch.Tensor,
    ) -> torch.Tensor:
        return self.operator.forward(image, trajectory, sensitivity_maps)
