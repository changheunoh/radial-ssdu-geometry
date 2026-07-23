import importlib.util
import sys
import unittest
from pathlib import Path


HAS_GPU_STACK = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("torchkbnufft") is not None
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if HAS_GPU_STACK:
    import torch

    from trajectory_ssdu.model import SmallUnrolledSSDU
    from trajectory_ssdu.operators import (
        RadialSenseOperator,
        estimate_low_frequency_smaps,
        normalized_l1_l2_loss,
        trajectory_to_radians,
    )
    from trajectory_ssdu.trajectory import official_trajectory


@unittest.skipUnless(HAS_GPU_STACK, "torch and torchkbnufft are not installed")
class TorchNufftTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.resolution = 16
        self.trajectory = trajectory_to_radians(
            official_trajectory(5, self.resolution), self.resolution
        )

    def test_forward_and_adjoint_are_matched(self):
        operator = RadialSenseOperator(self.resolution)
        image = torch.randn(1, 1, 16, 16, dtype=torch.complex64)
        maps = torch.randn(1, 3, 16, 16, dtype=torch.complex64)
        maps = maps / torch.sqrt(
            torch.sum(torch.abs(maps) ** 2, dim=1, keepdim=True)
        )
        kspace = torch.randn(1, 3, 160, dtype=torch.complex64)
        left = torch.vdot(
            operator.forward(image, self.trajectory, maps).flatten(),
            kspace.flatten(),
        )
        right = torch.vdot(
            image.flatten(),
            operator.adjoint(kspace, self.trajectory, maps).flatten(),
        )
        error = torch.abs(left - right) / torch.abs(left).clamp_min(1e-8)
        self.assertLess(float(error), 1e-5)

    def test_unroll_backpropagates_lambda_loss(self):
        model = SmallUnrolledSSDU(
            base_resolution=self.resolution,
            cascades=2,
            regularizer_channels=4,
            regularizer_layers=3,
        )
        all_kspace = torch.randn(1, 3, 160, dtype=torch.complex64)
        maps = estimate_low_frequency_smaps(
            model.operator, all_kspace, self.trajectory, 0.3
        )
        theta = torch.arange(0, 160, 2)
        loss = torch.arange(1, 160, 2)
        image = model(all_kspace[..., theta], self.trajectory[..., theta], maps)
        prediction = model.predict_kspace(
            image, self.trajectory[..., loss], maps
        )
        objective = normalized_l1_l2_loss(
            prediction, all_kspace[..., loss]
        )
        objective.backward()
        gradients = [parameter.grad for parameter in model.parameters()]
        self.assertTrue(all(value is not None for value in gradients))
        self.assertTrue(
            all(torch.isfinite(value).all() for value in gradients)
        )


if __name__ == "__main__":
    unittest.main()
