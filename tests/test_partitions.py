import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trajectory_ssdu.partitions import (  # noqa: E402
    GOLDEN_ANGLE_RAD,
    make_frame_partition,
    make_partition,
    partition_metrics,
    spoke_angles,
)
from trajectory_ssdu.trajectory import official_trajectory  # noqa: E402


METHODS = (
    "random",
    "angular_stratified",
    "golden_interleaved",
    "temporal_angular_balanced",
)


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.angles = spoke_angles(288)

    def test_official_golden_angle_increment(self):
        self.assertAlmostEqual(self.angles[1], GOLDEN_ANGLE_RAD)
        full = official_trajectory(8, 16)
        shifted = official_trajectory(3, 16, start_spoke=5)
        self.assertEqual(full.shape, (8, 32, 2))
        np.testing.assert_allclose(shifted, full[5:8], rtol=1e-6, atol=1e-6)

    def test_all_methods_are_exact_disjoint_partitions(self):
        for method in METHODS:
            with self.subTest(method=method):
                split = make_partition(method, self.angles, 0.2, seed=3)
                self.assertEqual(int(split.loss.sum()), 58)
                self.assertEqual(int(split.theta.sum()), 230)
                self.assertFalse(np.any(split.loss & split.theta))
                self.assertTrue(np.all(split.loss | split.theta))

    def test_splits_are_deterministic(self):
        for method in METHODS:
            first = make_partition(method, self.angles, 0.2, seed=7)
            second = make_partition(method, self.angles, 0.2, seed=7)
            np.testing.assert_array_equal(first.loss, second.loss)

    def test_trajectory_aware_geometry(self):
        random_gaps = []
        stratified_gaps = []
        for seed in range(20):
            random_gaps.append(
                partition_metrics(
                    make_partition("random", self.angles, 0.2, seed), self.angles
                )["angular_max_gap_fraction"]
            )
            stratified_gaps.append(
                partition_metrics(
                    make_partition("angular_stratified", self.angles, 0.2, seed),
                    self.angles,
                )["angular_max_gap_fraction"]
            )
        self.assertLess(np.mean(stratified_gaps), np.mean(random_gaps))
        balanced = partition_metrics(
            make_partition(
                "temporal_angular_balanced", self.angles, 0.2, seed=0
            ),
            self.angles,
        )
        self.assertLessEqual(balanced["max_unselected_temporal_run"], 9)

    def test_formal_frame_quota(self):
        for frame_size in (24, 36, 72):
            expected = round(0.2 * frame_size)
            for start in range(0, 288, frame_size):
                for method in METHODS:
                    split = make_frame_partition(
                        method,
                        self.angles,
                        start,
                        frame_size,
                        0.2,
                        seed=5,
                    )
                    self.assertEqual(int(split.loss.sum()), expected)
                    self.assertEqual(
                        int(split.theta.sum()), frame_size - expected
                    )


if __name__ == "__main__":
    unittest.main()
