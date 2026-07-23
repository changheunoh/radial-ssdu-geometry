import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trajectory_ssdu.statistics import (  # noqa: E402
    acceleration_interaction,
    bootstrap_mean_ci,
    holm_adjust,
)


class StatisticsTests(unittest.TestCase):
    def test_holm_adjustment_preserves_original_order(self):
        adjusted = holm_adjust([0.03, 0.01, 0.04])
        np.testing.assert_allclose(adjusted, [0.06, 0.03, 0.06])

    def test_bootstrap_is_reproducible_and_ordered(self):
        values = np.arange(1, 11, dtype=float)
        first = bootstrap_mean_ci(values, 1000, np.random.default_rng(12))
        second = bootstrap_mean_ci(values, 1000, np.random.default_rng(12))
        self.assertEqual(first, second)
        self.assertLess(first[0], first[1])

    def test_acceleration_interaction_definition(self):
        d24 = np.asarray([1.0, 2.0])
        d36 = np.asarray([3.0, 4.0])
        d72 = np.asarray([-1.0, 1.0])
        np.testing.assert_allclose(
            acceleration_interaction(d24, d36, d72),
            [-3.0, -2.0],
        )


if __name__ == "__main__":
    unittest.main()
