import unittest
from unittest.mock import patch

import numpy as np

from meshb3d.sizing import mesh_at_budget3d, uniform_field3d
from scripts.benchmark_solver3d import problem
from scripts.reference_convergence3d import compare_levels


class ReferenceTests(unittest.TestCase):
    def test_budget_exhaustion_cannot_produce_a_score(self):
        prob = problem("hole")
        invalid = (np.zeros((4, 3)), np.zeros((80, 4), dtype=int))
        with patch("meshb3d.sizing.mesh_problem3d", return_value=invalid):
            with self.assertRaisesRegex(RuntimeError, "budget"):
                mesh_at_budget3d(prob, uniform_field3d(prob), 100, tries=2)

    def test_symmetric_peak_locations_are_equivalent(self):
        coarse = dict(peak=3., mid_peak=3., energy=0.42, peak_xyz=[1, .4, .3])
        fine = dict(coarse, peak_xyz=[1, .6, .1])
        self.assertTrue(compare_levels(coarse, fine)["passed"])
        self.assertFalse(compare_levels(dict(coarse, energy=.41), fine)["passed"])


if __name__ == "__main__":
    unittest.main()
