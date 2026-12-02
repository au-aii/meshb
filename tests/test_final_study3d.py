import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.holdout3d import NumericalFailure, interval, physics, solve_case, target_problem


class FrozenStudyTest(unittest.TestCase):
    def test_synthetic_geometry_and_opposed_loads(self):
        for outside in (False, True):
            one, two = (target_problem(3344, d, outside) for d in (0, 1))
            self.assertEqual(one.cuts, two.cuts)
            self.assertGreaterEqual(abs(np.degrees(one.tilt)), 20)
            self.assertLessEqual(abs(np.degrees(one.tilt)), 36)
            self.assertGreater(abs(np.degrees(two.tilt)), 41)
            self.assertLess(one.tilt*two.tilt, 0)
            self.assertEqual(one.cuts[0].cy > .47, outside)

    def test_trial_failures_are_saved_and_not_counted_twice(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"freeze.json").write_text("{}")
            with patch("scripts.holdout3d.run_physics_case", side_effect=NumericalFailure("Newton")) as solver:
                solve_case(root, "3344_0", {}, None)
                solve_case(root, "3344_0", {}, None)
                self.assertEqual(solver.call_count, 1)
            result = json.loads((root/"status/3344_0/case.json").read_text())
            self.assertTrue(result["complete"])
            self.assertFalse(result["valid"])
            self.assertEqual(result["reason"], "Newton")

    def test_numeric_and_provenance_failures_are_distinct(self):
        def fail(exc):
            raise exc
        with self.assertRaises(NumericalFailure):
            physics(fail, ArithmeticError("Newton"))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            physics(fail, ValueError("fingerprint mismatch"))
        self.assertEqual(interval([.125]*12), [.125,.125,.125])

