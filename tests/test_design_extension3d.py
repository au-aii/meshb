import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

from scripts import extend_design_accuracy3d as study
from scripts.extend_design_accuracy3d import compare, measure_pair, outcome


def extra(seconds, low, high):
    return dict(measurement=dict(seconds=seconds), check=dict(valid=True, low_pass=low, high_pass=high))


class DesignAccuracyExtensionTest(unittest.TestCase):
    def test_primary_success_and_uncertified_reference_stay_unchanged(self):
        reached = dict(status="reached", warm_seconds=2., levels=[dict(budget=5000)])
        self.assertEqual(outcome(reached, {}), dict(status="reached", warm_seconds=2., budget=5000))
        self.assertIsNone(outcome(dict(status="uncertain_reference"), {})["warm_seconds"])
        with self.assertRaises(ValueError):
            outcome(reached, {"40000": extra(1,True,True)})

    def test_accumulates_all_original_and_extra_time_and_requires_both_references(self):
        original=dict(status="budget_ceiling", warm_seconds=9.)
        attempts={"40000":extra(20.,True,False)}
        self.assertEqual(outcome(original,attempts)["status"],"pending")
        attempts["80000"]=extra(47.,True,True)
        self.assertEqual(outcome(original,attempts), dict(status="reached", warm_seconds=76., budget=80000))
        attempts["80000"]=extra(47.,False,False)
        self.assertEqual(outcome(original,attempts)["status"],"reference_sensitive")

    def test_meshing_failure_retains_completed_load_and_unexpected_errors_propagate(self):
        def generate():
            raise Exception("synthetic mesh generation failure")
        gmsh_generate=FunctionType(generate.__code__, {"__name__":"gmsh"})
        def solve(direction, method, budget, predictor):
            if direction:
                gmsh_generate()
            return dict(final={"peak":1.})
        part=SimpleNamespace(seed=1,mass=.5,at=lambda d:d)
        with patch.object(study,"solve_method",side_effect=solve):
            row=measure_pair(part,"geometry",40000,None)
        self.assertFalse(row["valid"])
        self.assertEqual(row["failed_load"],1)
        self.assertIn("0",row["loads"])
        self.assertGreater(row["seconds"],0.)
        with patch.object(study,"solve_method",side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                measure_pair(part,"geometry",40000,None)

    def test_completed_worker_is_idempotent(self):
        primary={"matched_accuracy":{"0_geometry":{"1":dict(status="reached",warm_seconds=1.,levels=[dict(budget=5000)])}}}
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            study.save_json(root/"results.json",primary)
            with patch.object(study,"series_config",return_value={}), patch.object(study,"series",return_value=[]):
                study.run_worker(root,root,root/"extra",0,"geometry",0.)
                path=root/"extra/0/geometry/trial.json"
                first=path.read_bytes()
                study.run_worker(root,root,root/"extra",0,"geometry",0.)
                self.assertEqual(first,path.read_bytes())
                self.assertEqual(study.read_json(path)["startup_seconds"],[])

    def test_all_loads_and_responses_count(self):
        ref=dict(peak=1.,energy=1.,tip=[1.,0.,0.])
        refs=[dict(low=ref,high=ref),dict(low=ref,high=ref)]
        row=dict(valid=True,loads={"0":{"final":ref},"1":{"final":dict(ref,energy=1.03)}})
        result=compare(row,refs)
        self.assertFalse(result["low_pass"])
        self.assertFalse(result["high_pass"])
        self.assertEqual(compare(dict(valid=False,failure="budget"),refs)["reason"],"budget")
