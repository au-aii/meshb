import unittest
from pathlib import Path
import json

import numpy as np

from scripts.bend_teacher3d import AMR, ANGLES, GX, bend_fields, evaluate_candidates, specimen, verify_case


class BendTeacherTest(unittest.TestCase):
    def test_local_patch_follows_coarse_peak_and_preserves_base(self):
        prob = specimen(1101, ANGLES[0])
        hole = prob.cuts[0]
        base = np.zeros_like(GX)
        p = [hole.cx+hole.r, hole.cy, 0]
        low = dict(bend_fields(prob, base, p))
        p[2] = .4
        high = dict(bend_fields(prob, base, p))
        self.assertEqual(len(low), 12)
        self.assertEqual(len({v.tobytes() for v in low.values()}), 12)
        for k in low:
            self.assertTrue(np.isfinite(low[k]).all())
            np.testing.assert_allclose(low[k],high[k][::-1],atol=1e-14)
        self.assertFalse(np.any(base))

    def test_rejects_duplicate_specimen_or_wrong_direction(self):
        prob = json.loads(specimen(1103, ANGLES[0]).to_json())
        config = dict(seed=1103, direction=0, problem=prob)
        verify_case(config, 1103, 0, prob)
        with self.assertRaises(ValueError):
            verify_case(config, 1104, 0, json.loads(specimen(1104,ANGLES[0]).to_json()))
        with self.assertRaises(ValueError):
            verify_case(config, 1103, 1, json.loads(specimen(1103,ANGLES[1]).to_json()))

    def test_recomputes_all_four_previous_decisions(self):
        root = Path(__file__).resolve().parents[1]/"runs"/"nonlinear_n2"
        expected = json.loads((root/"results.json").read_text())["cases"]
        for key,row in expected.items():
            with self.subTest(key=key):
                ref=json.loads((root/key/"reference.json").read_text())
                low,high=(ref["solves"][str(n)] for n in ref["ref_levels"])
                old=json.loads((root/key/"teacher.json").read_text())
                candidates={k:v for k,v in old["solves"].items() if k not in AMR}
                result=evaluate_candidates(old["solves"],candidates,{},low,high,ref["decision"]["peak"])
                self.assertEqual(result["passed"],row["passed"])
                self.assertEqual(result["best"],row["best"])
                self.assertEqual(result["gain"],row["peak_gain"])
                self.assertEqual(result["coarse_gain"],row["coarse_reference_gain"])
                missing=evaluate_candidates(old["solves"],candidates,{"missing":"failed"},low,high,ref["decision"]["peak"])
                self.assertFalse(missing["passed"])
