import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from surrogate_design_operate import decision_list, order_for_screen


def candidate(seed, mass, direct_peak, recovered_peak, fem_seconds):
    return dict(seed=seed, mass=mass,
                ridge=dict(valid=True,final=dict(peak=direct_peak),seconds=1.),
                geometry=dict(valid=True,final=dict(peak=recovered_peak),seconds=fem_seconds))


class ScreeningTest(unittest.TestCase):
    def test_fill_with_smallest_excess_when_only_one_passes(self):
        rows=[candidate(1,.8,.160,.12,5),candidate(2,.9,.152,.12,5),candidate(3,.7,.175,.12,5)]
        self.assertEqual(order_for_screen(rows),[2,1])

    def test_all_screening_costs_precede_confirmations_and_failed_limit_is_respected(self):
        rows=[candidate(1,.7,.15,.17,40),candidate(2,.8,.14,.145,20),candidate(3,.85,.14,.13,5)]
        result=decision_list(rows,"geometry",order_for_screen(rows))
        self.assertEqual(result["deadlines"][60],dict(completed=1,seed=None))
        self.assertEqual(result["final"],dict(completed=2,seed=2))
        self.assertEqual(result["warm_seconds"],63)
