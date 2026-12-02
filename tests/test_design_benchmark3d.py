import unittest

from scripts.design_benchmark3d import Candidate, recommendations
from scripts.certify_design3d import feasibility,time_to_accuracy


class DesignTimingTests(unittest.TestCase):
    def test_recommend_only_finished_feasible_rows(self):
        def row(seed,t,m,p):
            return dict(seed=seed,mass=m,estimated_peak=p,finished_seconds=t,valid=True)
        cases=[row(1,60,.8,.151),row(2,60.01,.75,.15),row(3,120,.70,.155),row(4,610,.69,.14)]
        choices=recommendations(cases)
        self.assertEqual(choices["60"]["seed"],1)
        self.assertEqual(choices["180"]["seed"],2)
        self.assertEqual(choices["600"]["seed"],2)
        self.assertEqual(recommendations([])["60"]["seed"],None)

    def test_certification_requires_both_loads(self):
        def ref(a,b):
            return dict(valid=True,low={"peak":a},high={"peak":b})
        ok=ref(.150,.153)
        self.assertEqual(feasibility([ok,ok]),"feasible")
        self.assertEqual(feasibility([ok,ref(.153,.155)]),"uncertain")
        self.assertEqual(feasibility([dict(valid=False),ref(.155,.156)]),"violated")

    def test_elapsed_includes_unsuccessful_lower_budgets(self):
        reference=dict(peak=1.,energy=1.,tip=[1.,0.,0.])
        refs=[dict(valid=True,low=reference,high=reference)]*2
        def row(seconds,peak):
            response=dict(reference,peak=peak)
            return dict(valid=True,seconds=seconds,loads={str(d):dict(final=response) for d in (0,1)})
        times={"5000":row(2.,.75),"10000":row(4.,.95),"20000":row(8.,.99)}
        result=time_to_accuracy(times,refs,1.5)
        self.assertEqual(result["budget"],10000)
        self.assertEqual(result["warm_seconds"],6.)
        self.assertEqual(result["with_setup_seconds"],7.5)

    def test_reference_sensitive_accuracy_does_not_count_as_reached(self):
        ref=dict(peak=1.,energy=1.,tip=[1.,0.,0.])
        coarse=dict(ref,peak=1.02)
        refs=[dict(valid=True,low=coarse,high=ref)]*2
        response=dict(ref,peak=.906)
        row=dict(valid=True,seconds=1.,loads={str(d):dict(final=response) for d in (0,1)})
        result=time_to_accuracy({k:row for k in ("5000","10000","20000")},refs,0.)
        self.assertEqual(result["status"],"reference_sensitive")

    def test_mass_uses_both_cylinders(self):
        import math
        part=Candidate(22,((.7,.4,.1),(1.3,.6,.13)))
        self.assertAlmostEqual(part.mass,.4*(2-math.pi*(.1**2+.13**2)))
        self.assertEqual(part.at(0).cuts,part.at(1).cuts)

