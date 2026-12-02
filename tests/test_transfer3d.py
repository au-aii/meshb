import unittest

import numpy as np
import torch

from scripts.transfer_data3d import case_problem,select_label
from scripts.transfer_model3d import aligned_field,example, ConditionalMeshModel
from meshb3d.sizing import GX,GZ
from meshb3d.geometry import Problem3D,T


class TestNonlinearTransfer(unittest.TestCase):
    def test_identity_and_load_reflection(self):
        prob=case_problem(2000,0)
        field=GX + 2*GZ
        np.testing.assert_allclose(aligned_field(prob,prob,field),field,atol=1e-12)
        reflected=Problem3D(prob.layout,-prob.tilt,prob.seed)
        np.testing.assert_allclose(aligned_field(reflected,prob,field),GX+2*(T-GZ),atol=1e-12)

    def test_prediction_does_not_read_target_labels_or_target_fem(self):
        target=dict(seed=2000,prob=case_problem(2000,0))
        bank={"excluded":dict(seed=2000,valid=True),
              "other":dict(seed=2001,valid=True,prob=case_problem(2001,0),labels={"amr":GX.copy()})}
        x=example(bank,target,"amr","cpu",False)
        self.assertEqual(tuple(x["features"].shape),(1,8))
        torch.manual_seed(0)
        output=ConditionalMeshModel()(x).detach().numpy()
        self.assertTrue(np.isfinite(output).all())
        with self.assertRaises(ValueError):
            example({"excluded":bank["excluded"]},target,"amr","cpu",False)

    def test_teacher_falls_back_when_guard_fails(self):
        ref=dict(peak=1.,energy=1.,tip=[1.,0.,0.])
        base=dict(peak=.8,energy=.99,tip=[.95,0.,0.])
        local=dict(peak=.96,energy=.99,tip=[.90,0.,0.])
        both=dict(peak=.90,energy=.99,tip=[.95,0.,0.])
        self.assertEqual(select_label(base,{"local":local},ref),"baseline")
        self.assertEqual(select_label(base,{"local":local,"both":both},ref),"both")
