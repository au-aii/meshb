import unittest
import tempfile
from pathlib import Path
import hashlib
import numpy as np

from scripts.direct_surrogate3d import (
    features, encode_targets, decode_targets, Standardizer,
    response_errors, assert_disjoint, fit_ridge, ridge_predict, verify_hash,
    model_predict, fit_mlp, aggregate, verify_saved_comparison,
)


def problem(seed=1, tilt=.4):
    return dict(seed=seed, tilt=tilt, layout=dict(seed=seed, load_angle=.2,
        holes=[dict(cx=.7, cy=.3, r=.1), dict(cx=1.4, cy=.65, r=.12)], notches=[]))


class DirectSurrogateTests(unittest.TestCase):
    def test_features_ignore_seed_and_reflect_tilt(self):
        np.testing.assert_array_equal(features(problem(1,.4)),features(problem(9,-.4)))
        self.assertEqual(features(problem()).shape,(8,))

    def test_target_reflection_roundtrip(self):
        values=np.array([[.12,.001,-.01,.02,-.3]])
        encoded=encode_targets(values,np.array([-.4]))
        self.assertGreater(encoded[0,4],0)
        np.testing.assert_allclose(decode_targets(encoded,np.array([-.4])),values)

    def test_training_only_scaling_and_constant_features(self):
        train=np.array([[1.,5.],[3.,5.]])
        scaling=Standardizer.fit(train)
        np.testing.assert_allclose(scaling.transform([[100.,5.]]),[[98.,0.]])
        np.testing.assert_allclose(scaling.mean,[2.,5.])

    def test_shape_split_rejects_distinct_loads_of_one_shape(self):
        with self.assertRaisesRegex(ValueError,'shape'):
            assert_disjoint(['1_0'],['1_1'])
        assert_disjoint(['1_0','1_1'],['2_0'])

    def test_error_matches_fem_vector_definition(self):
        ref=np.array([[2.,4.,0.,0.,2.]])
        pred=np.array([[1.,5.,0.,1.,2.]])
        np.testing.assert_allclose(response_errors(pred,ref),[[.5,.25,.5]])

    def test_ridge_constant_response_does_not_penalize_intercept(self):
        x=np.arange(10,dtype=float).reshape(5,2)
        model=fit_ridge(x,np.ones((5,5))*3,10.)
        np.testing.assert_allclose(ridge_predict(model,x),3.,atol=1e-10)

    def test_reference_hash_accepts_newlines_but_rejects_modified_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ref.json'
            raw=b'{"peak": 1}\r\n'
            path.write_bytes(raw)
            expected=hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()
            verify_hash(path,expected)
            path.write_bytes(b'{"peak": 2}\r\n')
            with self.assertRaisesRegex(ValueError,'Fingerprint'):
                verify_hash(path,expected)

    def test_metrics_average_seed_errors_not_ensemble_predictions(self):
        cases={'1_0':dict(group='in_angle_in',truth=[1,1,0,0,1],methods={
            'a':dict(prediction=[.5,1,0,0,1],errors=[.5,0,0]),
            'b':dict(prediction=[1.5,1,0,0,1],errors=[.5,0,0])})}
        report=aggregate(cases,{'direct':['a','b']})['all']['direct']
        self.assertEqual(report['mean'][0],.5)
        self.assertEqual(report['joint_pass_count']['0.1'],0)

    def test_invalid_geometry_and_targets_are_rejected(self):
        p=problem()
        p['layout']['holes'].pop()
        with self.assertRaisesRegex(ValueError,'two-hole'):
            features(p)
        with self.assertRaisesRegex(ValueError,'positive'):
            encode_targets([[0,1,0,0,1]],[.4])

    def test_portable_mlp_matches_torch_forward(self):
        import torch
        torch.set_num_threads(1)
        model,_=fit_mlp(np.zeros((2,8)),np.zeros((2,5)),0,.01)
        layers=[dict(weight=m.weight.detach().numpy().tolist(),bias=m.bias.detach().numpy().tolist(),
                     activation='linear' if i==4 else 'tanh')
                for i,m in enumerate(model) if isinstance(m,torch.nn.Linear)]
        x=np.ones((1,8),dtype=np.float32)*.2
        with torch.inference_mode():
            expected=model(torch.tensor(x)).numpy()
        np.testing.assert_allclose(model_predict(dict(kind='mlp',layers=layers),x),expected,atol=1e-6)

    def test_replay_rejects_missing_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                verify_saved_comparison(Path(folder))


if __name__=='__main__':
    unittest.main()
