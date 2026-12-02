import math
import unittest
from unittest.mock import patch

import numpy as np
from skfem import MeshTet

from meshb.geometry import Circle, Problem
from meshb3d import fem
from meshb3d.fem import SolverConfig3D, solve3d
from meshb3d.geometry import H, T, W, Problem3D
from meshb3d.sizing import mesh_at_budget3d, uniform_field3d


class Solver3DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = MeshTet.init_tensor(np.linspace(0, W, 9),
                                       np.linspace(0, H, 5),
                                       np.linspace(0, T, 4))

    def solve(self, problem, solver):
        return solve3d(problem, self.mesh.p.T, self.mesh.t.T, solver=solver)

    def test_uniaxial_patch_matches_exact_displacement_and_energy(self):
        problem = Problem3D(layout=Problem(load_angle=0.0))
        # nu=0 makes the exact uniaxial field compatible with the clamped face.
        with patch.object(fem, "LAM", 0.0), patch.object(fem, "MU", 0.5), patch.object(fem, "NU", 0.0):
            for method in ("direct", "amg_cg"):
                sol = self.solve(problem, SolverConfig3D(method=method))
                np.testing.assert_allclose(sol.u[:, 0], sol.p[:, 0], atol=1e-7)
                np.testing.assert_allclose(sol.u[:, 1:], 0.0, atol=1e-7)
                self.assertAlmostEqual(sol.energy, 0.4, places=7)
                self.assertLessEqual(sol.solver_stats.relative_residual, 1e-8)

    def test_bending_amg_matches_direct_on_identical_mesh(self):
        problem = Problem3D(layout=Problem(load_angle=0.0), tilt=math.pi / 2)
        direct = self.solve(problem, SolverConfig3D())
        iterative = self.solve(problem, SolverConfig3D(method="amg_cg"))
        self.assertLess(np.linalg.norm(direct.u - iterative.u) / np.linalg.norm(direct.u), 1e-6)
        self.assertLess(abs(iterative.energy / direct.energy - 1), 1e-6)
        self.assertGreater(iterative.solver_stats.iterations, 0)
        self.assertTrue(math.isnan(iterative.qoi))

    def test_hole_peak_stress_matches_direct(self):
        problem = Problem3D(layout=Problem(holes=[Circle(1.0, 0.5, 0.1)], load_angle=0.0))
        p, t = mesh_at_budget3d(problem, uniform_field3d(problem), 2500)
        direct = solve3d(problem, p, t)
        iterative = solve3d(problem, p, t, solver=SolverConfig3D(method="amg_cg"))
        self.assertTrue(math.isfinite(iterative.qoi))
        self.assertLess(abs(iterative.qoi / direct.qoi - 1), 1e-6)

    def test_nonconverged_cg_is_rejected(self):
        problem = Problem3D(layout=Problem(load_angle=0.0), tilt=math.pi / 2)
        with self.assertRaisesRegex(RuntimeError, "converg|residual"):
            self.solve(problem, SolverConfig3D(method="amg_cg", maxiter=1, rtol=1e-14))

    def test_solver_stats_are_json_serializable(self):
        import json
        from dataclasses import asdict
        sol = self.solve(Problem3D(layout=Problem(load_angle=0.0)), SolverConfig3D())
        encoded = json.dumps(asdict(sol.solver_stats), allow_nan=False)
        self.assertGreater(json.loads(encoded)["n_dofs"], 0)

    def test_benchmark_measures_interpreter_not_windows_launcher(self):
        import argparse
        import importlib.util
        from pathlib import Path
        from tempfile import TemporaryDirectory
        spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).resolve().parents[1] / "scripts/benchmark_solver3d.py")
        benchmark = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(benchmark)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            mesh = path / "mesh.npz"
            prob = Problem3D(layout=Problem(load_angle=0.0))
            np.savez_compressed(mesh, p=self.mesh.p.T, t=self.mesh.t.T, problem=prob.to_json())
            args = argparse.Namespace(method="direct", rtol=1e-9, maxiter=1000)
            result = benchmark.run_worker(args, mesh, path / "direct/result.json")
            self.assertEqual(result["status"], "ok")
            self.assertGreater(result["peak_rss_mb"], 50.0)

    def test_invalid_solver_settings_are_rejected(self):
        for kwargs in ({"method": "typo"}, {"rtol": 0.0}, {"rtol": float("nan")},
                       {"rtol": 1.0}, {"maxiter": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SolverConfig3D(**kwargs)


if __name__ == "__main__":
    unittest.main()
