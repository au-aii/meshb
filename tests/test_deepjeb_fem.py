from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from deepjeb_fem import Deck, EDGES, base_mesh, boundary_data, quadratic_mesh, solve_elastic
from deepjeb_mesh import refine_budget


def cube():
    p = np.array([[x, y, z] for x in (0., 1.) for y in (0., 1.) for z in (0., 1.)])
    t = np.array([[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7],
                  [0, 4, 5, 7], [0, 4, 6, 7]])
    edges, inv = np.unique(np.sort(t[:, EDGES], axis=2).reshape(-1, 2), axis=0, return_inverse=True)
    p = np.vstack((p, p[edges].mean(axis=1)))
    t = np.hstack((t, 8 + inv.reshape(-1, 6)))
    ids = 1 + np.arange(len(p))
    return Deck(ids, p, ids[t], ids[p[:, 0] == 0], ids[p[:, 0] == 1], np.array([1., .5, .5]),
                1000., 0., {"test": np.array([100., 0., 0., 0., 0., 0.])})


class TestElasticity(unittest.TestCase):
    def test_constant_tension(self):
        deck = cube()
        for is_quadratic in (False, True):
            with self.subTest(is_quadratic=is_quadratic):
                points, tets, ids = (quadratic_mesh if is_quadratic else base_mesh)(deck)
                fixed = np.flatnonzero(points[:, 0] == 0)
                loaded = np.flatnonzero(points[:, 0] == 1)
                weights = np.zeros((len(loaded), 3, 6))
                # Constant pressure on the two right triangles: P2 corner shape
                # integrals vanish, and each edge integral equals area/3.
                faces = np.array([[4, 5, 7], [4, 6, 7]])
                for face in faces:
                    xyz = deck.points[face]
                    locations = (xyz[[[0, 1], [1, 2], [0, 2]]].mean(axis=1)
                                 if is_quadratic else xyz)
                    for p in locations:
                        row = np.flatnonzero(np.all(points[loaded] == p, axis=1)).item()
                        weights[row, 0, 0] += 1/6
                s = solve_elastic(points, tets, fixed, loaded, weights, deck, "test", method="direct")
                exact = np.zeros_like(points)
                exact[:, 0] = points[:, 0] / 10
                np.testing.assert_allclose(s.displacement, exact, atol=5e-14)
                np.testing.assert_allclose(s.nodal_vm, 100., atol=1e-10)
                self.assertLess(s.metrics["force_balance_rel"], 1e-12)

    def test_refined_wrench_preserves_coarse_virtual_work(self):
        deck = cube()
        p, t, ids = base_mesh(deck)
        _, coarse_lug, coarse_w = boundary_data(deck, p, t, ids)
        pp, tt, _, edges = refine_budget(p, t, np.ones(len(t)), 80)
        _, new_lug, new_w = boundary_data(deck, pp, tt, ids, edges)
        self.assertGreater(len(new_lug), len(coarse_lug))
        v = np.zeros((len(pp), 3))
        v[:len(p)] = np.random.default_rng(4).normal(size=p.shape)
        for k, (a, b) in enumerate(edges, start=len(p)):
            v[k] = .5 * (v[a] + v[b])
        np.testing.assert_allclose(np.einsum("ni,nik->k", v[coarse_lug], coarse_w),
                                   np.einsum("ni,nik->k", v[new_lug], new_w), atol=1e-13)


if __name__ == "__main__":
    unittest.main()
