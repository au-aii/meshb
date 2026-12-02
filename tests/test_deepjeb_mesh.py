"""Geometry and boundary-condition transfer checks for bracket remeshing."""

from itertools import permutations, product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from deepjeb_mesh import boundary_faces, refine_budget, split_surface, validate_refinement


def cube_mesh():
    xyz = np.array(list(product(range(3), repeat=3)), dtype=float)
    index = {tuple(x): i for i, x in enumerate(xyz)}
    elements = []
    for lower in product(range(2), repeat=3):
        for order in permutations(range(3)):
            p = list(lower)
            nodes = [index[tuple(p)]]
            for axis in order:
                p[axis] += 1
                nodes.append(index[tuple(p)])
            elements.append(nodes)
    return xyz, np.array(elements)


class DeepJEBMeshTests(unittest.TestCase):
    def test_shared_stars_preserve_tagged_faces_force_and_moment(self):
        p, t = cube_mesh()
        marks = np.arange(len(t), dtype=float)
        result = refine_budget(p, t, marks, 3 * len(t))
        new_p, new_t, _, edges = result
        self.assertLessEqual(abs(len(new_t) / (3 * len(t)) - 1), .05)
        validate_refinement(p, t, *result)
        base_faces = boundary_faces(t)
        base_faces = base_faces[(p[base_faces, 0] == 2).all(axis=1)]
        new_faces, parents = split_surface(base_faces, len(p), edges)
        self.assertGreater(len(new_faces), len(base_faces))

        def area_and_moment(pts, faces):
            x = pts[faces]
            area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
            return area, area[:, None] * x.mean(axis=1)

        coarse_area, coarse_moment = area_and_moment(p, base_faces)
        fine_area, fine_moment = area_and_moment(new_p, new_faces)
        np.testing.assert_allclose(np.bincount(parents, weights=fine_area), coarse_area)
        summed = np.zeros_like(coarse_moment)
        np.add.at(summed, parents, fine_moment)
        np.testing.assert_allclose(summed, coarse_moment)

    def test_published_cell_indices_and_deterministic_replay(self):
        p, t = cube_mesh()
        marks = np.arange(len(t), dtype=float)
        for first, second in zip(refine_budget(p, t, marks, 60), refine_budget(p, t, marks, 60)):
            np.testing.assert_array_equal(first, second)
        unchanged_p, unchanged_t, parents, edges = refine_budget(p, t, marks, len(t))
        np.testing.assert_array_equal(p, unchanged_p)
        np.testing.assert_array_equal(t, unchanged_t)
        np.testing.assert_array_equal(parents, np.arange(len(t)))
        self.assertEqual(edges.shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
