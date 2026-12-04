import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from meshb import fem
from meshb.geometry import Circle, Problem
from meshb.mesher import mesh_problem
from meshb.photo_plate import Plate, photo_contours
from scripts.photo_plate import predicted_field


EXAMPLE = Path(__file__).resolve().parents[1]/"runs/photo_plate"


class PhotoPlateTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((EXAMPLE/"case.json").read_text())

    def test_frozen_prediction_matches_image_and_rejects_changed_load(self):
        _, rings = photo_contours(EXAMPLE/self.case["image"], self.case)
        plate = Plate.from_pixels(rings, self.case)
        self.assertEqual(len(plate.rings), 2)
        x = plate.encode()
        self.assertEqual(x.shape, (7, 64, 128))
        self.assertFalse(np.any((x[2] != 0) & (x[3] != 0)))
        saved = EXAMPLE/"example/prediction.npz"
        predicted_field(x, None, saved)
        changed = Plate.from_pixels(rings, dict(self.case, traction_angle_deg=30)).encode()
        with self.assertRaisesRegex(ValueError, "different input"):
            predicted_field(changed, None, saved)

    def test_arbitrary_silhouette_preserves_multiple_holes(self):
        img = np.full((80, 120), 255, dtype=np.uint8)
        img[10:60, 10:100] = 0
        img[10:30, 10:30] = 255
        img[35:43, 42:50] = 255
        img[30:46, 70:80] = 255
        case = dict(self.case, contrast="luminance", crop_xyxy=[0,0,120,80])
        with TemporaryDirectory() as temp:
            path = Path(temp)/"masked.png"
            Image.fromarray(img).save(path)
            _, rings = photo_contours(path, case)
            self.assertEqual(len(rings), 3)
            with self.assertRaisesRegex(ValueError, "clips"):
                photo_contours(path, dict(case, crop_xyxy=[35,0,120,80]))

    def test_explicit_boundary_reproduces_rectangular_solver(self):
        from meshb.geometry import near_features
        prob = Problem(holes=[Circle(1., .5, .18)], notches=[], load_angle=.2, seed=0, family="holes")
        p, t = mesh_problem(prob, lambda x, y: .12)
        edges = fem.boundary_edges(t)
        right = edges[np.isclose(p[edges,0], 2).all(axis=1)]
        region = near_features(prob, p[:,0], p[:,1])
        explicit = fem.solve_boundaries(p, t, np.flatnonzero(np.isclose(p[:,0],0)), right, prob.traction, region)
        original = fem.solve(prob, p, t)
        np.testing.assert_array_equal(explicit.u, original.u)
        self.assertEqual(explicit.qoi, original.qoi)


if __name__ == "__main__":
    unittest.main()
