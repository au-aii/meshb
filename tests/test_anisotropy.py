import unittest

import numpy as np
import torch

from meshb.anisotropy import metric_components
from meshb.model import UNet
from scripts.anisotropic_study import validate_rotation


class MetricTests(unittest.TestCase):
    def test_det_and_axis(self):
        fields = np.zeros((3, 1, 3))
        fields[0] = np.log(.7)
        angles = np.array([0, np.pi / 4, np.pi / 2])
        fields[1, 0] = np.log(2.5) * np.cos(2 * angles)
        fields[2, 0] = np.log(2.5) * np.sin(2 * angles)
        xx, xy, yy = metric_components(fields, 1.)
        matrices = np.stack([xx, xy, xy, yy], axis=-1).reshape(-1, 2, 2)
        eigenvalues, vectors = np.linalg.eigh(matrices)
        np.testing.assert_allclose(np.linalg.det(matrices), 1 / .7**4)
        np.testing.assert_allclose(np.sqrt(eigenvalues[:, 1] / eigenvalues[:, 0]), 2.5)
        expected = np.column_stack([np.cos(angles), np.sin(angles)])
        np.testing.assert_allclose(np.abs(np.sum(vectors[:, :, 1] * expected, axis=1)), 1.)

    def test_rotation_reaches_real_triangles(self):
        self.assertEqual(len(validate_rotation()), 2)

    def test_default_network_shape_is_compatible(self):
        x = torch.zeros(1, 7, 16, 16)
        self.assertEqual(tuple(UNet(base=4, depth=1)(x).shape), (1, 16, 16))
        self.assertEqual(tuple(UNet(base=4, depth=1, outputs=3)(x).shape), (1, 3, 16, 16))
