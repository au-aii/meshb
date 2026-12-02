"""Size fields on a fixed (NZ, NY, NX) = (12, 32, 64) grid, stored as log(element edge length).
Same contract as meshb.sizing: every method gives a relative field; the scale is set afterwards
so the mesh has the requested number of tetrahedra.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from meshb.geometry import inside

from .geometry import H, T, W, Problem3D
from .mesher import mesh_problem3d

NZ, NY, NX = 12, 32, 64
XS = (np.arange(NX) + 0.5) * W / NX
YS = (np.arange(NY) + 0.5) * H / NY
ZS = (np.arange(NZ) + 0.5) * T / NZ
GZ, GY, GX = np.meshgrid(ZS, YS, XS, indexing="ij")  # (NZ, NY, NX)
CELL = (W / NX) * (H / NY) * (T / NZ)
TET_PER_VOL = 6 * math.sqrt(2)  # regular tets of edge h fill h^3 / (6 sqrt 2) each


def domain_mask3d(prob: Problem3D) -> np.ndarray:
    return inside(prob.layout, GX, GY)


class GridField3D:
    """h(x, y, z) by trilinear interpolation of exp(logh); plain Python for Gmsh's callback."""

    def __init__(self, logh: np.ndarray):
        self.logh = np.asarray(logh, dtype=np.float64)
        self._h = np.exp(self.logh).tolist()
        self._d = (T / NZ, H / NY, W / NX)

    def __call__(self, x: float, y: float, z: float) -> float:
        dz, dy, dx = self._d
        fz = min(max(z / dz - 0.5, 0.0), NZ - 1.000001)
        fy = min(max(y / dy - 0.5, 0.0), NY - 1.000001)
        fx = min(max(x / dx - 0.5, 0.0), NX - 1.000001)
        k, i, j = int(fz), int(fy), int(fx)
        tz, ty, tx = fz - k, fy - i, fx - j
        h = self._h

        def plane(kk):
            r0, r1 = h[kk][i], h[kk][i + 1]
            return (1 - ty) * ((1 - tx) * r0[j] + tx * r0[j + 1]) + ty * ((1 - tx) * r1[j] + tx * r1[j + 1])

        return (1 - tz) * plane(k) + tz * plane(k + 1)


def normalize3d(logh: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return logh - logh[mask].mean()


def estimated_count3d(logh: np.ndarray, mask: np.ndarray) -> float:
    return TET_PER_VOL * float(np.exp(-3 * logh[mask]).sum() * CELL)


def mesh_at_budget3d(prob: Problem3D, rel_logh: np.ndarray, budget: int, tol: float = 0.05, tries: int = 5):
    if budget < 1 or tries < 1 or not 0 < tol < 1:
        raise ValueError("budget and tries must be positive and tol must be between 0 and 1")
    mask = domain_mask3d(prob)
    logh = rel_logh + math.log(estimated_count3d(rel_logh, mask) / budget) / 3
    for _ in range(tries):
        p, t = mesh_problem3d(prob, GridField3D(logh))
        ratio = t.shape[0] / budget
        if abs(len(t) - budget) <= tol * budget:
            return p, t
        logh = logh + math.log(ratio) / 3
    raise RuntimeError(f"mesh budget {budget} missed after {tries} attempts: {len(t)} elements")


def uniform_field3d(prob: Problem3D) -> np.ndarray:
    return np.zeros((NZ, NY, NX))


def heuristic_field3d(prob: Problem3D, ratio: float = 4.0, reach: float = 3.0) -> np.ndarray:
    """The 2D rule extruded: refine near holes / notches, ignore the load."""
    logh = np.zeros((NZ, NY, NX))
    for c in prob.cuts:
        d = np.clip((np.hypot(GX - c.cx, GY - c.cy) - c.r) / (reach * c.r), 0, 1)
        logh = np.minimum(logh, -math.log(ratio) * (1 - d))
    return normalize3d(logh, domain_mask3d(prob))


_GRID_PTS = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)


def field_from_elements3d(prob: Problem3D, p: np.ndarray, t: np.ndarray, logh_elem: np.ndarray,
                          smooth: float = 1.0, max_ratio: float = 40.0) -> np.ndarray:
    """Per-element target sizes -> smooth relative grid field (nearest element, then Gaussian)."""
    cen = p[t].mean(axis=1)
    _, idx = cKDTree(cen).query(_GRID_PTS)
    g = gaussian_filter(logh_elem[idx].reshape(NZ, NY, NX), smooth)
    mask = domain_mask3d(prob)
    g = normalize3d(g, mask)
    lo = np.quantile(g[mask], 0.002)
    return np.clip(g, lo, lo + math.log(max_ratio))
