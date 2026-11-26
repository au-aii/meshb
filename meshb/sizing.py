"""Size fields on a fixed 64 x 128 grid, stored as log(element size).

Every method (uniform, heuristic, AMR teacher, model B) produces a *relative*
log-size field. The absolute scale is set afterwards so that the mesh has the
requested element budget; this keeps the comparison fair (same element count).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

from .geometry import H, W, Problem, inside
from .mesher import mesh_problem

NY, NX = 64, 128
XS = (np.arange(NX) + 0.5) * W / NX
YS = (np.arange(NY) + 0.5) * H / NY
GX, GY = np.meshgrid(XS, YS)  # (NY, NX)
CELL = (W / NX) * (H / NY)
TRI_PER_AREA = 4 / math.sqrt(3)  # equilateral triangles of edge h cover h^2 * sqrt(3) / 4


def domain_mask(prob: Problem) -> np.ndarray:
    return inside(prob, GX, GY)


class GridField:
    """h(x, y) by bilinear interpolation of exp(logh). Plain Python on purpose: Gmsh calls it
    tens of thousands of times per mesh, and per-call overhead dominates."""

    def __init__(self, logh: np.ndarray):
        self.logh = np.asarray(logh, dtype=np.float64)
        self._h = np.exp(self.logh).tolist()
        self._dx, self._dy = W / NX, H / NY

    def __call__(self, x: float, y: float) -> float:
        fx = min(max(x / self._dx - 0.5, 0.0), NX - 1.000001)
        fy = min(max(y / self._dy - 0.5, 0.0), NY - 1.000001)
        i, j = int(fy), int(fx)
        ty, tx = fy - i, fx - j
        r0, r1 = self._h[i], self._h[i + 1]
        return (1 - ty) * ((1 - tx) * r0[j] + tx * r0[j + 1]) + ty * ((1 - tx) * r1[j] + tx * r1[j + 1])

    def shifted(self, dlog: float) -> "GridField":
        return GridField(self.logh + dlog)


def normalize(logh: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Relative field: zero mean inside the domain, values outside filled for interpolation."""
    out = logh - logh[mask].mean()
    return out


def estimated_count(logh: np.ndarray, mask: np.ndarray) -> float:
    return TRI_PER_AREA * float(np.exp(-2 * logh[mask]).sum() * CELL)


def mesh_at_budget(prob: Problem, rel_logh: np.ndarray, budget: int, tol: float = 0.05, tries: int = 4):
    """Scale a relative field so the mesh has ~budget triangles; returns (p, t, field)."""
    mask = domain_mask(prob)
    logh = rel_logh + 0.5 * math.log(estimated_count(rel_logh, mask) / budget)
    for _ in range(tries):
        field = GridField(logh)
        p, t = mesh_problem(prob, field)
        ratio = t.shape[0] / budget
        if abs(ratio - 1) <= tol:
            break
        logh = logh + 0.5 * math.log(ratio)
    return p, t, field


def uniform_field(prob: Problem) -> np.ndarray:
    return np.zeros((NY, NX))


def heuristic_field(prob: Problem, ratio: float = 4.0, reach: float = 3.0) -> np.ndarray:
    """Stand-in for a typical automatic mesher: refine near holes and notches by `ratio`,
    blending back to the base size `reach` radii away. Ignores the load entirely."""
    logh = np.zeros((NY, NX))
    for c in prob.cuts:
        d = np.clip((np.hypot(GX - c.cx, GY - c.cy) - c.r) / (reach * c.r), 0, 1)
        logh = np.minimum(logh, -math.log(ratio) * (1 - d))
    return normalize(logh, domain_mask(prob))


def field_from_elements(prob: Problem, p: np.ndarray, t: np.ndarray, logh_elem: np.ndarray,
                        smooth: float = 1.0, max_ratio: float = 40.0) -> np.ndarray:
    """Turn per-element target sizes into a smooth relative grid field."""
    centroids = p[t].mean(axis=1)
    pts = (GX.ravel(), GY.ravel())
    g = griddata(centroids, logh_elem, pts, method="linear")
    near = griddata(centroids, logh_elem, pts, method="nearest")
    g = np.where(np.isnan(g), near, g).reshape(NY, NX)
    g = gaussian_filter(g, smooth)
    mask = domain_mask(prob)
    g = normalize(g, mask)
    lo = np.quantile(g[mask], 0.002)
    return np.clip(g, lo, lo + math.log(max_ratio))
