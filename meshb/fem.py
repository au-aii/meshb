"""Linear-triangle (P1) plane-stress elasticity, written out in NumPy so every step is visible.

Boundary conditions: the left edge (x = 0) is clamped, the right edge (x = W)
carries a uniform traction t = (cos a, sin a). Material: E = 1, nu = 0.3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import W, Problem, near_features

E, NU = 1.0, 0.3
D = E / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
D_INV = np.linalg.inv(D)
TOL = 1e-7


@dataclass
class Solution:
    p: np.ndarray
    t: np.ndarray
    u: np.ndarray  # (n, 2)
    sigma: np.ndarray  # (m, 3) element stress (sxx, syy, sxy)
    sigma_nodal: np.ndarray  # (n, 3) ZZ-recovered nodal stress
    energy: float  # strain energy 0.5 f.u
    eta: np.ndarray  # (m,) ZZ error indicator per element (energy norm)
    qoi: float  # peak recovered von Mises stress near holes / notches

    @property
    def n_elem(self) -> int:
        return int(self.t.shape[0])


def von_mises(s: np.ndarray) -> np.ndarray:
    sx, sy, txy = s[..., 0], s[..., 1], s[..., 2]
    return np.sqrt(sx**2 - sx * sy + sy**2 + 3 * txy**2)


def _b_matrices(p: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = p[t, 0], p[t, 1]  # (m, 3)
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    m = t.shape[0]
    B = np.zeros((m, 3, 6))
    B[:, 0, 0::2] = b
    B[:, 1, 1::2] = c
    B[:, 2, 0::2] = c
    B[:, 2, 1::2] = b
    B /= (2 * area)[:, None, None]
    return B, area


def boundary_edges(t: np.ndarray) -> np.ndarray:
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return uniq[counts == 1]


def solve(prob: Problem, p: np.ndarray, t: np.ndarray) -> Solution:
    edges = boundary_edges(t)
    loaded = edges[(p[edges[:, 0], 0] > W - TOL) & (p[edges[:, 1], 0] > W - TOL)]
    fixed_nodes = np.where(p[:, 0] < TOL)[0]
    region = near_features(prob, p[:, 0], p[:, 1])
    return solve_boundaries(p, t, fixed_nodes, loaded, prob.traction, region)


def solve_boundaries(p, t, fixed_nodes, loaded, traction, region) -> Solution:
    """Solve the same unit-modulus, unit-thickness material on explicit boundary facets."""
    if len(fixed_nodes) < 2 or not len(loaded) or not np.any(region):
        raise ValueError("A clamped edge, a loaded edge and a stress sampling region are required")
    n, m = p.shape[0], t.shape[0]
    B, area = _b_matrices(p, t)
    if np.any(area <= 0):
        t = t.copy()
        flip = area < 0
        t[flip] = t[flip][:, [0, 2, 1]]
        B, area = _b_matrices(p, t)
    Ke = area[:, None, None] * np.einsum("mji,jk,mkl->mil", B, D, B)  # (m, 6, 6)
    dofs = np.stack([2 * t, 2 * t + 1], axis=2).reshape(m, 6)
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    K = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(2 * n, 2 * n))

    f = np.zeros(2 * n)
    tx, ty = traction
    length = np.linalg.norm(p[loaded[:, 0]] - p[loaded[:, 1]], axis=1)
    for k in (0, 1):
        np.add.at(f, 2 * loaded[:, k], 0.5 * length * tx)
        np.add.at(f, 2 * loaded[:, k] + 1, 0.5 * length * ty)

    fixed = np.concatenate([2 * fixed_nodes, 2 * fixed_nodes + 1])
    free = np.setdiff1d(np.arange(2 * n), fixed)
    u = np.zeros(2 * n)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])

    sigma = np.einsum("ij,mjk,mk->mi", D, B, u[dofs])
    # ZZ recovery: area-weighted average of element stresses at each node
    w = np.zeros(n)
    s_nodal = np.zeros((n, 3))
    for k in range(3):
        np.add.at(w, t[:, k], area)
        np.add.at(s_nodal, t[:, k], area[:, None] * sigma)
    s_nodal /= w[:, None]
    # element error in the energy norm, vertex quadrature
    diff = s_nodal[t] - sigma[:, None, :]  # (m, 3, 3)
    eta2 = area / 3 * np.einsum("mvi,ij,mvj->m", diff, D_INV, diff)

    vm = von_mises(s_nodal)
    return Solution(
        p=p, t=t, u=u.reshape(n, 2), sigma=sigma, sigma_nodal=s_nodal,
        energy=0.5 * float(f @ u), eta=np.sqrt(eta2), qoi=float(vm[region].max()),
    )
