"""P1 tetrahedra, 3D linear elasticity. Assembly and solve with scikit-fem; stresses, ZZ recovery
and the error indicator in NumPy (same recipe as the 2D meshb.fem).

Boundary conditions: the left face (x = 0) is clamped, the right face (x = W) carries a uniform
traction t = Problem3D.traction. Material: E = 1, nu = 0.3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skfem import Basis, ElementTetP1, ElementVector, FacetBasis, LinearForm, MeshTet, condense, solve as sk_solve
from skfem.models.elasticity import lame_parameters, linear_elasticity

from .geometry import W, Problem3D, near_features3d

E, NU = 1.0, 0.3
LAM, MU = lame_parameters(E, NU)
TOL = 1e-7


@dataclass
class Solution3D:
    p: np.ndarray  # (n, 3)
    t: np.ndarray  # (m, 4)
    u: np.ndarray  # (n, 3)
    sigma: np.ndarray  # (m, 3, 3) element stress
    sigma_nodal: np.ndarray  # (n, 3, 3) ZZ-recovered nodal stress
    energy: float  # strain energy 0.5 f.u
    eta: np.ndarray  # (m,) ZZ error indicator per element (energy norm)
    qoi: float  # peak recovered von Mises stress near holes / notches
    vol: np.ndarray  # (m,) element volumes

    @property
    def n_elem(self) -> int:
        return int(self.t.shape[0])


def von_mises3d(s: np.ndarray) -> np.ndarray:
    dev = s - np.trace(s, axis1=-2, axis2=-1)[..., None, None] / 3 * np.eye(3)
    return np.sqrt(1.5 * np.einsum("...ij,...ij->...", dev, dev))


def compliance_energy(s: np.ndarray) -> np.ndarray:
    """s : C^-1 : s for isotropic C (twice the complementary energy density)."""
    tr = np.trace(s, axis1=-2, axis2=-1)
    return (1 + NU) / E * np.einsum("...ij,...ij->...", s, s) - NU / E * tr**2


def shape_gradients(p: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of the 4 barycentric functions per tet (m, 4, 3) and volumes (m,)."""
    x = p[t]  # (m, 4, 3)
    M = x[:, 1:] - x[:, :1]  # (m, 3, 3), rows are edge vectors
    G = np.linalg.inv(M).transpose(0, 2, 1)  # rows: grad of lambda_1..3
    g0 = -G.sum(axis=1, keepdims=True)
    vol = np.abs(np.linalg.det(M)) / 6
    return np.concatenate([g0, G], axis=1), vol


def solve3d(prob: Problem3D, p: np.ndarray, t: np.ndarray) -> Solution3D:
    m = MeshTet(p.T.copy(), t.T.copy())
    e = ElementVector(ElementTetP1())
    basis = Basis(m, e)
    K = linear_elasticity(LAM, MU).assemble(basis)
    tx, ty, tz = prob.traction

    @LinearForm
    def traction(v, w):
        return tx * v[0] + ty * v[1] + tz * v[2]

    right = m.facets_satisfying(lambda x: x[0] > W - TOL, boundaries_only=True)
    f = traction.assemble(FacetBasis(m, e, facets=right))
    clamp = basis.get_dofs(lambda x: x[0] < TOL)
    uvec = sk_solve(*condense(K, f, D=clamp))

    pts, tets = m.p.T, m.t.T  # skfem may reorder; use its arrays from here on
    u = uvec[basis.nodal_dofs].T  # (n, 3)
    grads, vol = shape_gradients(pts, tets)
    gradu = np.einsum("mai,maj->mij", u[tets], grads)  # du_i / dx_j
    eps = 0.5 * (gradu + gradu.transpose(0, 2, 1))
    sigma = LAM * np.trace(eps, axis1=1, axis2=2)[:, None, None] * np.eye(3) + 2 * MU * eps

    n = pts.shape[0]
    wsum = np.zeros(n)
    s_nodal = np.zeros((n, 3, 3))
    for k in range(4):
        np.add.at(wsum, tets[:, k], vol)
        np.add.at(s_nodal, tets[:, k], vol[:, None, None] * sigma)
    s_nodal /= wsum[:, None, None]
    diff = s_nodal[tets] - sigma[:, None]  # (m, 4, 3, 3)
    eta2 = vol / 4 * compliance_energy(diff).sum(axis=1)

    vm = von_mises3d(s_nodal)
    region = near_features3d(prob, pts[:, 0], pts[:, 1], pts[:, 2])
    return Solution3D(p=pts, t=tets, u=u, sigma=sigma, sigma_nodal=s_nodal, energy=0.5 * float(f @ uvec),
                      eta=np.sqrt(np.maximum(eta2, 0)), qoi=float(vm[region].max()) if region.any() else float("nan"),
                      vol=vol)
