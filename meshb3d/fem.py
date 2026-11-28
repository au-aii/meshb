"""P1 tetrahedra, 3D linear elasticity. Assembly and solve with scikit-fem; stresses, ZZ recovery
and the error indicator in NumPy (same recipe as the 2D meshb.fem).

Boundary conditions: the left face (x = 0) is clamped, the right face (x = W) carries a uniform
traction t = Problem3D.traction. Material: E = 1, nu = 0.3.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import cg, spsolve
from skfem import Basis, ElementTetP1, ElementVector, FacetBasis, LinearForm, MeshTet, condense
from skfem.models.elasticity import lame_parameters, linear_elasticity

from .geometry import W, Problem3D, near_features3d

E, NU = 1.0, 0.3
LAM, MU = lame_parameters(E, NU)
TOL = 1e-7


@dataclass(frozen=True)
class SolverConfig3D:
    method: str = "direct"
    rtol: float = 1e-9
    maxiter: int = 1000

    def __post_init__(self):
        if self.method not in ("direct", "amg_cg"):
            raise ValueError("method must be direct or amg_cg")
        if not math.isfinite(self.rtol) or not 0 < self.rtol < 1:
            raise ValueError("rtol must be finite and between zero and one")
        if isinstance(self.maxiter, bool) or not isinstance(self.maxiter, int) or self.maxiter < 1:
            raise ValueError("maxiter must be a positive integer")


@dataclass
class SolverStats3D:
    method: str
    n_dofs: int
    n_free_dofs: int
    iterations: int
    relative_residual: float
    assembly_seconds: float
    preconditioner_seconds: float
    solve_seconds: float
    postprocess_seconds: float
    total_seconds: float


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
    solver_stats: SolverStats3D | None = None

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


def solve3d(prob: Problem3D, p: np.ndarray, t: np.ndarray, *,
            solver: SolverConfig3D | None = None) -> Solution3D:
    config = solver or SolverConfig3D()
    started = perf_counter()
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
    A, b, uvec, free = condense(K, f, D=clamp)
    assembly_seconds = perf_counter() - started
    iterations = 0
    preconditioner_seconds = 0.0
    M = None
    if config.method == "amg_cg":
        import pyamg

        t0 = perf_counter()
        # Elasticity needs translations and rotations, restricted to the free DOFs.
        xyz = m.p.T - m.p.T.mean(axis=0)
        modes = np.zeros((basis.N, 6))
        for axis in range(3):
            modes[basis.nodal_dofs[axis], axis] = 1.0
            rotation = np.cross(np.eye(3)[axis], xyz)
            for component in range(3):
                modes[basis.nodal_dofs[component], 3 + axis] = rotation[:, component]
        candidates = modes[free]
        candidates /= np.linalg.norm(candidates, axis=0)
        hierarchy = pyamg.smoothed_aggregation_solver(A.tocsr(), B=candidates, symmetry="symmetric")
        M = hierarchy.aspreconditioner(cycle="V")
        preconditioner_seconds = perf_counter() - t0

    t0 = perf_counter()
    if config.method == "direct":
        ufree = spsolve(A, b)
        info = 0
    else:
        def count_iteration(_):
            nonlocal iterations
            iterations += 1

        ufree, info = cg(A, b, M=M, rtol=config.rtol, atol=0.0,
                         maxiter=config.maxiter, callback=count_iteration)
    solve_seconds = perf_counter() - t0
    norm_b = np.linalg.norm(b)
    residual = float(np.linalg.norm(b - A @ ufree) / norm_b) if norm_b else float(np.linalg.norm(A @ ufree))
    if info != 0 or not np.isfinite(ufree).all() or not math.isfinite(residual) or residual > max(10 * config.rtol, 1e-12):
        raise RuntimeError(f"{config.method} failed to converge: info={info}, iterations={iterations}, relative residual={residual:.3e}")
    uvec[free] = ufree
    post_started = perf_counter()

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
                      vol=vol,
                      solver_stats=SolverStats3D(
                          method=config.method, n_dofs=int(basis.N), n_free_dofs=len(free),
                          iterations=iterations, relative_residual=residual,
                          assembly_seconds=assembly_seconds, preconditioner_seconds=preconditioner_seconds,
                          solve_seconds=solve_seconds, postprocess_seconds=perf_counter() - post_started,
                          total_seconds=perf_counter() - started))
