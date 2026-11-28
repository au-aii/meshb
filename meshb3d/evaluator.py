"""3D evaluator: mesh at a fixed tetrahedron budget, solve once, compare with the reference.
Same definitions as meshb.evaluator (energy-norm error from the energy difference, peak
von Mises near holes / notches), with the AMR update written for 3D P1 elements.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .fem import Solution3D, SolverConfig3D, solve3d
from .geometry import Problem3D, near_features3d
from .sizing import field_from_elements3d, mesh_at_budget3d, uniform_field3d


@dataclass
class Score3D:
    n_elem: int
    energy_err: float  # sqrt(|U_ref - U_h| / U_ref)
    qoi_err: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Reference3D:
    energy: float
    qoi: float
    n_elem: int


def run3d(prob: Problem3D, rel_logh: np.ndarray, budget: int, *, solver: SolverConfig3D | None = None) -> Solution3D:
    p, t = mesh_at_budget3d(prob, rel_logh, budget)
    return solve3d(prob, p, t, solver=solver)


def score3d(sol: Solution3D, ref: Reference3D) -> Score3D:
    return Score3D(n_elem=sol.n_elem, energy_err=math.sqrt(abs(ref.energy - sol.energy) / ref.energy),
                   qoi_err=abs(sol.qoi - ref.qoi) / ref.qoi)


def amr3d(prob: Problem3D, budget: int, iters: int = 6, start: np.ndarray | None = None, feature_weight: float = 0.0,
          *, solver: SolverConfig3D | None = None):
    """Fixed-budget AMR for P1 tets. eta_K^2 ~ h^5 g, and minimising sum h^2 g at a fixed count
    (sum h^-3) gives h ∝ g^(-1/5), i.e. h_new ∝ h_old * eta_K^(-2/5); a feature weight w_K adds w_K^(-1/5)."""
    rel = uniform_field3d(prob) if start is None else start
    sol = run3d(prob, rel, budget, solver=solver)
    for _ in range(iters):
        logh_old = np.log(6 * math.sqrt(2) * sol.vol) / 3
        logh_new = logh_old - 0.4 * np.log(sol.eta + 1e-30)
        if feature_weight > 0:
            c = sol.p[sol.t].mean(axis=1)
            w = 1.0 + feature_weight * near_features3d(prob, c[:, 0], c[:, 1], c[:, 2])
            logh_new = logh_new - 0.2 * np.log(w)
        rel = field_from_elements3d(prob, sol.p, sol.t, logh_new)
        sol = run3d(prob, rel, budget, solver=solver)
    return rel, sol


def reference3d(prob: Problem3D, teacher_rel: np.ndarray, budget: int,
                *, solver: SolverConfig3D | None = None) -> Reference3D:
    _, sol = amr3d(prob, budget, iters=1, start=teacher_rel, solver=solver)
    return Reference3D(energy=sol.energy, qoi=sol.qoi, n_elem=sol.n_elem)
