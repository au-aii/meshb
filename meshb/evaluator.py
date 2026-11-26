"""The evaluator: mesh at a fixed budget, solve once, compare with the reference.

It is also the teacher: adaptive refinement (AMR) driven by the ZZ indicator
produces the label size field, and a very fine AMR mesh produces the reference.
No human-made mesh appears anywhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .fem import Solution, solve
from .geometry import Problem, near_features
from .mesher import min_angle_deg
from .sizing import field_from_elements, mesh_at_budget, uniform_field


@dataclass
class Score:
    n_elem: int
    energy_err: float  # relative energy-norm error, sqrt(|U_ref - U_h| / U_ref)
    qoi_err: float  # relative error of the peak von Mises stress near holes / notches
    min_angle: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Reference:
    energy: float
    qoi: float
    n_elem: int


def run(prob: Problem, rel_logh: np.ndarray, budget: int) -> Solution:
    p, t, _ = mesh_at_budget(prob, rel_logh, budget)
    return solve(prob, p, t)


def score(sol: Solution, ref: Reference) -> Score:
    return Score(
        n_elem=sol.n_elem,
        energy_err=math.sqrt(abs(ref.energy - sol.energy) / ref.energy),
        qoi_err=abs(sol.qoi - ref.qoi) / ref.qoi,
        min_angle=min_angle_deg(sol.p, sol.t),
    )


def amr(prob: Problem, budget: int, iters: int = 6, start: np.ndarray | None = None, feature_weight: float = 0.0):
    """Fixed-budget adaptive refinement. For P1 elements the optimal size satisfies
    h_new ∝ h_old * eta_K^(-1/2); the budget rescaling sets the constant.
    feature_weight > 0 minimises sum w_K eta_K^2 instead, with w_K = 1 + feature_weight near
    holes / notches (the peak-stress region): h_new ∝ h_old * w_K^(-1/4) * eta_K^(-1/2).
    Returns (relative log-size field, final solution)."""
    rel = uniform_field(prob) if start is None else start
    sol = run(prob, rel, budget)
    for _ in range(iters):
        a = sol.p[sol.t[:, 1]] - sol.p[sol.t[:, 0]]
        b = sol.p[sol.t[:, 2]] - sol.p[sol.t[:, 0]]
        area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        logh_old = 0.5 * np.log(area * 4 / math.sqrt(3))
        logh_new = logh_old - 0.5 * np.log(sol.eta + 1e-30)
        if feature_weight > 0:
            c = sol.p[sol.t].mean(axis=1)
            w = 1.0 + feature_weight * near_features(prob, c[:, 0], c[:, 1])
            logh_new = logh_new - 0.25 * np.log(w)
        rel = field_from_elements(prob, sol.p, sol.t, logh_new)
        sol = run(prob, rel, budget)
    return rel, sol


def reference(prob: Problem, teacher_rel: np.ndarray, budget: int = 40000) -> Reference:
    """Very fine adaptive mesh: start from the teacher's shape, one more AMR step at high budget."""
    _, sol = amr(prob, budget, iters=1, start=teacher_rel)
    return Reference(energy=sol.energy, qoi=sol.qoi, n_elem=sol.n_elem)


def gap_closed(e_uniform: float, e_method: float, e_amr: float) -> float:
    return (e_uniform - e_method) / (e_uniform - e_amr)
