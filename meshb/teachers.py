"""Teachers that try to beat AMR (E10). The evaluator and the reference are untouched.

oracle_field: AMR moves towards a mesh where every element carries the same error, estimating
  the error from a coarse solution. Here the same equidistribution law is applied to the fine
  reference solution directly: for P1 elements the local energy error is ~ h^2 |grad sigma|^2 per
  unit area, and minimising the total at a fixed element count gives h ∝ (w * g)^(-1/4),
  with g = |grad sigma|^2 in the energy (D^-1) metric.

search_field: start from a teacher field and improve it against the evaluator itself with a
  (1+1) evolution strategy over a coarse correction grid. Uses the reference, so it is an
  upper-bound check of how far a field can beat AMR, not something a model sees at test time.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import zoom

from .evaluator import Reference, run, score
from .fem import D_INV, Solution
from .geometry import Problem, near_features
from .sizing import NX, NY, field_from_elements


def stress_gradient_energy(sol: Solution) -> np.ndarray:
    """Per element |grad sigma|^2 in the D^-1 metric, from the P1 interpolant of the recovered nodal stress."""
    p, t, s = sol.p, sol.t, sol.sigma_nodal
    x, y = p[t, 0], p[t, 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
    two_a = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    sv = s[t]  # (m, 3 vertices, 3 components)
    gx = np.einsum("mv,mvi->mi", b, sv) / two_a[:, None]
    gy = np.einsum("mv,mvi->mi", c, sv) / two_a[:, None]
    return np.einsum("mi,ij,mj->m", gx, D_INV, gx) + np.einsum("mi,ij,mj->m", gy, D_INV, gy)


def oracle_field(prob: Problem, fine: Solution, feature_weight: float = 0.0) -> np.ndarray:
    g = stress_gradient_energy(fine)
    g = np.maximum(g, np.quantile(g, 0.01) + 1e-30)
    if feature_weight > 0:
        cen = fine.p[fine.t].mean(axis=1)
        g = g * (1.0 + feature_weight * near_features(prob, cen[:, 0], cen[:, 1]))
    return field_from_elements(prob, fine.p, fine.t, -0.25 * np.log(g))


BUDGET_FACTORS = (0.97, 1.0, 1.03)


def robust_score(prob: Problem, rel: np.ndarray, ref: Reference, budget: int) -> tuple[float, float]:
    """Mean (energy_err, qoi_err) over three nearby budgets, so a lucky mesh does not count."""
    es, qs = [], []
    for f in BUDGET_FACTORS:
        s = score(run(prob, rel, int(round(budget * f))), ref)
        es.append(s.energy_err)
        qs.append(s.qoi_err)
    return float(np.mean(es)), float(np.mean(qs))


def search_field(prob: Problem, ref: Reference, budget: int, start: np.ndarray, n_eval: int = 150,
                 coarse: tuple[int, int] = (6, 12), sigma0: float = 0.3, seed: int = 0):
    """Minimise max(e / e0, q / q0) over smooth corrections to `start`. Returns (field, history)."""
    rng = np.random.default_rng(seed)
    cy, cx = coarse

    def field(delta: np.ndarray) -> np.ndarray:
        return start + zoom(delta, (NY / cy, NX / cx), order=1)

    e0, q0 = robust_score(prob, start, ref, budget)
    best, best_j = np.zeros(coarse), 1.0
    sigma, hist = sigma0, [(e0, q0)]
    for _ in range(n_eval):
        cand = best + sigma * rng.standard_normal(coarse)
        e, q = robust_score(prob, field(cand), ref, budget)
        j = max(e / e0, q / q0)
        if j < best_j:
            best, best_j = cand, j
            sigma *= math.exp(1 / 3)
            hist.append((e, q))
        else:
            sigma *= math.exp(-1 / 12)
    return field(best), hist
