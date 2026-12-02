"""Single-thread timing study of twelve load directions on the same P1 rod."""

import argparse
import hashlib
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import gmsh
import numpy as np
import scipy
import skfem
from scipy.sparse.linalg import SuperLU, splu
from skfem import Basis, ElementTetP1, ElementVector, MeshTet
from skfem.models.elasticity import linear_elasticity

from rod_solver import FORCE_N, LAM, MU, _bore_wall, _element_geometry
from rod_study import CAD, budget_mesh


OUT = Path(__file__).resolve().parents[1] / "runs" / "rod_sweep"
ANGLES = tuple(range(0, 180, 15))
METHODS = ("reuse_factor", "superposition", "full_rebuild")
TOL = 1e-6


def directions(angles):
    theta = np.deg2rad(angles)
    return np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))


@dataclass
class System:
    factor: SuperLU
    free: np.ndarray
    weights: np.ndarray
    grads: np.ndarray
    volumes: np.ndarray
    web: np.ndarray

    def displacements(self, vectors):
        # One dense multi-RHS triangular solve for all requested directions.
        nodal_load = (FORCE_N * self.weights[:, None, None]) * vectors.T[None, :, :]
        rhs = nodal_load.reshape(-1, len(vectors))[self.free]
        free_u = self.factor.solve(np.asfortranarray(rhs))
        u = np.zeros((len(vectors), 3 * len(self.weights)))
        u[:, self.free] = free_u.T
        return u.reshape(len(vectors), -1, 3)


def prepare(p, t):
    grads, volumes, _ = _element_geometry(p, t)
    x = p[:, 0][t].mean(axis=1)
    web = (x >= 30.0) & (x <= 105.0)
    m = MeshTet(p.T.copy(), t.T.copy(), sort_t=False)
    boundary = m.facets[:, m.boundary_facets()].T
    small, areas = _bore_wall(p, boundary, 0.0, 14.0)
    big, _ = _bore_wall(p, boundary, 145.0, 27.0)
    weights = np.bincount(small.ravel(), np.repeat(areas / 3, 3), minlength=len(p)) / areas.sum()
    free_nodes = np.ones(len(p), dtype=bool)
    free_nodes[np.unique(big)] = False
    free = np.flatnonzero(np.repeat(free_nodes, 3))
    quad = (np.full((3, 1), 0.25), np.array([1 / 6]))
    basis = Basis(m, ElementVector(ElementTetP1()), quadrature=quad)
    stiffness = linear_elasticity(LAM, MU).assemble(basis)
    factor = splu(stiffness[free][:, free].tocsc(), permc_spec="COLAMD")
    return System(factor, free, weights, grads, volumes, web)


@dataclass
class Fields:
    u: np.ndarray
    strain: np.ndarray
    vm: np.ndarray
    metrics: dict


def recover(system, t, u, direction):
    grad_u = np.einsum("eai,eaj->eij", u[t], system.grads)
    strain = 0.5 * (grad_u + grad_u.swapaxes(1, 2))
    trace = np.trace(strain, axis1=1, axis2=2)
    dev = 2 * MU * (strain - (trace / 3)[:, None, None] * np.eye(3))
    vm = np.sqrt(1.5 * np.einsum("eij,eij->e", dev, dev))
    web_vm = vm[system.web]
    order = np.argsort(web_vm)
    cdf = np.cumsum(system.volumes[system.web][order])
    p95 = web_vm[order[np.searchsorted(cdf, 0.95 * cdf[-1])]]
    metrics = dict(displacement_mm=float(system.weights @ (u @ direction)),
                   web_p95_mpa=float(p95), peak_mpa=float(vm.max()))
    return Fields(u, strain, vm, metrics)


def run_workflow(method):
    start = perf_counter()
    p, t, trials = budget_mesh("uniform", 12000)
    mesh_done = perf_counter()
    vectors = directions(ANGLES)
    if method != "full_rebuild":
        system = prepare(p, t)
    if method == "superposition":
        ux, uy = system.displacements(np.eye(3)[:2])
    query_start = perf_counter()
    if method == "reuse_factor":
        responses = system.displacements(vectors)
    fields = []
    for i, direction in enumerate(vectors):
        if method == "full_rebuild":
            system = prepare(p, t)
            u = system.displacements(direction[None])[0]
        elif method == "superposition":
            u = direction[0] * ux + direction[1] * uy
        else:
            u = responses[i]
        fields.append(recover(system, t, u, direction))
        if method == "full_rebuild":
            del system
    end = perf_counter()

    digest = hashlib.sha256()
    for array in (p, t):
        digest.update(np.ascontiguousarray(array).tobytes())
    record = dict(mesh_sha256=digest.hexdigest(), nodes=len(p), tets=len(t),
                  calibration=trials, mesh_s=mesh_done-start,
                  preprocessing_s=query_start-start, queries_s=end-query_start,
                  total_s=end-start, loads=[dict(angle=angle, **f.metrics)
                                            for angle, f in zip(ANGLES, fields)])
    return record, fields


def relative_error(value, reference):
    scale = np.max(np.abs(reference))
    diff = np.max(np.abs(value - reference))
    if not np.isfinite(scale) or not np.isfinite(diff):
        raise ValueError("Non-finite field or metric")
    return float(diff / scale) if scale else (0.0 if diff == 0 else None)


def check_loads(fields, reference):
    checks = []
    for angle, current, target in zip(ANGLES, fields, reference, strict=True):
        errors = {key: relative_error(value, target.metrics[key])
                  for key, value in current.metrics.items()}
        for key in ("u", "strain", "vm"):
            errors[key] = relative_error(getattr(current, key), getattr(target, key))
        ok = all(e is not None and e <= TOL for e in errors.values())
        checks.append(dict(angle=angle, relative_errors=errors, passed=ok))
    return checks


def run_round(index):
    order = METHODS[index:] + METHODS[:index]
    records, fields = {}, {}
    for method in order:
        print(f"Round {index+1}: {method}", flush=True)
        records[method], fields[method] = run_workflow(method)
    hashes = {r["mesh_sha256"] for r in records.values()}
    mesh_matches = len(hashes) == 1
    checks = {}
    if mesh_matches:
        checks = {m: check_loads(fields[m], fields["reuse_factor"])
                  for m in ("superposition", "full_rebuild")}
    passed = mesh_matches and all(c["passed"] for rows in checks.values() for c in rows)
    return dict(order=order, workflows=records, same_mesh=mesh_matches, checks=checks,
                equivalence_passed=passed)


def summarize(rounds):
    timings = [row["workflows"] for row in rounds]
    same_mesh = len({r["mesh_sha256"] for methods in timings for r in methods.values()}) == 1
    valid = all(r["equivalence_passed"] for r in rounds) and same_mesh
    speedup = {}
    for method in ("reuse_factor", "full_rebuild"):
        ratios = [r[method]["total_s"] / r["superposition"]["total_s"] for r in timings]
        query_ratios = [r[method]["queries_s"] / r["superposition"]["queries_s"] for r in timings]
        speedup[method] = dict(paired_total_ratios=ratios, median_total_ratio=median(ratios),
                               median_query_ratio=median(query_ratios))
    primary = speedup["reuse_factor"]["median_total_ratio"]
    return dict(equivalence_passed=valid, same_mesh_across_rounds=same_mesh, speedup=speedup,
                observed_2x=(primary >= 2.0) if valid else None, ai_trained=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute the preregistered timing study")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    dest = OUT / "results.json"
    protocol = OUT / "protocol.md"
    scripts = Path(__file__).parent
    inputs = [protocol, Path(__file__), CAD, *(scripts / name for name in
              ("rod_solver.py", "rod_study.py", "rod_mesh.py", "rod_adapt.py"))]
    study = dict(sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                 python=platform.python_version(), platform=platform.platform(),
                 versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                               gmsh=gmsh.__version__, skfem=skfem.__version__),
                 threads=1, rounds=[])
    with dest.open("x", encoding="utf-8") as stream:
        try:
            for index in range(len(METHODS)):
                study["rounds"].append(run_round(index))
            study["summary"] = summarize(study["rounds"])
        except Exception as exc:
            study["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            json.dump(study, stream, allow_nan=False, indent=2)
            stream.write("\n")
    summary = study["summary"]
    if not summary["equivalence_passed"]:
        raise SystemExit("Equivalence or mesh identity failed; see results.json")
    speedup = summary["speedup"]["reuse_factor"]["median_total_ratio"]
    print(f"Superposition total speedup vs reused factor: {speedup:.4f}x; "
          f"2x observed: {summary['observed_2x']}; no AI trained.")


if __name__ == "__main__":
    main()
