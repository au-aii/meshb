"""Independent ROD1 P2 reference. Run serially with --run after ROD1 timing."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import psutil
import pyamg
from scipy.sparse.linalg import cg
from skfem import Basis, Dofs, ElementTetP2, ElementVector, FacetBasis, LinearForm, MeshTet
from skfem.models.elasticity import linear_elasticity

from rod_mesh import mesh as generate_mesh
from rod_solver import FORCE_N, LAM, MU, _bore_wall, solve as solve_p1
from rod_study import CAD, budget_mesh


OUT = Path(__file__).resolve().parents[1] / "runs/rod_p2"
MEASURES = ("displacement_mm", "web_p95_mpa")
MAX_DOF = 140_000
CHUNK = 768


class ResourceLimit(RuntimeError):
    pass


def require_memory(gib):
    available = psutil.virtual_memory().available / 2**30
    if available < gib:
        raise ResourceLimit(f"Available {available:.2f} GiB, require {gib:g} GiB")


def uniform_mesh(budget):
    try:
        return budget_mesh("uniform", budget)
    except Exception as exc:
        if budget != 6000 or not any(s in str(exc) for s in ("PLC Error", "Unsatisfied mesh budget")):
            raise
        start = perf_counter()
        p, t = generate_mesh(CAD, 4.0, "uniform")
        return p, t, [dict(h=4.0, elements=len(t), seconds=perf_counter() - start,
                           fallback_reason=str(exc))]


def bore_facets(mesh, x, radius):
    boundary = mesh.boundary_facets()
    faces = mesh.facets[:, boundary].T
    marked, areas = _bore_wall(mesh.p.T, faces, x, radius)
    ids = {tuple(face): index for face, index in zip(faces, boundary)}
    return np.array([ids[tuple(face)] for face in marked]), areas


def surface_weights(mesh, scalar, small, areas):
    basis = FacetBasis(mesh, ElementTetP2(), facets=small, dofs=scalar, intorder=2,
                       disable_doflocs=True)
    weights = LinearForm(lambda v, w: v).assemble(basis)
    # Integrating a quadratic triangle gives zero at corners and area/3 per edge.
    exact = np.zeros(scalar.N)
    for edges in mesh.f2e[:, small]:
        np.add.at(exact, scalar.edge_dofs[0, edges], areas / 3)
    np.testing.assert_allclose(weights, exact, rtol=1e-11, atol=1e-12 * areas.sum())
    return weights / areas.sum()


def chunks(n):
    for start in range(0, n, CHUNK):
        yield np.arange(start, min(start + CHUNK, n))


def stiffness(mesh, scalar):
    element = ElementVector(ElementTetP2())
    vector = Dofs(mesh, element)
    for component in range(3):
        np.testing.assert_array_equal(vector.element_dofs[component::3],
                                      3 * scalar.element_dofs + component)
    form = linear_elasticity(LAM, MU)
    matrix = None
    for ids in chunks(mesh.nelements):
        require_memory(1.5)
        basis = Basis(mesh, element, elements=ids, dofs=vector, intorder=2, disable_doflocs=True)
        block = form.assemble(basis)
        matrix = block if matrix is None else matrix + block
    return matrix


def at_p2_nodes(mesh, scalar, values):
    lifted = np.empty((scalar.N, 3))
    lifted[scalar.nodal_dofs[0]] = values
    lifted[scalar.edge_dofs[0]] = (values[mesh.edges[0]] + values[mesh.edges[1]]) * 0.5
    return lifted


def preconditioner(matrix, coordinates):
    positions = coordinates - coordinates.mean(axis=0)
    modes = np.zeros((len(positions), 3, 6))
    modes[:, :, :3] = np.eye(3)
    for axis, unit in enumerate(np.eye(3)):
        modes[:, :, 3 + axis] = np.cross(unit, positions)
    modes = modes.reshape(-1, 6)
    modes /= np.linalg.norm(modes, axis=0)
    return pyamg.smoothed_aggregation_solver(matrix, B=modes, symmetry="symmetric").aspreconditioner()


def stress_integrals(mesh, scalar, u, web, order):
    values, weights = [], []
    energy = 0.0
    for ids in chunks(mesh.nelements):
        basis = Basis(mesh, ElementTetP2(), elements=ids, intorder=order,
                      dofs=scalar, disable_doflocs=True)
        if np.any(basis.dx <= 0):
            raise ValueError("Stress CDF requires positive quadrature weights")
        grad = np.stack([basis.interpolate(component).grad for component in u.T])
        strain = (grad + grad.swapaxes(0, 1)) * 0.5
        trace = np.trace(strain)
        energy += np.sum(basis.dx * (0.5 * LAM * trace**2 + MU * (strain**2).sum(axis=(0, 1))))
        for axis in range(3):
            strain[axis, axis] -= trace / 3
        vm = MU * np.sqrt(6 * (strain**2).sum(axis=(0, 1)))
        values.append(vm[web[ids]].ravel())
        weights.append(basis.dx[web[ids]].ravel())
    values, weights = np.concatenate(values), np.concatenate(weights)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Empty web or non-finite web stress")
    sort = np.argsort(values)
    cdf = np.cumsum(weights[sort])
    p95 = values[sort[np.searchsorted(cdf, 0.95 * cdf[-1])]]
    return float(energy), float(p95), float(weights.sum())


def solve_angle(mesh, scalar, matrix, reduced, pc, free_nodes, weights, web, angle, p1, u1):
    target = FORCE_N * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0.0])
    load = weights[:, None] * target
    rhs = load[free_nodes].ravel()
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    lift = at_p2_nodes(mesh, scalar, u1)
    u = np.zeros_like(load)
    solution, info = cg(reduced, rhs, x0=lift[free_nodes].ravel(), M=pc, rtol=1e-10,
                        atol=0.0, maxiter=1200, callback=count)
    if info:
        raise RuntimeError(f"P2 CG failed at {angle} degrees (info={info})")
    u[free_nodes] = solution.reshape(-1, 3)
    imbalance = (matrix @ u.ravel()).reshape(-1, 3) - load
    residual = np.linalg.norm(imbalance[free_nodes]) / np.linalg.norm(rhs)
    resultant = load.sum(axis=0)
    reaction = imbalance[~free_nodes].sum(axis=0)
    work = float(np.vdot(load, u))
    energy, p95, volume = stress_integrals(mesh, scalar, u, web, 5)
    _, p95_four, _ = stress_integrals(mesh, scalar, u, web, 2)
    diff = (u - lift).ravel()
    norm_sq = float(diff @ (matrix @ diff))
    if work <= 0 or energy <= 0:
        raise ValueError("Nonpositive work or strain energy")
    checks = {
        "target_error_n": (np.linalg.norm(resultant - target), 1e-7),
        "force_imbalance_n": (np.linalg.norm(reaction + resultant), 1e-3),
        "relative_residual": (residual, 1e-8),
        "energy_relative_error": (abs(2 * energy - work) / work, 1e-7),
        "nested_work_relative_error": (abs(work - p1["load_work_n_mm"] - norm_sq) / work, 1e-7),
    }
    for name, (value, limit) in checks.items():
        if not 0 <= value <= limit:
            raise ValueError(f"{angle} degrees: {name}={value:g} exceeds {limit:g}")
    np.testing.assert_allclose(volume, p1["web_volume_mm3"], rtol=1e-11)
    return dict(displacement_mm=work / FORCE_N, web_p95_mpa=p95,
                web_p95_four_point_mpa=p95_four, four_vs_fourteen_pct=100 * (p95_four / p95 - 1),
                web_volume_mm3=volume, load_work_n_mm=work, strain_energy_n_mm=energy,
                nested_difference_energy_norm_squared_n_mm=norm_sq, cg_iterations=iterations,
                traction_resultant_n=resultant.tolist(), reaction_resultant_n=reaction.tolist(),
                **{name: float(value) for name, (value, _) in checks.items()})


def comparisons(rows):
    lookup = {(r["budget"], r["angle"]): r for r in rows}
    intervals = []
    for (budget, angle), fine in sorted(lookup.items()):
        coarse = lookup.get((budget // 2, angle))
        if coarse is None:
            continue
        changes, gains = {}, {}
        for metric in MEASURES:
            changes[metric] = {k: 100 * (coarse[k][metric] / fine[k][metric] - 1)
                               for k in ("p1", "p2")}
            ref = fine["p2"][metric]
            base_error = 100 * abs(coarse["p1"][metric] / ref - 1)
            gains[metric] = dict(
                order_pp=base_error - abs(changes[metric]["p2"]),
                refinement_pp=base_error - 100 * abs(fine["p1"][metric] / ref - 1))
        intervals.append(dict(angle=angle, coarse_tets=coarse["p1"]["n_tets"],
                              fine_tets=fine["p1"]["n_tets"], coarse_over_fine_pct=changes,
                              p2_preliminary_agreement=all(abs(c["p2"]) <= 2 for c in changes.values()),
                              gain_vs_fine_p2=gains,
                              order_favored_for_both=all(g["order_pp"] > g["refinement_pp"]
                                                         for g in gains.values())))
    return intervals


def run_level(budget, angles, result, checkpoint):
    require_memory(5 if budget == 24000 else 3)
    p, t, trials = uniform_mesh(budget)
    mesh = MeshTet(p.T.copy(), t.T.copy(), sort_t=False)
    ndof = 3 * (mesh.nvertices + mesh.nedges)
    if ndof > MAX_DOF:
        raise ResourceLimit(f"{ndof} P2 DOFs exceeds {MAX_DOF}")
    scalar = Dofs(mesh, ElementTetP2())
    small, areas = bore_facets(mesh, 0.0, 14.0)
    big, big_areas = bore_facets(mesh, 145.0, 27.0)
    weights = surface_weights(mesh, scalar, small, areas)
    clamp = scalar.get_facet_dofs(big).all()
    clamp_vertices = np.unique(mesh.facets[:, big])
    clamp_edges = np.unique(mesh.f2e[:, big])
    np.testing.assert_array_equal(clamp, np.sort(np.r_[scalar.nodal_dofs[0, clamp_vertices],
                                                      scalar.edge_dofs[0, clamp_edges]]))
    free_nodes = np.ones(scalar.N, dtype=bool)
    free_nodes[clamp] = False
    free = np.flatnonzero(np.repeat(free_nodes, 3))
    xyz = at_p2_nodes(mesh, scalar, p)
    web_x = p[:, 0][t].mean(axis=1)
    web = (web_x >= 30) & (web_x <= 105)
    digest = hashlib.sha256(p.astype("<f8").tobytes() + t.astype("<i8").tobytes()).hexdigest()
    previous = result["levels"].get(str(budget))
    if previous and digest != previous["mesh_sha256"]:
        raise RuntimeError("Regenerated mesh differs from earlier angles at this budget")
    print(f"Preparing {len(t)} tetrahedra, {ndof} P2 DOFs", flush=True)
    start = perf_counter()
    matrix = stiffness(mesh, scalar)
    reduced = matrix[free][:, free].tobsr(blocksize=(3, 3))
    require_memory(2)
    pc = preconditioner(reduced, xyz[free_nodes])
    result["levels"][str(budget)] = dict(mesh_sha256=digest, mesh_trials=trials,
        n_tets=len(t), p1_dofs=3 * len(p), p2_dofs=int(ndof), p2_free_dofs=len(free),
        clamped_vertices=len(clamp_vertices), clamped_edge_midpoints=len(clamp_edges),
        small_bore_facets=len(small), big_bore_facets=len(big),
        small_bore_area_mm2=float(areas.sum()), big_bore_area_mm2=float(big_areas.sum()),
        assembly_and_preconditioner_seconds=perf_counter() - start)
    for angle in angles:
        require_memory(1.5)
        p1, u1 = solve_p1(p, t, angle, return_u=True)
        for key, expected in (("small_bore_facets", len(small)), ("big_bore_facets", len(big)),
                              ("clamped_nodes", len(clamp_vertices)),
                              ("small_bore_area_mm2", areas.sum()), ("big_bore_area_mm2", big_areas.sum())):
            np.testing.assert_allclose(p1[key], expected, rtol=1e-12)
        start = perf_counter()
        p2 = solve_angle(mesh, scalar, matrix, reduced, pc, free_nodes, weights, web, angle, p1, u1)
        p2["solve_and_postprocess_seconds"] = perf_counter() - start
        delta = {m: 100 * (p1[m] / p2[m] - 1) for m in MEASURES}
        result["cases"].append(dict(budget=budget, angle=angle, p1=p1, p2=p2, p1_over_p2_pct=delta))
        checkpoint()
        print(f"Verified {len(t)} tetrahedra, {angle} degrees", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="start the approved rod series")
    parser.add_argument("--through", type=int, choices=(6000, 12000, 24000), default=24000)
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    files = [Path(__file__), OUT / "protocol.md", CAD,
             *(Path(__file__).with_name(f) for f in ("rod_solver.py", "rod_mesh.py", "rod_study.py"))]
    sources = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    versions = {name: version(name) for name in ("numpy", "scipy", "scikit-fem", "pyamg", "gmsh")}
    path = OUT / "results.json"
    result = (json.loads(path.read_text(encoding="utf8")) if path.exists() else
              dict(sources=sources, versions=versions, levels={}, cases=[]))
    if result["sources"] != sources or result["versions"] != versions:
        raise RuntimeError("Existing results have different sources or dependency versions")

    def checkpoint():
        result["refinements"] = comparisons(result["cases"])
        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
        if peak is not None:
            result["peak_working_set_mib"] = max(result.get("peak_working_set_mib", 0), peak / 2**20)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(path)

    for budget in (6000, 12000, 24000):
        if budget > args.through:
            break
        done = {r["angle"] for r in result["cases"] if r["budget"] == budget}
        angles = [a for a in ((60,) if budget == 24000 else (0, 30, 60)) if a not in done]
        if angles:
            try:
                run_level(budget, angles, result, checkpoint)
            except (MemoryError, ResourceLimit) as exc:
                if budget != 24000:
                    raise
                result["optional_24k_skipped"] = f"{type(exc).__name__}: {exc}"
                checkpoint()
                print(result["optional_24k_skipped"], flush=True)
            else:
                if budget == 24000 and result.pop("optional_24k_skipped", None) is not None:
                    checkpoint()


if __name__ == "__main__":
    main()
