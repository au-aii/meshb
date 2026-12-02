"""Audit the released bracket geometry and two example refinement fields.

Run: python scripts/deepjeb_mesh_audit.py --data /path/to/deepjeb-cache
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from deepjeb_fem import base_mesh, boundary_data, derivatives, quadratic_mesh, read_deck
from deepjeb_mesh import cell_volumes, refine_budget, validate_refinement


REPO = Path(__file__).resolve().parents[1]


def quadratic_volume(x):
    # The isoparametric Jacobian determinant is cubic on each quadratic tetrahedron.
    barycentres = np.full((5, 4), 1 / 6)
    barycentres[0] = 1 / 4
    barycentres[1:] += np.eye(4) / 3
    integrated = np.zeros(len(x))
    sign = np.sign(np.linalg.det(x[:, 1:4] - x[:, :1]))
    for b, w in zip(barycentres, [-.8, .45, .45, .45, .45]):
        jac = (x - x[:, :1]).transpose(0, 2, 1) @ derivatives(10, b)
        det = sign * np.linalg.det(jac)
        if np.any(det <= 0):
            raise ValueError("Folded published quadratic element in volume quadrature.")
        integrated += w * det / 6
    return float(integrated.sum())


def check_load_transfer(p, deck, fixed, loaded, transfer, base_boundary, original_count, edges):
    coarse_fixed, coarse_loaded, coarse_transfer = base_boundary
    if not np.array_equal(fixed[fixed < original_count], coarse_fixed) or np.intersect1d(fixed, loaded).size:
        raise ValueError("The supports no longer agree with the original interface.")
    force = transfer.sum(axis=0)
    r = p[loaded, None, :] - deck.center
    moment = np.cross(r, transfer.transpose(0, 2, 1)).sum(axis=0).T
    wrench_residual = float(np.abs(np.vstack([force, moment]) - np.eye(6)).max())
    # Restrict all six force vectors by the transpose of midpoint interpolation.
    restricted = np.zeros((len(p), 3, 6))
    restricted[loaded] = transfer
    for i in reversed(range(len(edges))):
        a, b = edges[i]
        restricted[[a, b]] += restricted[original_count + i] / 2
    restricted[coarse_loaded] -= coarse_transfer
    work_residual = float(np.abs(restricted[:original_count]).max() / np.abs(coarse_transfer).max())
    if max(work_residual, wrench_residual) > 1e-8:
        raise ValueError("The remesh changed resultant wrench or original-space virtual work.")
    return dict(fixed_nodes=len(fixed), loaded_nodes=len(loaded),
                max_absolute_unit_wrench_residual=wrench_residual,
                max_relative_force_restriction_residual=work_residual)


def audit_design(data_dir, name, scalar):
    deck = read_deck(data_dir / "SolverDeck" / f"{name}.fem")
    p, t, ids = base_mesh(deck)
    qp, qt, _ = quadratic_mesh(deck)
    if (len(t), len(qp)) != (int(scalar["num_tets"]), int(scalar["num_nodes"])):
        raise ValueError(f"{name}: the solid does not match the published element and node counts.")
    reference_volume = float(scalar["volume(mm3)"])
    curved_volume = quadratic_volume(qp[qt])
    linear_volume = float(cell_volumes(p, t).sum())
    if abs(curved_volume / reference_volume - 1) > 1e-5:
        raise ValueError(f"{name}: the integrated quadratic volume differs from the published scalar.")
    result = dict(original_cells=len(t), original_corner_nodes=len(p), original_quadratic_nodes=len(qp),
                  published_volume_mm3=reference_volume, curved_volume_mm3=curved_volume,
                  linear_volume_mm3=linear_volume, relative_linear_volume_change=linear_volume/curved_volume-1,
                  allocations={})
    center_z = p[t, 2].mean(axis=1)
    fields = {"largest_cell": np.ones(len(t)), "height_weighted": np.exp((center_z-center_z.mean())/10)}
    coarse_boundary = boundary_data(deck, p, t, ids)
    target = round(len(t) * 1.25)
    for method, marks in fields.items():
        new_p, new_t, parent, edges = refine_budget(p, t, marks, target)
        qc = validate_refinement(p, t, new_p, new_t, parent, edges)
        if qc["original_boundary_faces"] != int(scalar["num_faces"]):
            raise ValueError(f"{name}: boundary face count differs from the published scalar.")
        fine_boundary = boundary_data(deck, new_p, new_t, ids, edges)
        qc.update(check_load_transfer(new_p, deck, *fine_boundary, coarse_boundary, len(p), edges))
        digest = hashlib.sha256()
        for array in (new_t, parent, edges):
            digest.update(np.ascontiguousarray(array, dtype="<i8").tobytes())
        qc.update(target_cells=target, cells=len(new_t), added_nodes=len(edges),
                  topology_sha256=digest.hexdigest())
        result["allocations"][method] = qc
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "runs/deepjeb/mesh_audit.json")
    args = parser.parse_args()
    manifest = json.loads((REPO / "runs/deepjeb_source/manifest.json").read_text(encoding="utf-8"))
    with (args.data / "Scalar/bracket_labels.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = {row["item_name"]: row for row in csv.DictReader(source)}
    result = dict(source_revision=manifest["revision"], length_units="mm", target_growth=1.25,
                  fields={"largest_cell": "constant indicator, ties favor larger tetrahedra",
                          "height_weighted": "exp((cell centroid z - mean centroid z) / 10 mm)"},
                  designs={})
    for name in manifest["design_ids"]:
        result["designs"][name] = audit_design(args.data, name, rows[name])
        print(f"{name}: geometry, boundary topology, wrench, virtual work passed", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
