"""Sensitivity of the DeepJEB++ held-out public-node peaks to FE order and resolution."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deepjeb_fem import EDGES, solve_elastic
from deepjeb_mesh import refine_budget, split_surface
from deepjeb_transfer import save_json


CASE = "039-069-diag_xz_mm_IS00"
WRENCHES = {"ver": [0, 0, 35600, 0, 0, 0], "hor": [-37800, 0, 0, 0, 0, 0]}


def elevate(points, tets, fixed, clamp_faces):
    n = len(points)
    sorted_edges = np.sort(tets[:, EDGES], axis=2)
    keys = sorted_edges[:, :, 0] * np.int64(n) + sorted_edges[:, :, 1]
    unique, inverse = np.unique(keys, return_inverse=True)
    a, b = np.divmod(unique, n)
    clamp_edges = np.sort(clamp_faces[:, [[0, 1], [0, 2], [1, 2]]], axis=2)
    clamp_keys = np.unique(clamp_edges[:, :, 0] * np.int64(n) + clamp_edges[:, :, 1])
    idx = np.searchsorted(unique, clamp_keys)
    if not np.array_equal(unique[idx], clamp_keys):
        raise ValueError("Clamped face edge missing from solid.")
    return (np.vstack((points, (points[a] + points[b]) / 2)),
            np.column_stack((tets, n + inverse.reshape(-1, 6))),
            np.union1d(fixed, n + idx))


def score(points, tets, fixed, fixed_faces, model, load, public):
    p, t, clamp = elevate(points, tets, fixed, fixed_faces)
    weights = np.zeros((len(model.loaded), 3, 6))
    weights[:, :, :3] = np.eye(3) / len(model.loaded)
    sol = solve_elastic(p, t, clamp, model.loaded, weights, model, load, method="pardiso")
    vm = sol.nodal_vm[:model.nsurface]
    disp = np.linalg.norm(sol.displacement[:model.nsurface], axis=1)
    i, j = int(vm.argmax()), int(public[0].argmax())
    rec = dict(cells=len(t), nodes=len(p), stress_MPa=float(vm[i]),
               peak_node=i, peak_xyz_mm=p[i].tolist(), displacement_mm=float(disp.max()),
               stress_p95_MPa=float(np.percentile(vm, 95)),
               released_stress_MPa=float(public[0][j]), released_displacement_mm=float(public[1].max()),
               released_peak_distance_mm=float(np.linalg.norm(p[i]-p[j])),
               residual=sol.metrics["free_residual_rel"], solver="PARDISO SPD",
               force_balance_rel=sol.metrics["force_balance_rel"],
               moment_balance_rel=sol.metrics["moment_balance_rel"])
    if max(rec[k] for k in ("residual","force_balance_rel","moment_balance_rel")) > 1e-7:
        raise ValueError("Independent high-order solve did not meet equilibrium tolerance.")
    print(load, len(t), "quadratic elements solved", flush=True)
    return rec, sol.nodal_vm[t].max(axis=1)


def run(data, out):
    with np.load(out / "test_mesh.npz") as mesh:
        p, t, clamp, loaded = (mesh[k] for k in ("points", "tets", "fixed", "loaded"))
        ns = int(mesh["original_surface_count"])
    with np.load(data / "3_fea_fields" / f"{CASE}.npz") as fields:
        if not np.array_equal(fields["surface_points"], p[:ns]):
            raise ValueError("Mismatched surface-point order.")
        faces = fields["surface_faces"]
        clamp_faces = faces[np.isin(faces, clamp).all(axis=1)]
        public = {load: (fields[load+"_vm"], np.linalg.norm(fields[load+"_U"], axis=1))
                  for load in WRENCHES}
    model = SimpleNamespace(young=113800., nu=.342, center=p[loaded].mean(axis=0),
                            loaded=loaded, nsurface=ns,
                            wrenches={k: np.array(v) for k, v in WRENCHES.items()})
    results = {}
    for load in WRENCHES:
        base, marks = score(p, t, clamp, clamp_faces, model, load, public[load])
        pp, tt, _, edges = refine_budget(p, t, marks, round(1.25 * len(t)))
        fine_faces, _ = split_surface(clamp_faces, len(p), edges)
        fine, _ = score(pp, tt, np.union1d(clamp, fine_faces), fine_faces, model, load, public[load])
        stress_shift = 100 * abs(base["stress_MPa"]/fine["stress_MPa"] - 1)
        disp_shift = 100 * abs(base["displacement_mm"]/fine["displacement_mm"] - 1)
        distance = float(np.linalg.norm(np.subtract(base["peak_xyz_mm"], fine["peak_xyz_mm"])))
        results[load] = dict(base=base, refined=fine, stress_shift_pct=stress_shift,
                             displacement_shift_pct=disp_shift, peak_shift_mm=distance,
                             stable_at_two_levels=bool(stress_shift <= 5 and disp_shift <= 1 and distance <= 2))
        save_json(out / "order_sensitivity.json", dict(part=CASE, loads=results))
        print(load, stress_shift, disp_shift, distance, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.data, args.out)
