"""DeepJEB++ two-part pilot. Requires numpy, scipy, pyamg and tetgen==0.8.4.

Run python scripts/deepjeb_pp_pilot.py --data /path/to/deepjeb-pp-cache.
"""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

# Keep this batch within one workstation core even with threaded BLAS builds.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import tetgen

from deepjeb_fem import DL, geometry, solve_elastic, von_mises
from deepjeb_mesh import boundary_faces, cell_volumes, refine_budget, split_surface, validate_refinement


TRAIN = "012-015-diag_xz_mm_IS02"
TEST = "039-069-diag_xz_mm_IS00"
LOADS = {"ver": [0., 0., 35600., 0., 0., 0.], "hor": [-37800., 0., 0., 0., 0., 0.]}
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "runs/deepjeb_pp/pilot"


def digest(*arrays):
    h = sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def surface_model(data, case):
    with np.load(data / "3_fea_fields" / f"{case}.npz") as fields:
        surface = fields["surface_points"].astype(float)
        triangles = fields["surface_faces"].astype(np.int32)
    with np.load(data / "2_boundary_conditions" / f"{case}.npz") as bc:
        fixed, loaded = np.sort(bc["bolt_idx"]), np.sort(bc["lug_idx"])
        if int(bc["n_surface"].item()) != len(surface):
            raise ValueError("BC and surface counts differ.")
    for ids in (fixed, loaded):
        if not len(ids) or len(np.unique(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(surface):
            raise ValueError("BC contains invalid node indices.")
    if np.intersect1d(fixed, loaded).size:
        raise ValueError("A loaded node is clamped.")
    edges = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, edge_counts = np.unique(edges, return_counts=True, axis=0)
    if np.any(edge_counts != 2):
        raise ValueError("Input surface is not watertight.")
    generator = tetgen.TetGen(surface, triangles)
    points, tets = generator.tetrahedralize(switches="pq1.2/10YQ")[:2]
    if not np.array_equal(points[:len(surface)], surface):
        raise ValueError("TetGen reordered or moved the public surface points.")
    actual = boundary_faces(tets)
    if not np.array_equal(actual, np.unique(np.sort(triangles, axis=1), axis=0)):
        raise ValueError("Reconstructed mesh fails the published surface-facet check.")
    x = surface[triangles] - surface.mean(axis=0)
    surface_volume = abs(np.einsum("ij,ij->", x[:, 0], np.cross(x[:, 1], x[:, 2]))/6)
    volumes = cell_volumes(points, tets)
    if volumes.min() <= 0 or abs(volumes.sum()/surface_volume-1) > 1e-8:
        raise ValueError("Tetrahedra do not fill the oriented surface volume.")
    quality = dict(surface_nodes=len(surface), surface_faces=len(triangles), nodes=len(points), cells=len(tets),
                   surface_volume_mm3=float(surface_volume), minimum_cell_volume_mm3=float(volumes.min()),
                   volume_mm3=float(volumes.sum()), tetgen_version=tetgen.__version__, switches="pq1.2/10YQ",
                   topology_sha256=digest(tets.astype("<i8")), fixed_nodes=len(fixed), loaded_nodes=len(loaded))
    fixed_faces = triangles[np.isin(triangles, fixed).all(axis=1)]
    return SimpleNamespace(points=points, tets=tets, surface=surface, fixed_faces=fixed_faces,
                           fixed=fixed, loaded=loaded, quality=quality)


def distance_features(model):
    centers = model.points[model.tets].mean(axis=1)
    return np.column_stack((centers,
                            cKDTree(model.points[model.fixed]).query(centers)[0],
                            cKDTree(model.points[model.loaded]).query(centers)[0]))


def scalar_recoveries(p, t, u, e, nu):
    mu, lam = e/(2*(1+nu)), e*nu/((1+nu)*(1-2*nu))
    value = np.empty(len(t))
    for start in range(0, len(t), 8192):
        sel = slice(start, start+8192)
        g, _ = geometry(p[t[sel]], DL)
        du = u[t[sel]].transpose(0, 2, 1) @ g
        sig = mu*(du+du.transpose(0, 2, 1)) + lam*np.trace(du, axis1=1, axis2=2)[:, None, None]*np.eye(3)
        value[sel] = von_mises(sig)
    volume = cell_volumes(p, t)
    for weights in (np.ones(len(t)), volume):
        total = np.bincount(t.ravel(), np.repeat(weights, 4), minlength=len(p))
        yield np.bincount(t.ravel(), np.repeat(weights*value, 4), minlength=len(p))/total


def stress_comparison(vm, ref, surface):
    i, j = int(np.argmax(vm)), int(np.argmax(ref))
    return dict(max_MPa=float(vm[i]), reference_max_MPa=float(ref[j]),
                peak_error=float(abs(vm[i]/ref[j]-1)), field_relative_l2=float(np.linalg.norm(vm-ref)/np.linalg.norm(ref)),
                peak_node=i, reference_peak_node=j, peak_distance_mm=float(np.linalg.norm(surface[i]-surface[j])))


def score(data, case, load, model, mesh, solution):
    with np.load(data/"3_fea_fields"/f"{case}.npz") as fields:
        u_ref, vm_ref = fields[load+"_U"].astype(float), fields[load+"_vm"].astype(float)
    n = len(model.surface)
    u = solution.displacement[:n]
    u_max = np.linalg.norm(u, axis=1).max()
    u_ref_max = np.linalg.norm(u_ref, axis=1).max()
    stress = stress_comparison(solution.nodal_vm[:n], vm_ref, model.surface)
    u_error = float(abs(u_max/u_ref_max-1))
    u_l2 = float(np.linalg.norm(u-u_ref)/np.linalg.norm(u_ref))
    out = dict(stress=stress, displacement=dict(max_mm=float(u_max), reference_max_mm=float(u_ref_max),
               peak_error=u_error, field_relative_l2=u_l2), cells=len(mesh[1]),
               force_balance_rel=solution.metrics["force_balance_rel"], force_N=solution.metrics["force_N"],
               moment_balance_rel=solution.metrics["moment_balance_rel"],
               free_residual_rel=solution.metrics["free_residual_rel"])
    out["reproduction_gate"] = bool(stress["peak_error"] <= .10 and stress["field_relative_l2"] <= .10
                                    and u_error <= .05 and u_l2 <= .10)
    for kind, vm in zip(("arithmetic_mean_element_vm", "volume_mean_element_vm"),
                        scalar_recoveries(*mesh, solution.displacement, 113800., .342)):
        out[kind] = stress_comparison(vm[:n], vm_ref, model.surface)
    return out


def solve(model, points, tets, fixed, load):
    deck = SimpleNamespace(young=113800., nu=.342, center=model.points[model.loaded].mean(axis=0),
                           wrenches={load: np.array(LOADS[load])})
    weights = np.zeros((len(model.loaded), 3, 6))
    weights[:, :, :3] = np.eye(3)/len(model.loaded)
    solution = solve_elastic(points, tets, fixed, model.loaded, weights, deck, load=load, rtol=1e-8)
    if max(solution.metrics[k] for k in ("force_balance_rel", "moment_balance_rel", "free_residual_rel")) > 1e-7:
        raise ValueError("Equilibrium check failed.")
    return solution


def run_load(args, case, load, model, transfer_marks):
    base = (model.points, model.tets)
    coarse = solve(model, *base, model.fixed, load)
    marks = {"amr": coarse.element_eta}
    if transfer_marks is None:
        peak = coarse.nodal_vm[model.tets].max(axis=1)
        marks.update(peak=peak, mix=(rankdata(marks["amr"])+rankdata(peak))/2)
    else:
        marks.update(transfer_marks)
    result = {"base": score(args.data, case, load, model, base, coarse)}
    target = round(len(model.tets)*1.25)
    labels, by_mesh = {}, {}
    for name, field in marks.items():
        p, t, parent, edges = refine_budget(*base, field, target)
        key = digest(t.astype("<i8"), edges.astype("<i8"))
        if key not in by_mesh:
            qc = validate_refinement(*base, p, t, parent, edges)
            fixed_faces, _ = split_surface(model.fixed_faces, len(model.points), edges)
            fixed = np.union1d(model.fixed, fixed_faces.ravel())
            solution = solve(model, p, t, fixed, load)
            evaluation = score(args.data, case, load, model, (p, t), solution)
            evaluation.update(target_cells=target, topology_sha256=key, mesh_audit=qc)
            by_mesh[key] = evaluation
        result[name] = by_mesh[key]
        labels[name] = np.bincount(parent, minlength=len(model.tets)).astype(np.int32)-1
        print(case, load, name, json.dumps([result[name]["stress"]["peak_error"],
              result[name]["displacement"]["peak_error"]]), flush=True)
    return result, labels


def qualify(report):
    bases = [case["loads"][k]["base"] for case in report["cases"].values() for k in LOADS]
    test = report["cases"][TEST]["loads"]
    for load in LOADS:
        row = test[load]
        row["selected_minus_amr_error_points"] = {
            field: 100*(row["transfer_selected"][field]["peak_error"]-row["amr"][field]["peak_error"])
            for field in ("stress", "displacement")}
    report["held_out_part_pass"] = all(test[k]["selected_transfer_beats_amr"] for k in LOADS)
    report["base_reproduction_all_pass"] = all(row["reproduction_gate"] for row in bases)
    report["qualified_transfer_pass"] = report["held_out_part_pass"] and report["base_reproduction_all_pass"]
    report["diagnostic_recovery_base_pass_counts"] = {
        kind: sum(row[kind]["peak_error"] <= .10 and row[kind]["field_relative_l2"] <= .10
                  and row["displacement"]["peak_error"] <= .05 and row["displacement"]["field_relative_l2"] <= .10
                  for row in bases) for kind in ("stress", "arithmetic_mean_element_vm", "volume_mean_element_vm")}
    return report


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.data/"reproducibility/data_splits.csv").open(newline="") as src:
        splits = {r["case"]: r for r in csv.DictReader(src)}
    if (splits[TRAIN]["split_pairgrouped"], splits[TEST]["split_pairgrouped"]) != ("train", "test"):
        raise ValueError("Designs do not match the official pair-grouped split.")
    if set(splits[TRAIN]["pair_key"].split("-")) & set(splits[TEST]["pair_key"].split("-")):
        raise ValueError("Parent overlap.")
    report = dict(train=TRAIN, test=TEST, stress_recovery="volume-weighted average of nodal incident stress tensors",
                  comparison_domain="identical published surface nodes", cases={})
    train_targets = {}
    for case in (TRAIN, TEST):
        model = surface_model(args.data, case)
        features = distance_features(model)
        role = "train" if case == TRAIN else "test"
        print(case, json.dumps(model.quality), flush=True)
        if role == "train":
            scale = np.maximum(features.std(axis=0), 1e-12)
            tree = cKDTree(features/scale)
        else:
            nearby = tree.query(features/scale, k=32, workers=1)[1]
        section = dict(mesh=model.quality, loads={})
        report["cases"][case] = section
        np.savez_compressed(args.out/f"{role}_mesh.npz", points=model.points, tets=model.tets,
                            original_surface_count=len(model.surface), fixed=model.fixed, loaded=model.loaded)
        for load in LOADS:
            transfer = None if role == "train" else {
                name: values[nearby].mean(axis=1) for name, values in train_targets[load].items()}
            scores, labels = run_load(args, case, load, model, transfer)
            section["loads"][load] = scores
            if role == "train":
                amr_displacement = scores["amr"]["displacement"]["peak_error"]
                eligible = [k for k in labels if scores[k]["displacement"]["peak_error"] <= amr_displacement+.01]
                chosen = min(eligible, key=lambda k: scores[k]["stress"]["peak_error"])
                train_targets[load] = {"transfer_amr": labels["amr"], "transfer_selected": labels[chosen]}
                scores["selected_teacher"] = chosen
                labels["selected"] = labels[chosen]
            else:
                def beats_amr(k):
                    return bool(scores[k]["stress"]["peak_error"] < scores["amr"]["stress"]["peak_error"]
                        and scores[k]["displacement"]["peak_error"] <= scores["amr"]["displacement"]["peak_error"]+.01)
                scores["selected_transfer_beats_amr"] = beats_amr("transfer_selected")
                scores["amr_transfer_beats_amr"] = beats_amr("transfer_amr")
            np.savez_compressed(args.out/f"{role}_{load}_added_children.npz", **labels)
            (args.out/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    qualify(report)
    (args.out/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", default=DEFAULT_OUT, type=Path)
    run(parser.parse_args())
