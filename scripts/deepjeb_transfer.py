"""Paired FEM scoring of transferred refinement teachers on DeepJEB brackets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from deepjeb_fem import (base_mesh, boundary_data, quadratic_mesh, read_deck,
                         read_field, solve_elastic)
from deepjeb_mesh import LOCAL_EDGES, cell_volumes, refine_budget


TRAIN = ("10_30", "10_421", "10_460", "10_492", "10_58", "10_80")
TEST = ("101_428", "101_479")
LOADS = ("vertical", "horizontal")
SEEDS = (0, 1, 2)
TEACHERS = ("amr", "selected")


def features(points, tets, fixed, loaded):
    cells = points[tets]
    centers = cells.mean(axis=1)
    edges = cells[:, LOCAL_EDGES[:, 0]] - cells[:, LOCAL_EDGES[:, 1]]
    lengths = np.linalg.norm(edges, axis=2)
    vol = cell_volumes(points, tets)
    # All original decks share the fixture coordinate frame. Keep physical lengths.
    return np.column_stack((centers,
                            cKDTree(points[fixed]).query(centers)[0],
                            cKDTree(points[loaded]).query(centers)[0],
                            np.log(vol), lengths.max(axis=1) / lengths.min(axis=1),
                            lengths.mean(axis=1) ** 3 / vol)).astype(np.float32)


def source_field(deck, path, load):
    coords, _, ids = quadratic_mesh(deck)
    u, vm = read_field(path, ids, load)
    peak = np.argmax(abs(vm))
    return dict(max_vm_MPa=float(abs(vm[peak])), peak_xyz_mm=coords[peak].tolist(),
                max_disp_mm=float(np.linalg.norm(u, axis=1).max()))


def grade(solution, points, elems, ref):
    peak = int(np.argmax(solution.nodal_vm))
    result = dict(solution.metrics)
    result.update(elements=int(elems), peak_xyz_mm=points[peak].tolist(),
                  peak_distance_mm=float(np.linalg.norm(points[peak] - ref["peak_xyz_mm"])))
    for key, output in (("max_vm_MPa", "stress_err_pct"), ("max_disp_mm", "disp_err_pct")):
        result[output] = 100 * abs(result[key] / ref[key] - 1)
    return result


def save_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train_model(out, load, seed):
    rng = np.random.default_rng(seed)
    inputs, targets = [], []
    for design in TRAIN:
        with np.load(out / "labels" / f"{design}_{load}.npz") as label:
            x = label["features"]
            indices = rng.choice(len(x), size=min(6000, len(x)), replace=False)
            inputs.append(x[indices])
            targets.append(np.column_stack([label[key][indices] for key in TEACHERS]))
    x, y = np.vstack(inputs), np.vstack(targets)
    mu, sd = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    w = rng.normal(scale=0.7, size=(x.shape[1], 96))
    phase = rng.uniform(0, 2 * np.pi, size=96)
    def design_matrix(rows):
        z = np.clip((rows - mu) / sd, -6, 6)
        return np.column_stack((np.ones(len(z)), z, np.cos(z @ w + phase)))
    h = design_matrix(x)
    reg = np.eye(h.shape[1])
    reg[0, 0] = 0
    beta = np.linalg.solve(h.T @ h + reg, h.T @ y)
    def predict(rows):
        return np.vstack([design_matrix(rows[i:i+8192]) @ beta
                          for i in range(0, len(rows), 8192)])
    return predict


def mesh_fingerprint(edges):
    return hashlib.sha256(np.ascontiguousarray(edges, dtype="<i8").tobytes()).hexdigest()


def experiment(data, out, design, phase, loads=LOADS):
    deck = read_deck(data / "SolverDeck" / f"{design}.fem")
    points, tets, ids = base_mesh(deck)
    bc = boundary_data(deck, points, tets, ids)
    x = features(points, tets, *bc[:2])
    target = round(len(tets) * 1.25)
    for load in loads:
        coarse = solve_elastic(points, tets, *bc, deck, load)
        mark = {"amr": coarse.element_eta, "largest": np.ones(len(tets))}
        if phase == "teach":
            peak = coarse.nodal_vm[tets].max(axis=1)
            mark["peak"] = peak
            mark["mix"] = (rankdata(peak) + rankdata(coarse.element_eta)) / (2 * len(tets))
        else:
            for seed in SEEDS:
                scores = train_model(out, load, seed)(x)
                for i, teacher in enumerate(TEACHERS):
                    # A strictly monotone shift keeps all priorities nonnegative.
                    column = scores[:, i]
                    mark[f"learned_{teacher}_{seed}"] = column - column.min() + 1e-6
        ref = source_field(deck, data / "Field" / f"{design}.csv", load)
        rows, labels, seen = {}, {}, {}
        for method, indicator in mark.items():
            pp, tt, parents, edges = refine_budget(points, tets, indicator, target)
            signature = mesh_fingerprint(edges)
            if signature not in seen:
                rb = boundary_data(deck, pp, tt, ids, edges)
                sol = solve_elastic(pp, tt, *rb, deck, load)
                seen[signature] = grade(sol, pp, len(tt), ref)
            rows[method] = dict(seen[signature], mesh_sha256=signature)
            if phase == "teach" and method != "largest":
                labels[method] = np.bincount(parents, minlength=len(tets)) - 1
        record = dict(part=design, load=load, original_elements=len(tets),
                      target_elements=target, reference=ref,
                      coarse=grade(coarse, points, len(tets), ref), methods=rows)
        if phase == "teach":
            valid = [m for m in ("amr", "peak", "mix") if
                     rows[m]["disp_err_pct"] <= rows["amr"]["disp_err_pct"] + 1]
            chosen = min(valid, key=lambda m: rows[m]["stress_err_pct"])
            dest = out / "labels"
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / f"{design}_{load}.npz", features=x,
                                amr=labels["amr"].astype(np.uint16),
                                selected=labels[chosen].astype(np.uint16), candidate=chosen,
                                part=design, load=load)
            record["selected"] = chosen
        save_json(out / phase / f"{design}_{load}.json", record)
        print(phase, design, load, record.get("selected", "scored"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["teach", "test"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--part")
    parser.add_argument("--load", choices=LOADS)
    args = parser.parse_args()
    designs = TRAIN if args.phase == "teach" else TEST
    if args.part and args.part not in designs:
        parser.error("Requested part is outside the registered split.")
    for design in ((args.part,) if args.part else designs):
        experiment(args.data, args.out, design, args.phase, (args.load,) if args.load else LOADS)
