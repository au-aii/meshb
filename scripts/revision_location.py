"""Reproduce the preregistered load-direction localization experiment against the frozen #7 checkout."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

FROZEN = Path(os.environ.get("MESHB_FROZEN_SOURCE", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(FROZEN))

import gmsh
import numpy as np

from meshb.geometry import Circle, Problem, QOI_BAND
from meshb3d import mesher
from meshb3d.fem import von_mises3d
from meshb3d.geometry import Problem3D, T
from meshb3d.hyperelastic import linear_geometry, material, solve_hyperelastic
from meshb3d.sizing import heuristic_field3d, mesh_at_budget3d
from scripts.benchmark_solver3d import save_json
from scripts.nonlinear_study3d import AMPLITUDE, convergence, p2_geometry, summarize
from scripts.reference_quadratic3d import basis_gradients, gradients


OUT = Path(__file__).resolve().parents[1] / "runs" / "revision_location"
PROTOCOL = OUT / "protocol.md"
PHYSICS = "c23ad28f227aca4d9a93fcfa7aafca370dffc77bd9455336e9854cb530388bfe"
DEV, TEST = 190410, (920410, 920411)
ANGLES = ((0, 3), (0, 30), (-24, 3), (24, 3), (-40, 8), (40, 8))
HOLES = ((.62, .38, .105), (1.44, .72, .195))
LEVELS = (3000, 8000, 20000, 50000)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_hash():
    return hashlib.sha256(PROTOCOL.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def specimen(seed, index):
    rng = np.random.default_rng(seed)
    holes = []
    for center in HOLES:
        offset = 0 if seed == DEV else rng.uniform(-1, 1, 3) * [.035, .015, .008]
        holes.append(Circle(*map(float, np.asarray(center) + offset)))
    angle, tilt = np.deg2rad(ANGLES[index])
    return Problem3D(Problem(holes=holes, load_angle=float(angle), seed=seed), tilt=float(tilt), seed=seed)


def peaks(prob, coords, vm):
    per_hole = {}
    for name, cut in zip(("L", "R"), prob.cuts, strict=True):
        mask = np.hypot(coords[:, 0] - cut.cx, coords[:, 1] - cut.cy) - cut.r < max(QOI_BAND * cut.r, .05)
        ids = np.flatnonzero(mask)
        pos = ids[vm[ids].argmax()]
        xyz = coords[pos].tolist()
        per_hole[name] = dict(peak=float(vm[pos]), xyz=xyz, face="upper" if xyz[2] >= T / 2 else "lower")
    winner = max(per_hole, key=lambda name: per_hole[name]["peak"])
    other = per_hole["R" if winner == "L" else "L"]["peak"]
    return dict(hole=winner, **per_hole[winner], gap=1 - other / per_hole[winner]["peak"], by_hole=per_hole)


def centroid_stress(prob, mesh, u):
    count = mesh.cells.shape[1]
    point = np.full((3, 1), .25)
    if count == 10:
        from skfem import ElementTetP2
        p2 = ElementTetP2()
        weights = [float(p2.lbasis(point, i)[0].item()) for i in range(count)]
        derivative = basis_gradients(point)
    else:
        weights = np.full(4, .25)
    coordinates, values = [], []
    for i in range(0, len(mesh.cells), 512):
        ids = mesh.cells[i:i + 512]
        xyz = mesh.xyz[ids]
        coordinates.append(np.einsum("n,bnd->bd", weights, xyz))
        g = mesh.grads[i:i + 512, 0] if count == 4 else gradients(xyz, derivative)[0][:, 0]
        f = np.eye(3) + np.einsum("bni,bnj->bij", u[ids], g)
        _, piola, *_ = material(f, .3)
        stress = (piola @ f.transpose(0, 2, 1)) / np.linalg.det(f)[:, None, None]
        values.append(von_mises3d(stress))
    return peaks(prob, np.concatenate(coordinates), np.concatenate(values))


def run_solve(prob, budget, field=None):
    np.random.seed(0)
    mesher._init()
    gmsh.option.setNumber("General.NumThreads", 1)
    start = time.perf_counter()
    if field is None:
        mesh = p2_geometry(prob, budget)
    else:
        p, t = mesh_at_budget3d(prob, field, budget)
        mesh = linear_geometry(p, t)
    sol = solve_hyperelastic(prob, mesh, AMPLITUDE)
    row = summarize(sol, time.perf_counter() - start)
    row["nodal"] = peaks(prob, sol.p, von_mises3d(sol.sigma))
    row["centroid"] = centroid_stress(prob, mesh, sol.u)
    if not np.isclose(row["peak"], row["nodal"]["peak"], rtol=1e-12, atol=0):
        raise ValueError("Hole partition did not reproduce the original evaluator")
    return row


def checkpoint(path, prob, solve):
    if path.exists():
        old = read(path)
        if old["problem"] != json.loads(prob.to_json()) or old["protocol"] != protocol_hash():
            raise ValueError(f"Checkpoint has different inputs: {path}")
        return old["result"]
    path.parent.mkdir(parents=True, exist_ok=True)
    result = solve()
    save_json(path, dict(problem=json.loads(prob.to_json()), protocol=protocol_hash(), result=result))
    print(path.relative_to(OUT), result["nodal"]["hole"], round(result["nodal"]["gap"], 4),
          result["elements"], round(result["mesh_and_solve_seconds"], 1), flush=True)
    return result


def development():
    rows = []
    for index in range(len(ANGLES)):
        prob = specimen(DEV, index)
        rows.append(checkpoint(OUT / "development" / f"{index}.json", prob,
                    lambda: run_solve(prob, 5000, heuristic_field3d(prob)))["nodal"])
    pairs = [(i, j) for i in range(len(rows)) for j in range(i + 1, len(rows)) if rows[i]["hole"] != rows[j]["hole"]]
    def min_gap(pair):
        return min(rows[i]["gap"] for i in pair)
    chosen = (0, 1)
    if pairs and (chosen not in pairs or min_gap(chosen) < .05):
        chosen = max(pairs, key=min_gap)
    decision = dict(angles_degrees=ANGLES, indices=chosen, found_development_switch=bool(pairs),
                    development=[dict(hole=row["hole"], gap=row["gap"]) for row in rows],
                    tests=TEST, inputs={str(seed):[json.loads(specimen(seed, i).to_json()) for i in chosen] for seed in TEST})
    path = OUT / "development.json"
    if path.exists() and read(path) != json.loads(json.dumps(decision)):
        raise ValueError("Conflicting frozen test or development decision")
    save_json(path, decision)
    print("Frozen angles", chosen, flush=True)


def target(seed, load):
    decision = read(OUT / "development.json")
    index = decision["indices"][load]
    prob = specimen(seed, index)
    if json.loads(prob.to_json()) != decision["inputs"][str(seed)][load]:
        raise ValueError("Changed confirmatory problem")
    return prob


def reference_decision(low, high):
    first, last = low["nodal"], high["nodal"]
    base = convergence(low, high)
    hole = first["hole"] == last["hole"]
    face = first["face"] == last["face"]
    gaps = min(first["gap"], last["gap"])
    return dict(**base, same_hole=hole, same_face=face, min_hole_gap=gaps,
                certified=bool(base["passed"] and hole and face and gaps >= .05))


def reference(seed, load, through=None):
    prob = target(seed, load)
    folder = OUT / f"{seed}_{load}"
    prev = None
    for i, level in enumerate(LEVELS):
        row = checkpoint(folder / f"p2_{level}.json", prob, lambda: run_solve(prob, level))
        if prev is not None:
            decision = reference_decision(prev, row)
            save_json(folder / "reference.json", dict(levels=LEVELS[i - 1:i + 1], **decision))
            if decision["certified"]:
                return
        if level == through:
            return
        prev = row


def candidates():
    import torch
    from scripts.portable_student3d import bank_for, bank_info
    from scripts.summarize_headroom3d import reference_matches
    from scripts.transfer_model3d import ConditionalMeshModel, predict
    root = FROZEN / "runs"
    freeze = read(root / "holdout_f1" / "freeze.json")
    portable = read(root / "holdout_f1" / "portable_students.json")
    bank = bank_for(root, portable["ids"], portable["selected"])
    if (bank_info(bank) != portable["bank"] or freeze["round"] != portable["selected"]
            or not reference_matches(FROZEN / "scripts" / "transfer_model3d.py", portable["model_source"])):
        raise ValueError("Frozen teacher bank or inference source mismatch")
    queries_path = root / "holdout_f1" / "queries.json"
    if not reference_matches(queries_path, freeze["queries_hash"]):
        raise ValueError("Original holdout query fingerprint mismatch")
    queries = read(queries_path)
    assert set(portable["ids"]).isdisjoint(TEST)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    for run in range(3):
        name = f"improved_{run}"
        path = root / "holdout_f1" / "models" / name
        trained = read(path / "training.json")
        device = torch.device(trained["config"]["device"])
        record = portable["models"][name]
        if (record["original"] != freeze["models"][name] or record["original"] != trained["model_hash"]
                or not reference_matches(path / "training.json", freeze["predictions"][name])):
            raise ValueError("Frozen portable parameters mismatch: " + name)
        state = {"metric": torch.tensor(record["metric"], dtype=torch.float32, device=device)}
        weights = path / "model.pt"
        if weights.exists():
            original = torch.load(weights, map_location=device, weights_only=True)
            if digest(weights) != record["original"] or not torch.equal(original["metric"], state["metric"]):
                raise ValueError("Portable parameters differ from the original checkpoint")
        model = ConditionalMeshModel().to(device)
        model.load_state_dict(state)
        model.eval()
        anchor = min(record["predictions"])
        anchor_prob = Problem3D.from_dict(queries[anchor])
        original_field = predict(model, bank, dict(seed=anchor_prob.seed, prob=anchor_prob), "improved", device)
        blob = io.BytesIO()
        np.save(blob, original_field, allow_pickle=False)
        if hashlib.sha256(blob.getvalue()).hexdigest() != trained["predictions"][anchor]["sha256"]:
            raise ValueError(f"Frozen forward pass failed for {name}/{anchor}")
        for seed in TEST:
            for load in (0, 1):
                prob = target(seed, load)
                field = predict(model, bank, dict(seed=seed, prob=prob), "improved", device)
                field_hash = hashlib.sha256(np.ascontiguousarray(field).tobytes()).hexdigest()
                def solve_candidate():
                    row = run_solve(prob, 5000, field)
                    return dict(row, model_hash=freeze["models"][name], field_hash=field_hash)
                row = checkpoint(OUT / f"{seed}_{load}" / f"{name}.json", prob, solve_candidate)
                if row["field_hash"] != field_hash or not (4750 <= row["elements"] <= 5250):
                    raise ValueError("Prediction identity or element count mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("development", "reference", "candidates"))
    p.add_argument("--seed", type=int, choices=TEST)
    p.add_argument("--load", type=int, choices=(0, 1))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--through", type=int, choices=LEVELS, help="Compute through this reference level; resume later.")
    args = p.parse_args()
    OUT = args.out.resolve()
    from scripts.transfer_data3d import portable_source
    if portable_source(FROZEN) != PHYSICS:
        raise ValueError("FEM, geometry, dependencies, or mesh source differs from the frozen F1 experiment")
    if args.stage == "development":
        development()
    elif args.stage == "candidates":
        candidates()
    else:
        if args.seed is None or args.load is None:
            p.error("reference needs both --seed and --load")
        reference(args.seed, args.load, args.through)
