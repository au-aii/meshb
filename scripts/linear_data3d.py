"""Generate the #18 linear 3D pilot data or score predictions. Each solve is checkpointed."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from meshb.geometry import signed_distance
from meshb3d.evaluator import Reference3D, amr3d, run3d, score3d
from meshb3d.fem import SolverConfig3D
from meshb3d.geometry import H, T, W, sample_problem3d
from meshb3d.sizing import GX, GY, GZ, NX, domain_mask3d, heuristic_field3d, uniform_field3d
from scripts.benchmark_solver3d import save_json, source_hash

SPLITS = dict(train=tuple(range(8)), val=(100000, 100001), test=(500000, 500001),
              ood=(900000, 900001))
BUDGET = 5000
SOLVER = SolverConfig3D("amg_cg")
DEFAULT_OUT = Path("runs/linear3d_pilot_l1")


def encode(prob):
    mask = domain_mask3d(prob)
    sdf = np.clip(signed_distance(prob.layout, GX, GY), -.3, .3) / .3
    fixed = mask & (GX < 2 * W / NX)
    loaded = mask & (GX > W - 2 * W / NX)
    return np.stack([mask, sdf, fixed, *(loaded * q for q in prob.traction),
                     GX / W, GY / H, GZ / T]).astype(np.float32)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def exclusive_output(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".writer.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Pilot output already in use: {out}") from exc
        yield


def verified_prediction(path, seed, case, config):
    training = json.loads((path.parent / "training.json").read_text(encoding="utf-8"))
    actual = digest(path)
    if (training["config"]["seed"] != seed or training["config"]["data_config"] != config
            or training["predictions"][str(case)]["sha256"] != actual):
        raise ValueError(f"Prediction disagrees with training manifest: {path}")
    return actual


def collect(out, phase):
    out.mkdir(parents=True, exist_ok=True)
    record = out / "data_results.json"
    config = dict(budget=BUDGET, solver=asdict(SOLVER), updates=6, weight=3, seed=0,
                  splits={s: list(v) for s, v in SPLITS.items()},
                  dependencies=source_hash(), script=digest(Path(__file__)),
                  packages={s: importlib.metadata.version(s) for s in ("numpy", "scipy", "gmsh", "pyamg", "scikit-fem")})
    state = (json.loads(record.read_text(encoding="utf-8")) if record.exists()
             else dict(config=config, cases={}))
    if state["config"] != config:
        raise ValueError("Data source or configuration changed, choose new output")
    for split, seeds in SPLITS.items():
        if (split in ("train", "val")) != (phase == "labels"):
            continue
        for seed in seeds:
            case_dir = out / f"{split}_{seed}"
            case_dir.mkdir(exist_ok=True)
            prob = sample_problem3d(seed, "notches" if split == "ood" else "holes")
            row = state["cases"].setdefault(str(seed), dict(split=split, problem=json.loads(prob.to_json()), solves={}))
            if phase == "labels":
                methods = ["amr"]
            else:
                methods = ["ref80000", "ref200000", "uniform", "heuristic", "amr", "stress_amr"]
                if phase == "score":
                    methods += [f"model{s}" for s in range(3)]
            for method in methods:
                label_file = case_dir / "fields.npz"
                pred_path = out / f"seed{method[-1]}" / f"{seed}.npy"
                prediction_hash = (verified_prediction(pred_path, int(method[-1]), seed, config)
                                   if method.startswith("model") else None)
                if method in row["solves"]:
                    existing = row["solves"][method]
                    if phase == "labels" and digest(label_file) != existing["file_hash"]:
                        raise ValueError("Teacher checkpoint changed")
                    if method.startswith("model") and prediction_hash != existing["prediction_hash"]:
                        raise ValueError("Prediction checkpoint changed")
                    continue
                try:
                    np.random.seed(0)
                    started = time.perf_counter()
                    budget = int(method[3:]) if method.startswith("ref") else BUDGET
                    if method in ("amr", "stress_amr"):
                        rel, sol = amr3d(prob, budget, iters=6,
                                         feature_weight=3 if method == "stress_amr" else 0, solver=SOLVER)
                    else:
                        if method == "uniform":
                            rel = uniform_field3d(prob)
                        elif method.startswith("model"):
                            rel = np.load(pred_path, allow_pickle=False)
                            if rel.shape != GX.shape or not np.isfinite(rel).all():
                                raise ValueError("Invalid predicted field")
                        else:
                            rel = heuristic_field3d(prob)
                        sol = run3d(prob, rel, budget, solver=SOLVER)
                    summary = dict(elements=sol.n_elem, qoi=sol.qoi, energy=sol.energy,
                                   seconds=time.perf_counter() - started,
                                   residual=sol.solver_stats.relative_residual)
                    if (not np.isfinite([sol.qoi, sol.energy]).all() or min(sol.qoi, sol.energy) <= 0
                            or abs(sol.n_elem - budget) > .05 * budget or summary["residual"] > 1e-8):
                        raise ValueError(f"Invalid solve {summary}")
                    if phase == "labels":
                        np.savez_compressed(label_file, x=encode(prob), mask=domain_mask3d(prob),
                                            label=rel.astype(np.float32))
                        summary["file_hash"] = digest(label_file)
                    elif method.startswith("model"):
                        summary["prediction_hash"] = prediction_hash
                    if phase != "labels" and not method.startswith("ref"):
                        fine = row["solves"]["ref200000"]
                        summary["score"] = score3d(sol, Reference3D(fine["energy"], fine["qoi"], fine["elements"])).as_dict()
                    del sol
                    row["solves"][method] = summary
                    save_json(record, state)
                    print(f"{split} {seed} {method}: {summary['elements']} tets, {summary['seconds']:.2f}s", flush=True)
                except Exception as exc:
                    row.setdefault("errors", []).append(dict(method=method, message=str(exc)))
                    save_json(record, state)
                    raise
            if phase != "labels":
                a, b = (row["solves"][f"ref{n}"] for n in (80000, 200000))
                row["ref_change"] = {k: abs(a[k] / b[k] - 1) for k in ("qoi", "energy")}
                save_json(record, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["labels", "baselines", "score"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    with exclusive_output(args.out):
        collect(args.out, args.phase)
