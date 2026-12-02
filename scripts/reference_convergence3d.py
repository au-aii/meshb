"""Refine a frozen AMR field on the central-hole tension calibration case (#18).

uv run python scripts/reference_convergence3d.py --out runs/reference3d_r1
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import psutil

from scripts.benchmark_solver3d import problem, save_json, source_hash
from meshb3d.evaluator import amr3d, run3d
from meshb3d.fem import SolverConfig3D, von_mises3d
from meshb3d.geometry import H, T, near_features3d


def folded(point):
    x, y, z = point
    return np.array([x, abs(y - H / 2), abs(z - T / 2)])


def compare_levels(coarse, fine):
    changes = {key: abs(coarse[key] / fine[key] - 1) for key in ("peak", "mid_peak", "energy")}
    shift = float(np.linalg.norm(folded(coarse["peak_xyz"]) - folded(fine["peak_xyz"])))
    passed = (changes["peak"] <= .02 and changes["mid_peak"] <= .02
              and changes["energy"] <= .002 and shift <= .03)
    return dict(relative_changes=changes, symmetry_reduced_distance=shift, passed=passed)


def diagnostics(prob, sol):
    vm = von_mises3d(sol.sigma_nodal)
    roi = near_features3d(prob, *sol.p.T)
    nodes = np.flatnonzero(roi)
    peak = nodes[vm[nodes].argmax()]
    if not np.isclose(vm[peak], sol.qoi) or sol.solver_stats.relative_residual > 1e-8:
        raise ValueError("Invalid peak or residual")
    mid = roi & (abs(sol.p[:, 2] - T / 2) <= .05 * T)
    # Fixed physical thickness bands, shared by all mesh levels.
    z = sol.p[:, 2] / T
    profile = []
    for i in range(10):
        band = roi & (z >= i / 10 - 1e-12) & (z < (i + 1) / 10 + (1e-12 if i == 9 else -1e-12))
        profile.append(float(vm[band].max()) if band.any() else None)
    mem = psutil.Process().memory_info()
    return dict(elements=sol.n_elem, peak=sol.qoi, peak_xyz=sol.p[peak].tolist(),
                mid_peak=float(vm[mid].max()), slab_peaks=profile, energy=sol.energy,
                solver=asdict(sol.solver_stats), os_peak_bytes=getattr(mem, "peak_wset", None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/reference3d_r1"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "results.json"
    field_path = args.out / "pilot_field.npy"
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config = dict(budgets=[20000, 80000, 200000, 500000], pilot_updates=4,
                  solver=asdict(SolverConfig3D("amg_cg")), field="frozen standard AMR",
                  solver_source=source_hash(), runner_source=source, seed=0, threads=1)
    results = (json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists()
               else dict(config=config, levels={}))
    if results["config"] != config:
        raise ValueError("Configuration or sources changed, select a fresh output directory")
    prob = problem("hole")
    solver = SolverConfig3D(**config["solver"])
    save_json(result_path, results)
    try:
        if "field_sha256" in results:
            if hashlib.sha256(field_path.read_bytes()).hexdigest() != results["field_sha256"]:
                raise ValueError("Pilot field hash mismatch")
            rel = np.load(field_path, allow_pickle=False)
        else:
            np.random.seed(0)
            start = time.perf_counter()
            rel, pilot = amr3d(prob, 20000, iters=config["pilot_updates"], solver=solver)
            del pilot
            np.save(field_path, rel, allow_pickle=False)
            results.update(pilot_seconds=time.perf_counter() - start,
                           field_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest())
            save_json(result_path, results)
        for budget in config["budgets"]:
            key = str(budget)
            if key in results["levels"]:
                continue
            print(f"Starting {budget} tetrahedra", flush=True)
            start = time.perf_counter()
            np.random.seed(0)
            sol = run3d(prob, rel, budget, solver=solver)
            if abs(sol.n_elem - budget) > .05 * budget:
                raise ValueError(f"Mesh outside budget: {sol.n_elem} / {budget}")
            entry = diagnostics(prob, sol)
            del sol
            entry["mesh_and_solve_seconds"] = time.perf_counter() - start
            results["levels"][key] = entry
            save_json(result_path, results)
            print(f"{budget}: peak={entry['peak']:.6f}, mid={entry['mid_peak']:.6f}", flush=True)
        results["decision"] = compare_levels(results["levels"]["200000"], results["levels"]["500000"])
        save_json(result_path, results)
        print(json.dumps(results["decision"]), flush=True)
        return 0 if results["decision"]["passed"] else 2
    except Exception as exc:
        results.setdefault("errors", []).append(f"{type(exc).__name__}: {exc}")
        save_json(result_path, results)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
