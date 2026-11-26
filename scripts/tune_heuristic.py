"""Tune the geometric heuristic (refinement ratio near features, reach in radii) on training problems,
then score the tuned heuristic on test / ood with the evaluator. Keeps the comparison with model B fair.

  python scripts/tune_heuristic.py --k 60 --out runs/heuristic_tuned
"""
from __future__ import annotations

import os

# Each worker process does its own single-threaded FEM. Without this, every process starts one
# BLAS thread per core, and on Windows N processes x N threads exhausts the paging file
# ("OpenBLAS error: Memory allocation still failed"). Must run before numpy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meshb.evaluator import Reference, gap_closed, run, score  # noqa: E402
from meshb.geometry import Problem  # noqa: E402
from meshb.sizing import heuristic_field  # noqa: E402

RATIOS = [2, 3, 4, 6, 8, 12, 16, 24]
REACHES = [0.75, 1, 1.5, 2, 3, 5, 8]



def default_workers() -> int:
    """Leave two cores free and cap at 12: each worker holds a Gmsh + SciPy process."""
    return max(1, min((os.cpu_count() or 1) - 2, 12))

def all_combos(args):
    meta, budget, grid = args
    prob, ref = Problem.from_dict(meta["problem"]), Reference(**meta["ref"])
    out = []
    for ratio, reach in grid:
        s = score(run(prob, heuristic_field(prob, ratio, reach), budget), ref)
        out.append((s.energy_err, s.qoi_err))
    return out


def one(args):
    meta, budget, ratio, reach = args
    prob, ref = Problem.from_dict(meta["problem"]), Reference(**meta["ref"])
    return score(run(prob, heuristic_field(prob, ratio, reach), budget), ref).as_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.npz")
    ap.add_argument("--k", type=int, default=60, help="training problems used for tuning")
    ap.add_argument("--data", nargs="+", default=["data/test.npz", "data/ood.npz"])
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--ratios", type=float, nargs="+", default=RATIOS)
    ap.add_argument("--reaches", type=float, nargs="+", default=REACHES)
    ap.add_argument("--out", default="runs/heuristic_tuned")
    a = ap.parse_args()
    GRID = list(itertools.product(a.ratios, a.reaches))

    d = np.load(a.train)
    metas = json.loads(str(d["meta"]))[: a.k]
    budget = int(d["budget"])
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = np.array(pool.map(all_combos, [(m, budget, GRID) for m in metas]))  # (k, combos, 2)
    mean = res.mean(axis=0)
    print(f"grid search on {a.k} training problems: {time.time() - t0:.0f}s")
    print("ratio reach  energy_err  qoi_err")
    for (ratio, reach), (e, q) in zip(GRID, mean):
        print(f"{ratio:5} {reach:5}  {e:.4f}      {q:.4f}")
    best = {
        "energy": GRID[int(np.argmin(mean[:, 0]))],
        "qoi": GRID[int(np.argmin(mean[:, 1]))],
    }
    print("best for energy:", best["energy"], " best for qoi:", best["qoi"])

    results = {"grid": [dict(ratio=r, reach=h, energy_err=float(e), qoi_err=float(q)) for (r, h), (e, q) in zip(GRID, mean)],
               "best": best}
    for path in a.data:
        dd = np.load(path)
        metas_t = json.loads(str(dd["meta"]))
        name = Path(path).stem
        results[name] = {}
        for target, (ratio, reach) in best.items():
            with mp.get_context("spawn").Pool(a.workers) as pool:
                rows = pool.map(one, [(m, int(dd["budget"]), ratio, reach) for m in metas_t])
            entry = {}
            for metric in ("energy_err", "qoi_err"):
                e_t = float(np.mean([r[metric] for r in rows]))
                e_u = float(np.mean([m["scores"]["uniform"][metric] for m in metas_t]))
                e_a = float(np.mean([m["scores"]["amr"][metric] for m in metas_t]))
                entry[metric] = dict(mean_error=e_t, gap_closed=gap_closed(e_u, e_t, e_a))
            entry["per_problem"] = rows
            results[name][f"tuned_for_{target}"] = entry
            print(f"{name:5s} tuned for {target:6s} (ratio {ratio}, reach {reach}):  "
                  f"energy GC {entry['energy_err']['gap_closed']:.3f}  qoi err {entry['qoi_err']['mean_error']:.4f}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
