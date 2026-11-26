"""Generate problems, AMR teacher labels, references and baseline scores.

  python scripts/make_dataset.py --family holes --n 300 --seed0 0 --out data/train.npz
  python scripts/make_dataset.py --family notches --n 40 --seed0 900000 --out data/ood.npz

Each problem is independent, so the work runs in parallel processes (--workers).
"""
from __future__ import annotations

import os

# Each worker process does its own single-threaded FEM. Without this, every process starts one
# BLAS thread per core, and on Windows N processes x N threads exhausts the paging file
# ("OpenBLAS error: Memory allocation still failed"). Must run before numpy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meshb.evaluator import amr, reference, run, score  # noqa: E402
from meshb.geometry import sample_problem  # noqa: E402
from meshb.raster import encode  # noqa: E402
from meshb.sizing import domain_mask, heuristic_field, uniform_field  # noqa: E402



def default_workers() -> int:
    """Leave two cores free and cap at 12: each worker holds a Gmsh + SciPy process."""
    return max(1, min((os.cpu_count() or 1) - 2, 12))

def one(args):
    seed, family, budget, ref_budget = args
    t0 = time.time()
    prob = sample_problem(seed, family)
    teacher, _ = amr(prob, budget)
    ref = reference(prob, teacher, ref_budget)
    scores = {name: score(run(prob, f, budget), ref).as_dict() for name, f in
              [("uniform", uniform_field(prob)), ("heuristic", heuristic_field(prob)), ("amr", teacher)]}
    return dict(
        x=encode(prob), label=teacher.astype(np.float32), mask=domain_mask(prob),
        meta=dict(problem=json.loads(prob.to_json()), ref=ref.__dict__, scores=scores, seconds=time.time() - t0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="holes", choices=["holes", "notches"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--budget", type=int, default=2000, help="element budget for teacher and scores")
    ap.add_argument("--ref-budget", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    jobs = [(a.seed0 + i, a.family, a.budget, a.ref_budget) for i in range(a.n)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = []
        for k, r in enumerate(pool.imap(one, jobs)):
            rows.append(r)
            if (k + 1) % 10 == 0 or k + 1 == a.n:
                print(f"{k + 1}/{a.n}  {time.time() - t0:.0f}s", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        x=np.stack([r["x"] for r in rows]),
        label=np.stack([r["label"] for r in rows]),
        mask=np.stack([r["mask"] for r in rows]),
        meta=np.array(json.dumps([r["meta"] for r in rows])),
        budget=a.budget,
    )
    s = {m: np.mean([r["meta"]["scores"][m]["qoi_err"] for r in rows]) for m in ("uniform", "heuristic", "amr")}
    print("saved", out, "mean qoi_err", {k: round(v, 4) for k, v in s.items()})


if __name__ == "__main__":
    main()
