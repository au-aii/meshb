"""Re-make the teacher labels of an existing dataset with a different AMR objective,
keeping the problems, the references and the baseline scores. The original energy-based
AMR stays as the fixed 'amr' reference point, so GapClosed stays comparable across teachers.

  python scripts/relabel.py --data data/train.npz --feature-weight 10 --out data/train_w10.npz
  python scripts/relabel.py --data data/train.npz --scan 0 3 10 30 100 --k 40   # choose the weight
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
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meshb.evaluator import Reference, amr, gap_closed, score  # noqa: E402
from meshb.geometry import Problem  # noqa: E402



def default_workers() -> int:
    """Leave two cores free and cap at 12: each worker holds a Gmsh + SciPy process."""
    return max(1, min((os.cpu_count() or 1) - 2, 12))

def teach(args):
    meta, budget, weight = args
    prob, ref = Problem.from_dict(meta["problem"]), Reference(**meta["ref"])
    rel, sol = amr(prob, budget, feature_weight=weight)
    return rel.astype(np.float32), score(sol, ref).as_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feature-weight", type=float, default=0.0)
    ap.add_argument("--scan", type=float, nargs="*", default=None)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = np.load(a.data)
    metas = json.loads(str(d["meta"]))
    budget = int(d["budget"])

    if a.scan is not None:
        sub = metas[: a.k]
        e_u = np.mean([m["scores"]["uniform"]["energy_err"] for m in sub])
        e_a = np.mean([m["scores"]["amr"]["energy_err"] for m in sub])
        print(f"{'weight':>7}  energy_err  energy_GC  qoi_err   (on {len(sub)} problems)")
        for w in a.scan:
            with mp.get_context("spawn").Pool(a.workers) as pool:
                res = pool.map(teach, [(m, budget, w) for m in sub])
            e = np.mean([r[1]["energy_err"] for r in res])
            q = np.mean([r[1]["qoi_err"] for r in res])
            print(f"{w:7g}  {e:.4f}      {gap_closed(e_u, e, e_a):.3f}      {q:.4f}", flush=True)
        return

    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(teach, [(m, budget, a.feature_weight) for m in metas])
    for m, (_, s) in zip(metas, res):
        m["scores"]["teacher"] = s
        m["teacher_feature_weight"] = a.feature_weight
    np.savez_compressed(a.out, x=d["x"], label=np.stack([r[0] for r in res]), mask=d["mask"],
                        meta=np.array(json.dumps(metas)), budget=budget)
    print("saved", a.out, "teacher qoi_err", round(float(np.mean([r[1]["qoi_err"] for r in res])), 4),
          "energy_err", round(float(np.mean([r[1]["energy_err"] for r in res])), 4))


if __name__ == "__main__":
    main()
