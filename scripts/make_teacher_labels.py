"""E10b: replace the AMR labels of a dataset with a new teacher (problems, references and baseline scores kept).

  python scripts/make_teacher_labels.py --data data/train.npz --teacher oracle --out data/train_oracle.npz
  python scripts/make_teacher_labels.py --data data/train.npz --teacher search --out data/train_search.npz
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meshb.evaluator import Reference, amr, run, score  # noqa: E402
from meshb.geometry import Problem  # noqa: E402
from meshb.teachers import oracle_field, search_field  # noqa: E402


def one(args):
    meta, label, budget, teacher, ref_budget, weight, n_eval = args
    prob, ref = Problem.from_dict(meta["problem"]), Reference(**meta["ref"])
    label = label.astype(np.float64)
    if teacher == "oracle":
        _, fine = amr(prob, ref_budget, iters=1, start=label)  # same recipe as evaluator.reference
        f = oracle_field(prob, fine, weight)
    else:
        f, _ = search_field(prob, ref, budget, label, n_eval=n_eval, seed=int(meta["problem"]["seed"]))
    return f.astype(np.float32), score(run(prob, f, budget), ref).as_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.npz")
    ap.add_argument("--teacher", choices=["oracle", "search"], required=True)
    ap.add_argument("--feature-weight", type=float, default=0.0, help="oracle only")
    ap.add_argument("--ref-budget", type=int, default=40000)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--workers", type=int, default=max(1, min((os.cpu_count() or 1) - 2, 12)))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.data)
    metas = json.loads(str(d["meta"]))
    budget = int(d["budget"])
    jobs = [(m, l, budget, a.teacher, a.ref_budget, a.feature_weight, a.n_eval) for m, l in zip(metas, d["label"])]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = []
        for i, r in enumerate(pool.imap(one, jobs)):
            res.append(r)
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    for m, (_, s) in zip(metas, res):
        m["scores"]["teacher"] = s
        m["teacher"] = a.teacher
    np.savez_compressed(a.out, x=d["x"], label=np.stack([r[0] for r in res]), mask=d["mask"],
                        meta=np.array(json.dumps(metas)), budget=budget)
    print("saved", a.out, "teacher qoi_err", round(float(np.mean([r[1]["qoi_err"] for r in res])), 4),
          "energy_err", round(float(np.mean([r[1]["energy_err"] for r in res])), 4),
          "| amr qoi_err", round(float(np.mean([m["scores"]["amr"]["qoi_err"] for m in metas])), 4),
          "energy_err", round(float(np.mean([m["scores"]["amr"]["energy_err"] for m in metas])), 4))


if __name__ == "__main__":
    main()
