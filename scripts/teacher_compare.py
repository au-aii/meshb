"""E10a: compare teachers themselves (no model) at the same element budget.

  python scripts/teacher_compare.py --data data/train.npz --k 40 --out runs/e10a
Writes <out>/results.json (scores per problem and teacher) and <out>/fields.npz (teacher fields, git-ignored).
"""
from __future__ import annotations

import os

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

from meshb.evaluator import Reference, amr, run, score  # noqa: E402
from meshb.geometry import Problem  # noqa: E402
from meshb.teachers import oracle_field, robust_score, search_field  # noqa: E402


def default_workers() -> int:
    return max(1, min((os.cpu_count() or 1) - 2, 12))


def one(args):
    meta, label, budget, ref_budget, n_eval = args
    t0 = time.time()
    prob, ref = Problem.from_dict(meta["problem"]), Reference(**meta["ref"])
    label = label.astype(np.float64)
    fields = {"amr_w0": label}
    fields["amr_w3"], _ = amr(prob, budget, feature_weight=3.0)
    _, fine = amr(prob, ref_budget, iters=1, start=label)  # same recipe as evaluator.reference
    fields["oracle_w0"] = oracle_field(prob, fine, 0.0)
    fields["oracle_w3"] = oracle_field(prob, fine, 3.0)
    fields["search_w0"], hist = search_field(prob, ref, budget, label, n_eval=n_eval, seed=int(meta["problem"]["seed"]))
    out = {}
    for name, f in fields.items():
        s1 = score(run(prob, f, budget), ref)
        e3, q3 = robust_score(prob, f, ref, budget)
        out[name] = dict(energy_err=s1.energy_err, qoi_err=s1.qoi_err, n_elem=s1.n_elem, energy_err_3=e3, qoi_err_3=q3)
    info = dict(fine_energy_rel_diff=abs(fine.energy - ref.energy) / ref.energy, fine_n=fine.n_elem,
                search_accepted=len(hist) - 1, seconds=time.time() - t0)
    return out, info, {k: v.astype(np.float32) for k, v in fields.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.npz")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--ref-budget", type=int, default=40000)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--out", default="runs/e10a")
    a = ap.parse_args()
    d = np.load(a.data)
    metas = json.loads(str(d["meta"]))[: a.k]
    labels = d["label"][: a.k]
    budget = int(d["budget"])
    jobs = [(m, l, budget, a.ref_budget, a.n_eval) for m, l in zip(metas, labels)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = []
        for i, r in enumerate(pool.imap(one, jobs)):
            res.append(r)
            print(f"{i + 1}/{len(jobs)}  {r[1]['seconds']:.0f}s  fine_diff {r[1]['fine_energy_rel_diff']:.2e}", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    names = list(res[0][0])
    summary = {}
    for n in names:
        summary[n] = {k: float(np.mean([r[0][n][k] for r in res])) for k in res[0][0][n]}
    base = {"oracle_w0": "amr_w0", "oracle_w3": "amr_w3", "search_w0": "amr_w0"}
    for n, b in base.items():
        summary[n]["qoi_win_rate_3_vs_" + b] = float(np.mean([r[0][n]["qoi_err_3"] < r[0][b]["qoi_err_3"] for r in res]))
        summary[n]["energy_win_rate_3_vs_" + b] = float(np.mean([r[0][n]["energy_err_3"] < r[0][b]["energy_err_3"] for r in res]))
    json.dump(dict(summary=summary, per_problem=[r[0] for r in res], info=[r[1] for r in res], k=a.k, budget=budget),
              open(Path(a.out) / "results.json", "w"), indent=1)
    np.savez_compressed(Path(a.out) / "fields.npz", **{n: np.stack([r[2][n] for r in res]) for n in names})
    print(f"{'teacher':<10} {'energy':>8} {'qoi':>8} {'energy_3':>9} {'qoi_3':>8}")
    for n in names:
        s = summary[n]
        print(f"{n:<10} {s['energy_err']:8.4f} {s['qoi_err']:8.4f} {s['energy_err_3']:9.4f} {s['qoi_err_3']:8.4f}")
    for n, b in base.items():
        print(f"{n} vs {b}: qoi win {summary[n]['qoi_win_rate_3_vs_' + b]:.0%}, energy win {summary[n]['energy_win_rate_3_vs_' + b]:.0%}")


if __name__ == "__main__":
    main()
