"""Trade-off between global accuracy (energy error) and peak-stress accuracy on one dataset:
the heuristic over its whole parameter grid, model B runs, uniform and AMR.
Selection of the heuristic happens on training data (tune_heuristic.py); this script only draws.

  python scripts/frontier.py --data data/test.npz --runs runs/unet16_s0 runs/unet16_s1 runs/unet16_s2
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tune_heuristic import REACHES, RATIOS, all_combos  # noqa: E402
import itertools  # noqa: E402



def default_workers() -> int:
    """Leave two cores free and cap at 12: each worker holds a Gmsh + SciPy process."""
    return max(1, min((os.cpu_count() or 1) - 2, 12))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/test.npz")
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--out", default="runs/heuristic_tuned")
    a = ap.parse_args()
    grid = list(itertools.product(RATIOS, REACHES))
    d = np.load(a.data)
    metas = json.loads(str(d["meta"]))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = np.array(pool.map(all_combos, [(m, int(d["budget"]), grid) for m in metas])).mean(axis=0)
    name = Path(a.data).stem
    pts = {k: (float(np.mean([m["scores"][k]["energy_err"] for m in metas])),
               float(np.mean([m["scores"][k]["qoi_err"] for m in metas]))) for k in ("uniform", "amr")}
    model = []
    for r in a.runs:
        x = json.load(open(Path(r) / "results.json"))[name]
        model.append((x["energy_err"]["mean_error"]["model"], x["qoi_err"]["mean_error"]["model"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"frontier_{name}.json").write_text(json.dumps(dict(
        grid=[dict(ratio=g[0], reach=g[1], energy_err=float(e), qoi_err=float(q)) for g, (e, q) in zip(grid, res)],
        model=model, **pts), indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(res[:, 0], res[:, 1], s=14, c="0.6", label="heuristic (all ratio x reach)")
    ax.scatter(*zip(*model), s=50, c="tab:blue", label="model B (3 seeds)")
    ax.scatter(*pts["amr"], s=60, marker="^", c="tab:green", label="AMR teacher (7 solves)")
    ax.scatter(*pts["uniform"], s=60, marker="s", c="k", label="uniform")
    ax.set_xlabel("energy-norm error (global)  <- better")
    ax.set_ylabel("peak von Mises error  <- better")
    ax.set_title(f"{name}: global vs peak-stress accuracy, ~2000 triangles")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / f"frontier_{name}.png", dpi=140)
    print("saved", out / f"frontier_{name}.png")


if __name__ == "__main__":
    main()
