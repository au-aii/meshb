"""Redraw the trade-off from saved results: heuristic grid (frontier_<set>.json) + any model runs.

  python scripts/plot_frontier.py --set test --group "model B, energy teacher" runs/unet16_s0 runs/unet16_s1 runs/unet16_s2 \
      --group "model B, w=3 teacher" runs/unet16_w3_s0 runs/unet16_w3_s1 runs/unet16_w3_s2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test")
    ap.add_argument("--group", nargs="+", action="append", default=[], help="label then run folders")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    f = json.load(open(f"runs/heuristic_tuned/frontier_{a.set}.json"))
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    ax.scatter([g["energy_err"] for g in f["grid"]], [g["qoi_err"] for g in f["grid"]], s=14, c="0.65",
               label="heuristic (all ratio x reach)")
    colors = ["tab:blue", "tab:orange", "tab:purple", "tab:red", "tab:brown", "tab:pink"]
    for (label, *runs), c in zip(a.group, colors):
        pts = []
        for r in runs:
            res = json.load(open(Path(r) / "results.json"))
            key = next(k for k in res if k.split("_")[0] == a.set)
            pts.append((res[key]["energy_err"]["mean_error"]["model"], res[key]["qoi_err"]["mean_error"]["model"]))
        ax.scatter(*zip(*pts), s=55, c=c, label=label)
    ax.scatter(*f["amr"], s=60, marker="^", c="tab:green", label="AMR, energy (7 solves)")
    ax.scatter(*f["uniform"], s=60, marker="s", c="k", label="uniform")
    ax.set_xlabel("energy-norm error (global)  <- better")
    ax.set_ylabel("peak von Mises error  <- better")
    ax.set_title(f"{a.set}: global vs peak-stress accuracy, ~2000 triangles")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = a.out or f"runs/heuristic_tuned/frontier_{a.set}_models.png"
    fig.savefig(out, dpi=140)
    print("saved", out)


if __name__ == "__main__":
    main()
