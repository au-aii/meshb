"""Aggregate seeds and check dominance against the heuristic grid.

  python scripts/summarize.py unet16_w3 unet16_w30 unet16_w30_fl4

Each argument is a run prefix; runs/<prefix>_s0, _s1, _s2 ... are averaged.
"beaten by" = heuristic settings (frontier_<set>.json) that are better on BOTH metrics.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    a = ap.parse_args()
    pts = {"test": {}, "ood": {}}
    print(f"{'run':22s} {'set':4s} {'n':>2s}  {'energy GC':>14s}  {'peak-stress err':>16s}  beaten by")
    for pre in a.prefixes:
        runs = sorted(glob.glob(f"runs/{pre}_s[0-9]*"))
        for ds in ("test", "ood"):
            rows = []
            for r in runs:
                res = json.load(open(f"{r}/results.json"))
                key = next(k for k in res if k.split("_")[0] == ds)
                rows.append(res[key])
            gc = [r["energy_err"]["gap_closed_model"] for r in rows]
            e = [r["energy_err"]["mean_error"]["model"] for r in rows]
            q = [r["qoi_err"]["mean_error"]["model"] for r in rows]
            pts[ds][pre] = (float(np.mean(e)), float(np.mean(q)))
            try:
                grid = json.load(open(f"runs/heuristic_tuned/frontier_{ds}.json"))["grid"]
                beaten = sum(g["energy_err"] <= np.mean(e) and g["qoi_err"] <= np.mean(q) for g in grid)
            except FileNotFoundError:
                beaten = "-"
            print(f"{pre:22s} {ds:4s} {len(rows):2d}  {np.mean(gc):6.3f} ± {np.std(gc):.3f}  {np.mean(q):7.4f} ± {np.std(q):.4f}  {beaten}")
    for ds in ("test", "ood"):
        try:
            grid = json.load(open(f"runs/heuristic_tuned/frontier_{ds}.json"))["grid"]
        except FileNotFoundError:
            continue
        free = [g for g in grid if not any(e <= g["energy_err"] and q <= g["qoi_err"] for e, q in pts[ds].values())]
        print(f"{ds}: heuristic settings not beaten by any of these runs: {len(free)} / {len(grid)}")


if __name__ == "__main__":
    main()
