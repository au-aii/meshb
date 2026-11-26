"""Score model B with the evaluator and compare it with the baselines.

  python scripts/evaluate.py --run runs/unet16_s0 --data data/test.npz data/ood.npz

For every problem: predict a size field, mesh at the same element budget as the
baselines, solve once, compare with the stored reference. Writes results.json
and an example figure into the run folder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meshb.evaluator import Reference, gap_closed, run, score  # noqa: E402
from meshb.geometry import Problem  # noqa: E402
from meshb.model import UNet  # noqa: E402
from meshb.sizing import NX, NY, normalize  # noqa: E402

METHODS = ("uniform", "heuristic", "model", "amr")


def load_model(run_dir: Path):
    ck = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    model = UNet(cin=ck["cin"], base=ck["args"]["base"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck["args"]


def summarize(rows: list[dict]) -> dict:
    out = {}
    for metric in ("qoi_err", "energy_err"):
        mean = {k: float(np.mean([r[k][metric] for r in rows])) for k in METHODS}
        per = [gap_closed(r["uniform"][metric], r["model"][metric], r["amr"][metric]) for r in rows
               if r["uniform"][metric] - r["amr"][metric] > 1e-3]
        per_h = [gap_closed(r["uniform"][metric], r["heuristic"][metric], r["amr"][metric]) for r in rows
                 if r["uniform"][metric] - r["amr"][metric] > 1e-3]
        out[metric] = dict(
            mean_error=mean,
            gap_closed_model=gap_closed(mean["uniform"], mean["model"], mean["amr"]),
            gap_closed_heuristic=gap_closed(mean["uniform"], mean["heuristic"], mean["amr"]),
            median_gap_closed_model=float(np.median(per)),
            median_gap_closed_heuristic=float(np.median(per_h)),
            model_beats_heuristic=float(np.mean([r["model"][metric] < r["heuristic"][metric] for r in rows])),
        )
    out["n"] = len(rows)
    out["mean_elements"] = {k: float(np.mean([r[k]["n_elem"] for r in rows])) for k in METHODS}
    out["min_angle"] = {k: float(np.min([r[k]["min_angle"] for r in rows])) for k in METHODS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", nargs="+", default=["data/test.npz", "data/ood.npz"])
    ap.add_argument("--figure", type=int, default=3, help="examples to draw from the first dataset")
    a = ap.parse_args()
    run_dir = Path(a.run)
    model, args = load_model(run_dir)

    results = {}
    examples = []
    for path in a.data:
        d = np.load(path)
        x = d["x"].copy()
        if args.get("drop_load"):
            x[:, 3:5] = 0
        meta = json.loads(str(d["meta"]))
        budget = int(d["budget"])
        with torch.no_grad():
            pred = model(torch.from_numpy(x)).numpy()
        rows = []
        for i, m in enumerate(meta):
            prob = Problem.from_dict(m["problem"])
            ref = Reference(**m["ref"])
            rel = normalize(pred[i].astype(np.float64), d["mask"][i])
            sol = run(prob, rel, budget)
            row = dict(m["scores"])
            row["model"] = score(sol, ref).as_dict()
            rows.append(row)
            if path == a.data[0] and i < a.figure:
                examples.append((prob, d["mask"][i], d["label"][i], rel, sol))
        results[Path(path).stem] = summarize(rows)
        r = results[Path(path).stem]["qoi_err"]
        print(f"{Path(path).stem:6s} n={len(rows)}  peak-stress error  uniform {r['mean_error']['uniform']:.3f}  "
              f"heuristic {r['mean_error']['heuristic']:.3f}  model {r['mean_error']['model']:.3f}  "
              f"amr {r['mean_error']['amr']:.3f}  GapClosed model {r['gap_closed_model']:.2f} "
              f"(heuristic {r['gap_closed_heuristic']:.2f})")

    (run_dir / "results.json").write_text(json.dumps(results, indent=1))
    if examples:
        draw(examples, run_dir / "examples.png")
    print("saved", run_dir / "results.json")


def draw(examples, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), 3, figsize=(13, 2.6 * len(examples)))
    axes = np.atleast_2d(axes)
    ext = (0, 2, 0, 1)
    for k, (prob, mask, label, rel, sol) in enumerate(examples):
        lab = np.where(mask, label - label[mask].mean(), np.nan)
        prd = np.where(mask, rel, np.nan)
        lo, hi = np.nanmin(lab), np.nanmax(lab)
        axes[k, 0].imshow(lab, origin="lower", extent=ext, cmap="viridis", vmin=lo, vmax=hi)
        axes[k, 0].set_title("teacher log size (AMR)")
        axes[k, 1].imshow(prd, origin="lower", extent=ext, cmap="viridis", vmin=lo, vmax=hi)
        axes[k, 1].set_title("model B prediction")
        axes[k, 2].triplot(sol.p[:, 0], sol.p[:, 1], sol.t, lw=0.2, color="k")
        axes[k, 2].set_title(f"mesh from model B ({sol.n_elem} triangles)")
        axes[k, 2].set_aspect("equal")
        tx, ty = prob.traction
        axes[k, 2].annotate("", xy=(2.0 + 0.15 * tx, 0.5 + 0.15 * ty), xytext=(2.0, 0.5),
                            arrowprops=dict(arrowstyle="->", color="tab:red"))
        for ax in axes[k]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
